"""Запись кусков на диск: signals/shard_NNNNN.h5 (огибающие) и lite/shard_NNNNN.parquet (метки, спектры, символы).

Кусок пишется во временный файл и переименовывается, поэтому прерванный запуск не оставляет битых файлов.
Сначала записывается signals, затем lite: кусок считается готовым, когда есть оба файла.
"""
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

from .record import estimate, make_record_safe
from .spec import scenarios as expand

GZIP_LEVEL = 4


def shard_paths(out, n):
    """Пути (signals, lite) куска номер n."""
    out = Path(out)
    return out / "signals" / f"shard_{n:05d}.h5", out / "lite" / f"shard_{n:05d}.parquet"


def shard_done(out, n, shard=None):
    """Кусок готов, если есть оба файла и (при заданном списке сценариев shard) записаны ровно эти сценарии.

    Несовпадение списка `scenario_id` или `spec_hash` — ValueError: тихий пропуск чужого или неполного куска
    дал бы набор, не соответствующий спецификации (удалите кусок или выберите другой каталог).
    """
    p_sig, p_lite = shard_paths(out, n)
    if not (p_sig.exists() and p_lite.exists()):
        return False
    if shard is None:
        return True
    import pyarrow.parquet as pq

    t = pq.read_table(p_lite, columns=["scenario_id", "spec_hash"])
    ids = list(dict.fromkeys(t.column("scenario_id").to_pylist()))
    hashes = set(t.column("spec_hash").to_pylist())
    want_ids, want_hash = [sc["scenario_id"] for sc in shard], {sc["spec_hash"] for sc in shard}
    if hashes != want_hash:
        raise ValueError(f"{p_lite}: кусок записан по другой спецификации (хэш {sorted(hashes)}, ожидался "
                         f"{sorted(want_hash)}); удалите его или выберите другой каталог")
    if ids != want_ids:
        raise ValueError(f"{p_lite}: в куске {len(ids)} сценариев, ожидалось {len(want_ids)} другого состава; "
                         "удалите кусок или выберите другой каталог")
    return True


def _list_col(arrs):
    """Столбец списков float32 переменной длины (pyarrow)."""
    import pyarrow as pa

    off = np.concatenate([[0], np.cumsum([len(a) for a in arrs])]).astype(np.int32)
    return pa.ListArray.from_arrays(pa.array(off), pa.array(np.concatenate(arrs).astype(np.float32)))


def _fixed_col(mat):
    """Столбец списков фиксированной длины float32 из матрицы (строки x длина)."""
    import pyarrow as pa

    mat = np.asarray(mat, np.float32)
    return pa.FixedSizeListArray.from_arrays(pa.array(mat.reshape(-1)), mat.shape[1])


def _write_signals(path, records):
    import h5py

    tmp = Path(str(path) + ".tmp")
    with h5py.File(tmp, "w") as f:
        for r in records:
            g = f.create_group(r["scenario_id"])
            row = r["labels"][0]
            g.attrs.update(fs_Hz=row["fs_Hz"], sps_rec=row["sps_rec"], f_mid_GHz=row["f_mid_GHz"],
                           scenario_json=row["scenario_json"])
            for key in ("x", "y_pre", "y_sym", "y_idx"):
                g.create_dataset(key, data=r[key], compression="gzip", compression_opts=GZIP_LEVEL)
    os.replace(tmp, path)


def _write_lite(path, records):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows, wide, band, s_re, s_im = [], [], [], [], []
    for r in records:
        for i, row in enumerate(r["labels"]):
            rows.append(row)
            wide.append(r["psd_wide"][i])
            band.append(r["psd_band"][i])
            s_re.append(r["symbols"].real.reshape(-1))
            s_im.append(r["symbols"].imag.reshape(-1))
    cols = {k: pa.array([row[k] for row in rows]) for k in rows[0]}
    cols.update(psd_wide=_fixed_col(wide), psd_band=_fixed_col(band), symbols_re=_list_col(s_re), symbols_im=_list_col(s_im))
    tmp = Path(str(path) + ".tmp")
    pq.write_table(pa.table(cols), tmp)
    os.replace(tmp, path)


def write_shard(out, n, records):
    """Записывает кусок n: signals, затем lite."""
    p_sig, p_lite = shard_paths(out, n)
    p_sig.parent.mkdir(parents=True, exist_ok=True)
    p_lite.parent.mkdir(parents=True, exist_ok=True)
    _write_signals(p_sig, records)
    _write_lite(p_lite, records)


THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _worker_init():
    """Процесс-исполнитель: по одному потоку BLAS/OpenMP (если есть threadpoolctl — и для уже загруженных библиотек)."""
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(1)
    except ImportError:
        pass


def _run(fn, items, workers):
    """Итератор результатов `fn(item)` в порядке `items`: последовательно при `workers <= 1` или пустом списке, иначе в пуле процессов.

    Пул — ProcessPoolExecutor со spawn: дочерние процессы не наследуют потоки и блокировки родителя (fork на Linux), а
    переменные `THREAD_VARS` читаются при загрузке numpy в дочернем процессе. Они выставляются на время работы итератора
    (исполнители создаются по мере отправки задач) и затем возвращаются. Аварийное завершение исполнителя (например, OOM-killer)
    — RuntimeError, а не вечное ожидание. При любом выходе (в том числе при закрытии итератора) незавершённые задачи отменяются.
    """
    items = list(items)
    if workers <= 1 or not items:
        yield from map(fn, items)
        return
    old = {k: os.environ.get(k) for k in THREAD_VARS}
    os.environ.update({k: "1" for k in THREAD_VARS})
    ex = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_worker_init)
    try:
        futures = [ex.submit(fn, it) for it in items]
        for f in futures:
            try:
                yield f.result()
            except BrokenProcessPool as e:
                raise RuntimeError("процесс-исполнитель завершился аварийно (возможно, не хватило памяти); "
                                   "уменьшите --workers") from e
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def machine_memory_GB():
    """Память машины, ГБ: физическая (`sysconf`) или лимит cgroup, если он меньше; `None`, если узнать не удалось.

    В контейнере `sysconf` показывает память всего хоста, а не долю контейнера, поэтому на Linux
    дополнительно читается лимит cgroup (v2: memory.max, значение «max» — лимита нет; v1: memory.limit_in_bytes).
    Источник, который не прочитался (нет файла, ValueError, OSError), пропускается.
    """
    values = []
    try:
        values.append(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        pass
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            text = Path(path).read_text().strip()
            if text != "max":
                values.append(int(text))
        except (ValueError, OSError):
            pass
    values = [v for v in values if v > 0]
    return min(values) / 1e9 if values else None


def generate(spec, out, workers=6, limit=None, scenarios=None, log=print):
    """Генерация: сценарии спецификации (или явный список `scenarios`) -> куски `shard_size` сценариев.

    Готовые куски пропускаются (возобновление), при расхождении содержимого с ожидаемым — ValueError (`shard_done`).
    `limit` берёт только целые куски: неполный хвост куска не пишется (иначе остался бы «готовый» неполный кусок).
    Печатает оценку времени и памяти, предупреждает, если workers × пик памяти больше порога:
    `[estimate] mem_limit_GB`, если задан, иначе память машины (`machine_memory_GB`).
    Возвращает dict(shards, computed, skipped).
    """
    scs = expand(spec) if scenarios is None else list(scenarios)
    size = int(spec["dataset"]["shard_size"])
    if limit is not None and limit < len(scs):
        keep = limit // size * size
        if keep != limit:
            log(f"--limit {limit}: пишутся только целые куски ({keep} сценариев)")
        scs = scs[:keep]
    shards = [scs[i:i + size] for i in range(0, len(scs), size)]
    todo = [(n, sh) for n, sh in enumerate(shards) if not shard_done(out, n, sh)]
    log(f"сценариев {len(scs)}, кусков {len(shards)}, к расчёту {len(todo)}")
    pending = [sc for _, sh in todo for sc in sh]
    if pending:
        core_h, peak_gb = estimate(spec, pending)
        mem_limit = spec["estimate"].get("mem_limit_GB")
        mem_source = "[estimate] mem_limit_GB"
        if mem_limit is None:
            mem_limit, mem_source = machine_memory_GB(), "память машины"
        text = (f"оценка: {core_h:.1f} ядро-часов (~{core_h / max(workers, 1):.1f} ч при {workers} процессах), "
                f"пик памяти сценария {peak_gb:.1f} ГБ")
        if mem_limit is not None:
            text += f", порог памяти {mem_limit:.0f} ГБ ({mem_source})"
        log(text)
        if mem_limit is not None and workers * peak_gb > mem_limit:
            log(f"ВНИМАНИЕ: workers × пик памяти = {workers * peak_gb:.0f} ГБ больше {mem_limit:.0f} ГБ ({mem_source}); "
                f"уменьшите --workers")
    it = _run(make_record_safe, pending, workers)
    try:
        for n, sh in todo:
            records = [next(it) for _ in sh]
            write_shard(out, n, records)
            log(f"кусок {n:05d}: {len(records)} сценариев")
    finally:
        it.close()
    return dict(shards=len(shards), computed=len(todo), skipped=len(shards) - len(todo))
