import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# исходный __main__: модульные фикстуры AppTest создаются раньше функциональной, поэтому запоминаем при импорте
MAIN = sys.modules.get("__main__")


@pytest.fixture(autouse=True)
def _clear_streamlit_caches():
    """После каждого теста сбрасывает кэши streamlit (если он уже импортирован): иначе они копятся весь процесс pytest.

    Заодно возвращает `sys.modules["__main__"]`: AppTest подменяет его на app.py, а spawn выполняет главный модуль
    в дочерних процессах (пул генератора) — то есть всю страницу со всеми расчётами.
    """
    yield
    if sys.modules.get("__main__") is not MAIN:
        if MAIN is None:
            sys.modules.pop("__main__", None)
        else:
            sys.modules["__main__"] = MAIN
    if "streamlit" in sys.modules:
        st = sys.modules["streamlit"]
        st.cache_data.clear()
        st.cache_resource.clear()
