# microwave-photonic-converter-sim

[![tests](https://github.com/Arcry/microwave-photonic-converter-sim/actions/workflows/tests.yml/badge.svg)](https://github.com/Arcry/microwave-photonic-converter-sim/actions/workflows/tests.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24839432.svg)](https://doi.org/10.5281/zenodo.24839432)

Time-domain simulator of a multi-band microwave-photonic (MWP) frequency converter for satellite
transponders. It models the scheme from Scherbinin and Belov, "Multi-band Microwave Optics
Frequency Converter for Satellite Transmitter", SYNCHROINFO 2020
([doi:10.1109/SYNCHROINFO49631.2020.9166130](https://doi.org/10.1109/SYNCHROINFO49631.2020.9166130)),
using a corrected derivation of the paper's formulas. It extends the scheme to multi-carrier input,
carrier routing and realistic component impairments.

## Signal chain

```
LD_i → MZM1_i (LO f_i, null bias) → WDM MUX → shared MZM2 (input band, quadrature bias)
     → [EDFA] → DEMUX → [optical filter] → PD_i → BPF_i
```

Branch i converts the input band around f_c to the line |2f_i ± f_c|, and BPF_i selects the output.
With K input carriers, the shared MZM2 is driven by the whole band, so each of the N branches can
route any carrier to any output frequency (K → N routing).

## What is modelled

- **Signals:** PSK and 16/32APSK with RRC or rectangular pulses; one carrier or K carriers with
  their own levels and modulation orders. Frequencies come from TOML configs and are never
  hard-coded.
- **Components:** Mach-Zehnder modulators (via OptiCommPy) with finite extinction ratio and bias
  error; frequency responses of the MZM RF inputs, photodiodes and WDM channels (RC, skin effect,
  brick-wall, super-Gaussian or a measured S21 from CSV); output BPF (Butterworth, Chebyshev I or
  elliptic); an optional optical filter after the DEMUX.
- **Noise and distortion:** laser RIN and linewidth, insertion losses, input noise with a cascaded
  noise figure, EDFA ASE, photodiode shot and thermal noise, post-photodiode amplifier noise, LO
  phase noise, driver nonlinearity (OIP3, HD2), MZM bias drift (Ornstein-Uhlenbeck process),
  adjacent WDM-channel crosstalk. Per-branch impairments: MZM1 bias error and laser power offset
  (`laser_dP_dB`) are set separately for each branch; the MZM2 bias error is common to all branches.
- **Receiver and metrics:** block phase tracking and an optional fractionally spaced (T/2)
  equaliser trained on known symbols; EVM, SNR and BER (SER for APSK, which has no bit mapping); C/I split into adjacent-channel
  interference, intermodulation and LO spurs; noise-power ratio (NPR); drive sweeps with the optimum
  modulation index; a per-source noise budget; a spur check that flags parasitic lines near each
  output.

## Validation

- Simulated line amplitudes agree with the closed-form expressions (13′) and (16) of the corrected
  derivation (`mwp_converter/analytic.py`; `tests/test_lines_13prime.py`,
  `tests/test_quadrature_16.py`).
- Multi-carrier lines and IM3 products agree with a Jacobi-Anger multitone expansion
  (`analytic.lines_multitone`, `tests/test_lines_multitone.py`).
- 258 tests in total: 249 fast and 9 marked `slow`.

## Installation

Requires Python 3.11 or newer; CI runs the fast tests on Python 3.11 and 3.12.

```bash
git clone https://github.com/Arcry/microwave-photonic-converter-sim.git
cd microwave-photonic-converter-sim
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[app]"
```

Add the `dev` extra (`".[app,dev]"`) to run the tests and the notebook.

## Quick start

Activate the virtual environment (`source .venv/bin/activate`) or prefix the commands with
`.venv/bin/`. The command-line tool and the Python snippet below run from the root of the cloned
repository: configs are looked up as `configs/...` relative to the current directory.

Command line:

```bash
mwp-figures --fig all --quick --out figures/
mwp-figures --config configs/realistic.toml --fig 8 --out figures/
mwp-figures --config configs/router.toml --fig 12 --quick
```

Flags override the config: `--fc`, `--flo 5.5,9,17`, `--direction lower|upper`, `--rs`,
`--beta1`, `--beta-m`, `--carriers`, `--routes`. `--fig` takes `all` or a figure number from 1 to 14.

Python:

```python
from mwp_converter.params import load_config, quick
from mwp_converter.model import simulate
from mwp_converter.signals import measure

cfg = quick(load_config("configs/realistic.toml"))
res, tx, fs = simulate(cfg.plan, cfg.sim, cfg.imp, cfg.comps, i=0)  # branch 1
f_out, sideband = cfg.plan.line_info(0)
m = measure(res.I, fs, f_out, sideband, cfg.sim, tx, carrier=cfg.plan.routes[0].carrier)
print(f"output {f_out:.1f} GHz: EVM {m['evm_pct']:.1f} %, SNR {m['snr_evm_dB']:.1f} dB")
```

Interactive page: `streamlit run app.py`. Pick a config, edit carriers and routes, and
inspect spectra, waveforms, constellations, component responses, interference and the noise budget
at any point of the chain.

Notebook: `notebooks/demo.ipynb`. It loads configs from `../configs/`, so run it from the
`notebooks/` folder.

## Dataset generator

`mwp-dataset` (extra `dataset`: `pip install -e ".[dataset]"`) expands a TOML specification into a list of
scenarios (frequency plan × drive level × impairment set), simulates each one and writes labelled records in shards:
signal envelopes and photocurrents in HDF5, labels, spectra and symbols in Parquet. Commands: `list` (counts and
cost estimate, no simulation), `generate` (resumable, parallel) and `report`. Specifications live in
`configs/dataset_*.toml`; see `docs/model_ru.md`.

## Configurations

| File | Contents |
|---|---|
| `configs/default.toml` | Ideal model: one carrier at 30 GHz, three branches (LO 5.5 / 9 / 17 GHz → outputs 19 / 12 / 4 GHz), unlimited bandwidths, no noise |
| `configs/realistic.toml` | The same plan with component bandwidths and noise sources on: input C/N 20 dB, EDFA, bias drift, finite ER 30 dB |
| `configs/router.toml` | Carrier router, ideal: 4 carriers at 29.6–30.2 GHz, 0.15 GBd, each routed to 19.8 GHz |
| `configs/router_realistic.toml` | Carrier router with losses, noise, EDFA and driver nonlinearity |
| `configs/example_s21.csv` | Example measured S21 for a `csv` frequency response |
| `configs/dataset_smoke.toml`, `dataset_pilot.toml`, `dataset_v1.toml` | Dataset generator specifications: a minimal low-frequency set, a small set and the full set |

## Testing

```bash
.venv/bin/python -m pytest tests -q -m "not slow"   # fast tests, about 2 minutes
.venv/bin/python -m pytest tests -q                 # all tests, including `slow`
```

## Documentation

- [`docs/model_ru.md`](docs/model_ru.md): detailed model description in Russian: conventions (β,
  MZM bias, extinction ratio, RIN, spectrum inversion, sampling rate), component responses, each
  noise source, multi-carrier routing, interference metrics and the interactive page.
- [`docs/ml_roadmap.md`](docs/ml_roadmap.md): planned ML work: neural digital predistortion, a
  learned blind receiver, a differentiable twin, surrogate models and fault detection.

## Citing

If you use this software, please cite it using [`CITATION.cff`](CITATION.cff) (GitHub shows a
"Cite this repository" button). The DOI of all versions is [10.5281/zenodo.24839432](https://doi.org/10.5281/zenodo.24839432).

## License

The source files of this repository are released under the [MIT License](LICENSE).

This package depends on OptiCommPy, which is distributed under GPL-3.0. The source files of this
repository are MIT-licensed; a combined installation including OptiCommPy is subject to the terms
of GPL-3.0.
