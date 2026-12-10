# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/).

## [1.1.0] - 2026-12-05

### Added

- Predistorter hook `pre(x, fs) -> x'` over the composite input envelope (parameter `pre=None` of
  `make_multicarrier_baseband`, `interference.ci_runs`, `npr` and `drive_sweep`; default behaviour is unchanged). The
  envelope is not renormalised after `pre`; the actual drive RMS is returned as `drive_rms`.
- `mwp_converter.evaluate`: `evaluate_predistorter` (EVM with and without the equalizer, C/I, C/IMD, C/ACI, NPR and
  drive RMS per branch) and `observe` (input envelope and branch photocurrent at the dataset record rate).
- Labelled dataset generator `mwp_converter.dataset` and the `mwp-dataset` command (`list`, `generate`, `report`):
  deterministic scenario expansion from a TOML specification, per-scenario records (waveforms, spectra, symbols,
  analytic and noise labels), HDF5 and Parquet shards with atomic writes and resumable runs. Specifications:
  `configs/dataset_smoke.toml`, `dataset_pilot.toml`, `dataset_v1.toml`.
- Optional extra `dataset` (`h5py`, `pyarrow`, `pandas`).
- `budget.noise_budget`: per-row field `delta_inv_wave` (power of the difference between the receiver symbols of a source
  run and of the floor run, normalised by the reference power) and the parameter `sources` (compute only the named
  sources; `None` keeps the previous rows and their order).
- `analytic.field_lines` (optical field lines at the photodiode for a branch), the parameters `wdm` and `input_bw` of
  `analytic.noise_contributions` (WDM response in the RIN and ASE formulas; input band-pass filter correction of the input
  C/N) and `analytic.noise_approx` (sources whose closed-form formula is an approximation for a branch). Defaults keep the
  previous numbers.

### Changed

- `analytic.ci_envelope`: optional parameter `comps` applies the MZM2 frequency response to the carrier weights
  (default `None` keeps the previous numbers bit for bit).
- The dataset worker pool uses the `spawn` start method.
- `budget.noise_budget`: the LO phase-noise row uses the table profile from the configuration.
- Zenodo DOI added to the README and `CITATION.cff`.
- CI installs the `dataset` extra and runs pytest with a 600 s stack-dump timeout; the test configuration clears
  Streamlit caches after each test.

### Fixed

- The dataset generator raises an error instead of hanging when a pool worker dies.

## [1.0.0] - 2026-12-04

First packaged release. The full list of modelled effects is in the
[What is modelled](README.md#what-is-modelled) section of the README.

### Added

- Time-domain simulation of a multi-band microwave-photonic frequency converter with multi-carrier
  input and K-to-N carrier routing; PSK and 16/32APSK signals with RRC or rectangular pulses.
- Component, noise and distortion models, including per-branch MZM1 bias error and laser power
  offset (`laser_dP_dB`).
- Receiver and metrics: EVM, SNR, BER (SER for APSK), C/I split, NPR, drive sweeps, per-source
  noise budget, spur check.
- Validation against closed-form line amplitudes (13′) and (16) and a Jacobi-Anger multitone
  expansion.
- TOML configuration files, Streamlit page `app.py`, demo notebook and the `mwp-figures`
  command-line tool.
- Packaging with `pyproject.toml` (extras `app` and `dev`), a GitHub Actions workflow running the
  fast tests and pyflakes on Python 3.11 and 3.12, MIT license and `CITATION.cff`.

[1.1.0]: https://github.com/Arcry/microwave-photonic-converter-sim/releases/tag/1.1.0
[1.0.0]: https://github.com/Arcry/microwave-photonic-converter-sim/releases/tag/1.0.0
