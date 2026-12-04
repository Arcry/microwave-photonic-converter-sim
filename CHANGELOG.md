# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/).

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

[1.0.0]: https://github.com/Arcry/microwave-photonic-converter-sim/releases/tag/v1.0.0
