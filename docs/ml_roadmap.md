# ML roadmap

The simulator in this repository is a time-domain digital twin of a microwave-photonic frequency
converter for satellite transponders. It produces labelled waveforms, spectra and constellations at
every point of the block diagram, under configurable component bandwidths, noise and
nonlinearities. This makes it a natural data source and test bench for machine-learning methods.
This document lists the directions we consider and the order in which we plan to pursue them.

The multi-carrier routing model referred to below (K input carriers, N branches, C/I, ACI/IMD, NPR,
drive sweep) is introduced in PR #1.

## Directions

### 1. Neural digital predistortion (DPD) for multi-carrier operation — not pursued

We measured the headroom before training any network. In this model the link is limited by uplink
noise, not by intermodulation, and a classical polynomial predistorter recovers most of what
remains. The results will be reported separately; the direction is not pursued.

### 2. Learned blind receiver

**Problem.** The current receiver is data-aided: timing, gain, phase and equalizer taps are
estimated from known symbols.

**Idea.** Train a neural receiver that equalizes and recovers carrier and timing blindly. Candidate
architectures: a CNN or a transformer equalizer with recovery heads.

Baselines:
- Costas carrier recovery;
- Gardner timing recovery;
- a decision-directed LMS equalizer.

Impairments to cover:
- LO phase noise;
- BPF group-delay ISI;
- bias drift;
- frequency offset.

**Key question.** Generalization to configurations that were not seen in training: other frequency
plans, filters and drive levels.

### 3. Differentiable twin and inverse design — not planned

Not planned: the branches are optically independent, so an exhaustive search over the frequency
plan is cheap and gradients have little to gain.

**Idea.** Port the signal chain to JAX or PyTorch so that it becomes differentiable end to end.
Then optimize the design by gradient descent for a given routing table. Design variables:
- LO frequencies;
- BPF widths and orders;
- the drive level.

Constraints:
- no spurious coincidences;
- C/I above a target;
- a size, weight and power (SWaP) proxy as a cost term.

### 4. Surrogate model and Bayesian optimization of the frequency plan

**Idea.**
- Train a fast neural surrogate of the simulator, 10³–10⁴× faster.
- Use it for multi-objective Bayesian optimization of frequency plans.
- Use reinforcement learning for dynamic carrier routing under changing beam traffic.

### 5. Health monitoring and fault detection

**Idea.** Detect and localize degradations from photocurrent spectra:
- MZM bias drift;
- laser RIN growth;
- EDFA gain drop;
- filter detuning.

This is anomaly detection with labels that come for free from the simulator. In this architecture
a bias drift barely affects link quality, so diagnosis is treated as a benchmark task on wideband
spectra rather than as an on-board control loop. We also measured the accuracy headroom before
training any network: a classical fit with the simulator in the loop comes close to our reference
estimator, so here a network is of interest for speed rather than accuracy.

### 6. Open dataset and benchmark

**Idea.** Publish simulated spectra, constellations and point-of-diagram signals with impairment
labels on Zenodo or HuggingFace, together with baseline models for directions 2 and 5.

## Plan

1. **Dataset and benchmark (direction 6)** with classical baselines.
2. **Surrogate model (direction 4)**, if the benchmark shows headroom over the analytic envelope
   model.

The other directions are kept as ideas, without a commitment.

## Out of scope for now

- Hardware measurements; the simulator stays the only data source until a laboratory set-up is
  available.
- Downlink and ground-terminal modelling beyond an additive C/N term.
