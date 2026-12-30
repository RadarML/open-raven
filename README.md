# RAVEN on Tartan*

A from-scratch PyTorch implementation of **RAVEN** (Sen, Mohammad, Mukhopadhyay,
*RAVEN: Radar Adaptive Vision Encoders for Efficient Chirp-wise Object Detection
and Segmentation*, CVPR 2026, [arXiv:2604.04490](https://arxiv.org/abs/2604.04490)),
trained and evaluated on the **Tartan\*** dataset.

RAVEN turns raw FMCW radar ADC samples into bird's-eye-view detection and
free-space maps with state-space models: one small SSM per receive channel
along fast time, an attention mixer across antennas, and one SSM along the
chirps. Because the chirp SSM is causal, the maps can be decoded from any
chirp prefix, and a frame can exit early once its latents stop changing.

No official code was available; this implementation follows the paper's text
and supplement. Section [What the paper states and what is inferred](#what-the-paper-states-and-what-is-inferred)
lists every value that had to be reconstructed. The paper evaluates on
RADIal and RaDICaL (automotive radars with human or lidar-box annotations);
Tartan\* has neither task defined, so the tasks here are ours and are described
in [Tasks on Tartan\*](#tasks-on-tartan). Numbers are therefore **not
comparable** with the paper's tables.

## Layout

| File | Contents |
| --- | --- |
| `raven/ssm.py` | Mamba block in pure PyTorch, with grouped (per-channel) parameters and streaming state |
| `raven/model.py` | The five RAVEN stages, input scaling and initialisation, prefix decoding, early exit, parameter/MAC accounting |
| `raven/tasks.py` | BEV grid, the `Frame` and `Maps` data types, target encoding, the training objective, detection decoding, metrics |
| `raven/data.py` | Tartan\* radar frames and their static background, label generation, the dataset of each split |
| `raven/run.py` | Optimiser schedule, the Lightning module, loading a run for evaluation |
| `prepare_labels.py`, `train.py`, `evaluate.py` | The three pipeline steps |
| `diagnose.py` | Where azimuth is lost: localisation at the labels against a classical FFT map, and probes of the model's features |
| `configs/default.yaml` | Every setting of the experiment (Hydra) |
| `configs/tartanstar_splits.yaml` | Official Tartan\* train/test split (copied from the SDK) |
| `slurm/*.sbatch` | One job script per pipeline step, and `sweep.sbatch` for the 50 k-iteration comparison runs |
| `tests/` | Unit tests (synthetic) and dataset integration tests |
| `third_party/` | Git submodules of the radarML infrastructure, each pinned to a release: [`nrdk`](https://github.com/RadarML/nrdk) v0.4.1, [`abstract-dataloader`](https://github.com/RadarML/abstract-dataloader) v0.5.0 (both installed from here), [`red-rover`](https://github.com/RadarML/red-rover) v0.3.5 (not used; see [Infrastructure](#infrastructure)) |

## Running

The environment is managed with [uv](https://docs.astral.sh/uv/): `pyproject.toml`
declares the dependencies, `uv.lock` pins them, and every command goes through
`uv run`.

```sh
git submodule update --init   # third_party/ (or clone with --recurse-submodules)
uv sync                       # Python 3.12, PyTorch 2.12, the Tartan* SDK (needs SSH access to it)
uv run pytest                 # dataset tests are skipped where Tartan* is not mounted

mkdir -p /data0/projects/open-raven/logs
sbatch slurm/labels.sbatch                # 1. targets  -> /data0/projects/open-raven/labels
sbatch slurm/train.sbatch baseline        # 2. training -> /data0/projects/open-raven/results/raven/baseline
sbatch slurm/evaluate.sbatch /data0/projects/open-raven/results/raven/baseline   # 3. test scores, cost, figures
uv run diagnose.py /data0/projects/open-raven/results/raven/baseline   # 4. azimuth diagnostics (CPU, ~15 min)

sbatch --array=0-4%8 slurm/sweep.sbatch   # seeds and ablations, 50 k iterations each
sbatch --array=5-7%8 slurm/sweep.sbatch   # the two Tartan*-specific variants and their combination
```

Submit from the repository root. Each job script is a thin wrapper around one
command (`uv run prepare_labels.py`, `uv run train.py`, `uv run evaluate.py`)
with its resources stated explicitly. Code and environment live in the home
directory and only artifacts go to `/data0/projects/open-raven`, as the cluster
requires. Any setting can be overridden on the command line in Hydra's syntax,
e.g. `uv run train.py meta.version=short meta.steps=1000 data.train_stride=4`
(or `sbatch slurm/train.sbatch short meta.steps=1000`). The scripts use a GPU
only when `CUDA_VISIBLE_DEVICES` grants one (as Slurm does); started by hand on
a shared node they stay on the CPU.

A run of `train.py` is a directory in the layout of `nrdk.framework.Result`:
the composed configuration (`.hydra/`), TensorBoard logs (`tensorboard
--logdir /data0/projects/open-raven/results`), `checkpoints/` (the best by
`score/val`, the latest, and `last.ckpt`) and `checkpoints.yaml`.
`evaluate.py` and `diagnose.py` write to its `eval/`. The runs reported below
were trained with the scripts that preceded the NRDK (commit `94787cf`) and
live in `/data0/projects/open-raven/runs/<name>` (`config.yaml`, `log.jsonl`,
`best.pt`); `evaluate.py` and `diagnose.py` load them as they are
(`raven.run.legacy`).

## Infrastructure

The code is built on the radarML infrastructure, as submodules in
`third_party/`:

* **[abstract-dataloader](https://github.com/RadarML/abstract-dataloader)** --
  a split is an `abstract.Dataset` of traces, each a `tartanstar.Trace` (the
  Tartan\* SDK implements the same interfaces) that pairs the SDK's radar
  sensor with `raven.data.Labels`, a sensor over the trace's label file,
  synchronised by each frame's first chirp loop. `raven.data.ToFrame` (sample
  transform) and `Collate` turn samples into batches of
  `raven.tasks.Frame`; `ADLDataModule` serves the splits; `RavenObjective`
  follows the `Objective` protocol (a loss and metrics per frame).
* **[nrdk](https://github.com/RadarML/nrdk)** -- training is the NRDK's
  Lightning module (`raven.run.RavenModule` adds whole-split validation scores),
  configured by Hydra in the NRDK's conventions, with its TensorBoard logger,
  results layout, guard against overwriting a run, and image tiling.
* **[red-rover](https://github.com/RadarML/red-rover)** is not used.
  Its `roverd` reads datasets in the rover format, and Tartan\* has its own
  format and SDK. Its timestamp tools do not cover what the Tartan\* radar
  needs either: `reconstruct_clock` recovers the acquisition clock of a
  stream that loses chirp loops without marking them (see
  [Tasks](#tasks-on-tartan)). The submodule stays pinned for reference.

The refactor onto this infrastructure was checked against the code before it
(commit `94787cf`) on CPU: identical initial weights for a given seed,
identical calibration, the same training and validation frames and the same
samples (radar, background, targets), the same constant-mask score, identical
maps of the baseline checkpoint, the same loss (to float32 rounding), and the
same evaluation scores at every prefix, under both early exits and per scene
category. Differences: validation logs to TensorBoard instead of
`log.jsonl`, and the SDK's radar sensor keeps each trace's chirp-loop
timestamps in memory, about 4.4 GB for the training split.

## The model

| Stage | Module | Maps |
| --- | --- | --- |
| Per-RX fast-time SSMs | `ChannelEncoder` | `(N_c, N_rx, N_s, 2)` I/Q → `(N_c, N_rx, 2)`: an independent Mamba(2) per channel, mean-pooled over the samples |
| Cross-antenna mixer | `AntennaMixer` | `(N_c, N_rx, 2)` → `(N_c, C)`: RX tokens, learned TX queries attending to them, a 2-d feature for every TX–RX pair |
| Chirp-wise SSM | `ChirpEncoder` | `(N_c, C)` → `(N_c, D)`: two-layer MLP, then a causal Mamba(D) over the chirps |
| Projection | `GridDecoder.project` | `(L, D)` → `(T, H, W)`: 1×1 convolution to `H·W` channels, chirps pooled to `T` bins |
| Decoders | `GridDecoder` | `(T, H, W)` → task map: two conv–norm–SiLU blocks with bilinear upsampling and a 1×1 head; one decoder per task |

`Raven.decode(z, prefixes)` decodes any set of chirp prefixes through the same
decoders, `Raven.exit_length` implements the latent-novelty rule (Sec. 3.3.2),
and `Raven.infer_early_exit` runs a frame as a stream that stops at the exit.

**Mamba.** `mamba_ssm`'s CUDA kernels cannot be built on this cluster (no
`nvcc`), so `raven/ssm.py` implements the block itself with the same
parameterisation and initialisation and a sequential scan. It is tested
against a literal transcription of the defining equations, for causality, and
for streaming equivalence. A cross-check against `mamba_ssm` is included but
is skipped here because the package is not installed; it has not been run.

### What the paper states and what is inferred

Stated: the stage structure and equations, SSM settings (state 16, kernel 4,
expansion 2), mixer width 64 with 8 heads and ×4 FFN, grid 32×56, map sizes,
the prefix objective, the exit rule with τ = 0.2, the optimiser settings, and
per-block parameter and MAC counts (supplement). Not stated, and reconstructed
so that the per-block parameter counts come out:

| Quantity | Value | Evidence |
| --- | --- | --- |
| Chirp-token width `C` (output of the mixer) | 32 | mixer block: 65,442 parameters vs. 0.065 M in the paper |
| Chirp-encoder width `D` | 256 | chirp block: 512,000 vs. 0.514 M |
| Chirp pooling bins `T` | 8 | decoder block: 925,876 vs. 0.927 M (dominated by the two `D → H·W` projections) |
| Early-exit block length `K`, prefix set | 32; {32, 64, …, 256} | `T` blocks of `K` chirps in a 256-chirp frame |
| Decoder widths | 16, 8 | ours; the remaining ~6 k decoder parameters |
| Normalisation in the decoders | GroupNorm(1, ·) | the paper writes "LN" on feature maps |

With these, the paper's RADIal configuration has **1,507,350 parameters (paper:
1.51 M)**; `tests/test_raven.py` pins the per-block counts.

*MACs.* `Raven.complexity` counts multiply–accumulates explicitly, including
the SSM projections and scan. For the paper's configuration this gives 1.27 G
per 256-chirp frame against the paper's 1.02 G. The paper does not name its
counting tool, and its channel-SSM figure could not be reproduced. Two blocks
can be explained. The decoders match (0.260 G, paper 0.261 G) when the
projection is applied to every chirp before pooling, as the paper writes it;
we pool first, which is mathematically identical (asserted in the tests) and
8× cheaper, and `evaluate.py` reports both orders. The chirp block matches
(0.059 G by our arithmetic, paper 0.060 G) if only the layers that `mamba_ssm`
invokes as modules are counted, which is what hook-based counters see; our
explicit count for that block is 0.137 G.

### Input conditioning and initialisation

The paper feeds "raw ADC samples" and gives neither a scaling of the input nor
an initialisation, apart from N(0, 1) for the mixer's embeddings. Taken
literally (raw or standardised samples, PyTorch defaults) the model did not
learn on Tartan\*: asked to fit two frames of one outdoor recording, it
produced the same maps and the same detections for both. Three things stood in
the way. Each is handled in one place and can be switched off.

1. **Static background** (`data.background`, `RadarStream.background`). Every
   chirp of a recording carries the same waveform: TX leakage and reflections
   off the rig. In 16 recordings it held 53–98 % of the signal power (most
   outdoors, where returns are weak). It is a waveform, not an offset
   (removing a constant per channel leaves 96–99 % of the power), and it
   differs between recordings (correlation with the average over recordings:
   0.06–0.88), but it is stable within one (the two halves of a recording
   agree to within 0.5 % of its power). It is therefore estimated per recording
   and subtracted from every chirp. The estimate is the median over 256 block
   averages: while the rig stands still the scene does not average out, and
   the median keeps such stretches out of the estimate.
2. **Scale per chirp** (`model.input_norm: chirp`). Without the background,
   the level of a frame spans more than 20 dB (RMS 11–170 ADC units between
   open ground at night and indoor walls). The pooled SSM features behave
   like energies, so under one fixed input scale quiet scenes give features
   200 times smaller than loud ones. Every chirp is therefore divided by its
   own RMS over all channels and samples. This acts on single chirps, so the
   encoder stays causal along the chirps; the absolute level is given up.
3. **Scale between the stages** (`ChirpEncoder`, `Raven.calibrate`). A Mamba
   block expects tokens of unit scale: its reference architecture normalises
   before every block. RAVEN chains blocks without normalisation, and with
   default initialisations the pooled feature of a receiver comes out anywhere
   between 0.003 and 7 (median 0.02; three seeds), next to antenna embeddings
   of unit scale, and the chirp latents near 0.001, far below the biases of
   the projection that reads them. Two measures restore unit scale without
   adding anything to the architecture: the two token layers use He
   initialisation (tokens at 0.7 instead of 0.06), and before the first step
   the output projections of the receiver SSMs and of the chirp SSM are
   rescaled once, so that pooled features and latents have unit RMS on 64
   training frames.

How much a freshly initialised model responds to its input, as the share of
the chirp latents' power that differs between the frames of one recording
(six frames of each of six recordings, after `Raven.calibrate`, on CPU):

| Background removed | Input scale | Outdoor and night recordings | Indoor recordings |
| --- | --- | --- | --- |
| yes | per chirp | 0.8 %, 1.0 %, 3.1 % | 0.9 %, 2.0 %, 2.6 % |
| yes | fixed | 0.01 %, 0.01 %, 0.06 % | 2.3 %, 3.0 %, 4.6 % |
| no | per chirp | 0.01 %, 0.01 %, 0.18 % | 0.2 %, 0.5 %, 0.6 % |
| no | fixed | 0.01 %, 0.01 %, 0.06 % | 0.4 %, 0.7 %, 0.8 % |

The end-to-end check is to fit two frames of one recording (90 Adam steps on
CPU). A model that reads its input ends with a separate map for each frame
and one detection per frame, on that frame's object:

| Variant | Outdoor pair (targets differ in 51 % of the cells) | Night pair (targets differ in 11 %) |
| --- | --- | --- |
| As configured | mIoU 0.98, F1 0.86 | mIoU 0.96, F1 0.76 |
| Background kept | mIoU 0.98, F1 0.84 | mIoU 0.91, F1 0.44: identical maps, both objects in both frames |
| No `calibrate` | mIoU 0.74, F1 0.49: both objects in both frames | not run |
| Fixed input scale | mIoU 0.95, F1 0.75 | not run |

These are checks of the plumbing on a handful of frames, not results; whether
the choices carry over to full training is what the constant-mask reference
in [Evaluation](#evaluation) and the [sweep](#sweep-50-k-iterations-per-run)
are for.

### Variants for a TDM radar (ours, off by default)

Two options, both off in the configuration, address what the
[diagnostics](#why-detection-fails-azimuth) show to be missing on Tartan\*:

* `model.front_end: beams` puts a `Beamformer` before the receiver SSMs: a
  complex `12 × 12` matrix, applied sample by sample and learned with the rest
  of the model, initialised as a unitary DFT across the three transmitters of
  each receiver. On the AWR1843AOP the transmitters span azimuth, so the
  receiver SSMs start out seeing three azimuth beams per receiver (0° and
  ±42°) instead of three TX–RX pairs; phase differences, which pooling
  discards, become energy differences, which it keeps. 288 parameters and
  0.075 GMACs per frame.
* `grid.det_radius: [1, 22]` widens the detection target's positive patch in
  azimuth from ±1 cell (±0.45°, RADIal's 3 × 3 patch) to ±22 cells (±9.8°),
  closer to the radar's resolution. Offsets are regressed in units of the
  half-size, so the decoded positions are unchanged. With 15 times as many
  positive cells, the focal loss starts about 15 times larger; the loss
  weights are left at RADIal's so that the run changes one thing.


## Tasks on Tartan\*

Tartan\* is a handheld rig: a TI AWR1843AOP radar (3 TX × 4 RX, TDM, 77 GHz,
512 samples per chirp), an Ouster OS-Dome lidar, stereo cameras, and derived
products including a lidar-visual-inertial trajectory and camera panoptic
segmentation. `configs/default.yaml` holds every number below.

**Frame.** The radar records a continuous stream of chirp loops (one chirp per
TX every 0.625 ms). A frame is 256 consecutive loops (160 ms) centred on a
reference time: the camera frame closest to the middle of a lidar scan, so
that the lidar (free space) and camera (object) labels describe the same
instant. Labels are produced at 2 Hz. The 12 TX–RX virtual channels play the
role of the receive channels, each with its own fast-time SSM, as the paper
does for its TDM dataset; the mixer has 3 TX queries. The model has 1,494,902
parameters.

**Lost chirp loops.** The stream is missing whole loops that the dataset does
not flag: at host stalls the recorded sequence skips ahead by an integer
number of loop periods. In the four traces we examined this happens once
every 0.7–3 s and removes 0.08–0.4 % of the loops; `complete` only marks
zero-filled loops. We checked on raw data that the signal's loop-to-loop
coherence drops exactly at these positions. Loop timestamps are host arrival
times with millisecond jitter, so `reconstruct_clock` rebuilds the acquisition
clock from them (a running minimum over the loops that follow), and frames
that span a gap are discarded (9.5 % of all candidate frames). The loops of
every remaining frame are evenly spaced in time.

**Grid.** Polar, radar-centred, levelled with gravity and aligned with the
radar's heading: range 0–20.42 m (the radar's 512 range bins), azimuth ±50°
(inside the camera's field of view, which the object labels need). Map sizes
are the paper's: detection 128×224 (16 cm × 0.45°), segmentation 256×224.

**Free space (segmentation).** The lidar scan is deskewed to the reference
time with the trajectory. Points up to 0.3 m above the radar are binned on the
polar grid; a point is *elevated* if it is 0.25 m above the lowest point
within one cell, and a cell with three elevated points in its neighbourhood is
an obstacle. Free space reaches, along each azimuth, to the first obstacle;
slivers narrower than five azimuth bins are closed. The test is local, so it
needs no ground-plane fit and tolerates slopes. Directions in which the lidar
sees no obstacle are free up to the maximum range.

**Objects (detection).** Instances of people, vehicles, large vehicles and
cycles from the camera panoptic labels (confidence ≥ 0.5) are located with the
lidar points that project into their masks: the nearest range cluster holding
at least 30 % of the points (and at least 10) is the object, which rejects
background seen around or through a mask. The label is the centroid of that
cluster, i.e. of the visible surface, not of a 3-D box. The head is
class-agnostic, as in the paper; classes are stored for analysis.

**Frames are skipped** when the radar window has a gap (9.5 % of the 739,845
candidate frames), the rig leans more than 20° (1.4 %), the trace has no
trajectory (five traces, 1.1 %), panoptic labels are missing (1.0 %), the
camera and lidar are more than 20 ms apart (0.4 %), or the trajectory is
bridged by the IMU alone. 640,525 frames (86.6 %) are labelled.

**Splits.** The official location-based split: 325 training and 68 test
traces. Every tenth training trace is held out for validation (model
selection); the test traces are only touched by `evaluate.py`.

| Split | Traces (indoor / outdoor / night / offroad) | Labelled frames | With objects | Objects |
| --- | --- | --- | --- | --- |
| train | 290 (144 / 88 / 33 / 25) | 458,240 | 34.6 % | 361,225 |
| val | 32 (16 / 14 / 1 / 1) | 58,173 | 50.6 % | 83,285 |
| test | 66 (35 / 11 / 10 / 10) | 124,112 | 31.4 % | 81,948 |

Training objects are 66 % vehicles, 29 % people, 3 % cycles and 2 % large
vehicles. Training at the paper's 165 k iterations of batch 8 sees 1.3 M
frames, about three passes over the training set (RADIal's 6.6 k frames get
200).

Limitations worth keeping in mind:

* The labels are automatic, not human annotations. Object labels need the
  camera, so objects it misses (darkness, occlusion) are unlabelled.
* The radar's 12-element virtual array, spread over azimuth and elevation,
  resolves angle far more coarsely than the label grid.
* The static background is estimated from the whole recording. A deployed
  system would measure it once, or track it with a running estimate.
* With one pooled token per receiver (the paper's setting), a receiver's
  feature hardly depends on the carrier phase of a return. For a single
  reflector it changes by under 1 % over a full turn of phase, against 26 %
  per dB of amplitude (measured on the initialised receiver SSMs; it follows
  from pooling the output of a time-invariant filter, which a time shift
  leaves unchanged). The phase differences between antennas that encode a
  reflector's angle therefore do not reach the mixer; what reaches it are
  amplitudes per channel and chirp. In the DDM waveform of RADIal every
  receiver sees the coded sum of all transmitters, so by our reasoning those
  amplitudes vary with angle from chirp to chirp. Tartan\*'s radar is TDM,
  where an isolated reflector has the same amplitude in every channel, and
  angle has to come from weaker cues (interfering reflectors, motion across
  the frame). We expected azimuth to be the weak point of this architecture on
  this dataset, and the [results](#results) bear that out.

## Training

| | Paper (RADIal) | Here |
| --- | --- | --- |
| Optimiser | Adam, lr 1e-4, weight decay 5e-6, batch 8 | same |
| Length | 200 epochs (≈165 k iterations) | 165 k iterations |
| Schedule | not stated | 1 k warm-up iterations, cosine decay to 1e-5 |
| Objective | focal + smooth-L1 (detection), Jaccard (free space), summed over prefixes | same, with RADIal's weights 1 / 100 / 100 |
| Regression targets | — | offsets in units of the positive patch's half-size, i.e. in cells for RADIal's 3 × 3 patch (RADIal normalises with dataset statistics) |
| Input | raw ADC samples | raw I/Q minus the recording's static background, every chirp scaled to unit RMS |
| Initialisation | N(0, 1) mixer embeddings; otherwise not stated | the same, He initialisation for the token layers, and one data-dependent rescaling ([details](#input-conditioning-and-initialisation)) |
| Gradient clipping | not stated | global norm 1000, a safety net only |

Set `optimizer.warmup=0 optimizer.lr_final=1e-4` for a constant rate.

## Evaluation

`evaluate.py` scores a checkpoint at every prefix length, under the early-exit
rule, and per scene category, and reports parameters, MACs and GPU latency.

* **Free space:** mIoU, the mean per-frame IoU (as RADIal), and the pooled IoU.
  Next to it stands the mIoU of a *constant mask*: the cells that are free in
  most training frames, predicted for every frame. A free-space score only
  means something relative to it, since a model that ignores the radar can
  reach it. `train.py` logs the same reference for the validation split
  (`constant_mask/val`).
* **Detection:** RADIal's protocol — precision and recall averaged over
  confidence thresholds 0.1 … 0.9 (mAP, mAR), their harmonic mean (F1), and
  mean absolute range and azimuth error of matched detections — with two
  documented departures: a detection matches an object when their centres are
  within 1 m (RADIal intersects fixed car-sized boxes, which do not suit
  people), and matching is one-to-one. The area under the precision–recall
  curve (AP) is reported as well.
* **Early exit:** every frame is scored at its own exit length, for two
  thresholds τ: the paper's 0.2, and the knee of the mean block-novelty curve
  of the trained model on validation frames (`knee_threshold`), which is how
  the paper arrives at its value for RADIal. Cost is averaged over the exit
  lengths.
* **Latency** is measured with this implementation's sequential scan and is
  not comparable with the paper's CUDA-kernel figures.

## Results

Main run `baseline`: 165 k iterations as configured (13.3 h on one RTX PRO
6000 at 3.47 it/s, GPU busy 93 % of the time). The checkpoint with the best
validation score (step 150 k) was scored on every fourth labelled frame of the
test split: 31,056 frames, 20,488 objects.

| Chirps | mIoU | F1 | mAP | mAR | AP | GMACs | ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 0.591 | 0.014 | 0.013 | 0.016 | 0.011 | 0.14 | 14.6 |
| 64 | 0.593 | 0.013 | 0.011 | 0.017 | 0.011 | 0.26 | 15.1 |
| 128 | 0.595 | 0.014 | 0.012 | 0.017 | 0.012 | 0.48 | 16.1 |
| 256 | 0.598 | 0.014 | 0.011 | 0.017 | 0.012 | 0.93 | 18.3 |
| constant mask | 0.449 | | | | | | |
| *paper, RADIal, full frame* | *0.90* | *0.93* | *0.95* | *0.92* | | *1.02* | *20.1* |

`runs/baseline/eval_test.json` has every prefix and the per-category
scores. In short:

* **Free space is learned.** The model beats the constant mask by 0.15 mIoU
  on test, in every scene category (indoor 0.593 vs 0.387, outdoor 0.642 vs
  0.486, night 0.592 vs 0.477, offroad 0.548 vs 0.442). It gets there within
  the first 10 k iterations; the training loss keeps falling afterwards, the
  validation score does not.
* **Detection is not.** F1 stays near 0.01 throughout training and on test.
  The predicted objectness map is nearly flat (examples in
  `runs/baseline/figures/`).
* **Prefixes and early exit.** 32 chirps score within 0.007 mIoU of 256 at
  16 % of the MACs. Under the paper's τ = 0.2, 61 % of test frames are read
  in full (mean 187 chirps, 0.69 GMACs, mIoU 0.596): the trained model's
  block novelty stays at 0.26–0.37, above the paper's threshold. The knee of
  our validation curve, τ = 0.291, gives a mean of 129 chirps, 0.48 GMACs and
  mIoU 0.594.

### Why detection fails: azimuth

`diagnose.py` on 800 validation frames (2,218 objects) of the same
checkpoint. Localisation takes the strongest cell at each labelled object's
range and compares its azimuth with the label; chance is the same
predictions shuffled across objects.

| Map | Median azimuth error | Chance | Within 10° |
| --- | --- | --- | --- |
| RAVEN detection map | 23.6° | 28.1° | 25 % |
| Range-azimuth FFT (sign that matches the labels) | 21.6° | 27.1° | 30 % |
| Range-azimuth FFT (other sign) | 30.1° | 27.3° | 18 % |

Probes (ridge and 15-NN, 8 folds grouped by trace, 257 single-object frames)
from the receiver features, the mean latent and the last latent predict a
lone object's azimuth no better than its mean (R² −0.15 to −0.03) and its
range weakly (R² −0.13 to 0.17).

So the radar itself carries little azimuth (a classical FFT beats chance by
5°, with a median error of 22°), and what reaches the model's features is
not linearly or locally decodable. The task asks for far more: training
targets 1.3° wide and a 1 m match radius, about 6° at the median object range
of 9.4 m, against a 3-element azimuth aperture that resolves about 38°. This
is the limitation anticipated in [Tasks on Tartan\*](#tasks-on-tartan); the
[variants](#variants-for-a-tdm-radar-ours-off-by-default) and the sweep below
test two ways around it.

### Sweep (50 k iterations per run)

`slurm/sweep.sbatch`, eight runs of 50 k iterations, scored on validation
frames: two seeds of the configuration as it stands, three ablations of our
changes (background removal, per-chirp scaling, data-dependent rescaling),
and the two variants alone and together. All eight completed (about 4 h
each, Slurm arrays 104527 and 104532). Scores at the last step (50 k), on the
validation frames (2,933 objects; the constant mask scores 0.441 mIoU here):

| Run | Change | mIoU | mIoU, 32 chirps | F1 | F1, 32 chirps | mAR | mAP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `sweep-base-s1` | reference, seed 1 | 0.589 | 0.586 | 0.010 | 0.010 | 0.005 | 0.144 |
| `sweep-base-s2` | reference, seed 2 | 0.593 | 0.587 | 0.006 | 0.007 | 0.006 | 0.007 |
| `sweep-no-background` | no background removal | 0.590 | 0.589 | 0.005 | 0.004 | 0.004 | 0.010 |
| `sweep-global-norm` | fixed per-receiver scale | 0.597 | 0.597 | 0.005 | 0.005 | 0.003 | 0.010 |
| `sweep-no-calibration` | no data-dependent rescaling | 0.581 | 0.576 | 0.005 | 0.003 | 0.003 | 0.016 |
| `sweep-beams` | beam front end | 0.632 | 0.625 | 0.022 | 0.021 | 0.012 | 0.133 |
| `sweep-wide-targets` | wide detection targets (±10°) | 0.580 | 0.578 | 0.032 | 0.031 | 0.062 | 0.021 |
| `sweep-beams-wide` | beams + wide targets | 0.625 | 0.616 | 0.084 | 0.079 | 0.075 | 0.094 |

One seed per variant, so read differences against the 0.004 mIoU gap
between the two reference seeds:

* **Our three changes to the paper's method matter little for free space.**
  Without background removal or with a fixed per-receiver scale, mIoU stays
  within about the seed gap of the reference runs; without the data-dependent
  rescaling it is about 0.01 lower. None of them changes detection.
* **The beam front end helps free space:** +0.04 mIoU over the reference
  runs at each validated prefix (32, 64 and 256 chirps; 0.625 at 32), for
  288 more parameters.
* **Wide targets make the detection head fire.** At the lowest score
  threshold `sweep-wide-targets` finds 46 % of the objects, at 2 % precision;
  mIoU drops by about 0.01. With beams as well, F1 reaches 0.084 and mAR
  0.075, an order of magnitude above the reference runs, but nowhere near
  the paper's 0.93 on RADIal.
* **mAP is unreliable at these levels:** with so few confident detections a
  handful of them set it (`sweep-base-s1`: mAP 0.144, mAR 0.005). F1 and mAR
  are the numbers to compare.

None of the sweep runs has been scored on the test split.
