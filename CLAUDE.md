# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Computer vision pipeline for automated cell detection and mitosis classification in *Allium cepa* (onion root tip) microscopy images, developed at UTN/INA.

Two-stage pipeline:
1. **Detection**: YOLO model (Ultralytics) detects individual cells in full-FOV images.
2. **Classification**: EfficientNet/ResNet/VGG backbone (via `timm`) classifies each crop as *mitosis* or *no_mitosis*.

Both stages have post-hoc calibration: vector scaling (classifier) and isotonic regression (detector).

## Setup

```bash
uv sync --all-groups
uv run pre-commit install
```

Weights and datasets are not tracked in git. Place them at:
- Model weights → `src/allium_cepa_classifier/weights/`
- Datasets → `datasets/`

## Commands

### Linting & Formatting

```bash
uv run ruff check --fix .
uv run ruff format .
```

### Tests

```bash
uv run pytest
```

### Data Preparation (run once before training)

The dataset is pinned to a specific HuggingFace commit via `--rev` in the
`download_dataset` stage of `dvc.yaml`. To prepare data on a fresh clone:

```bash
dvc pull                                               # fetch cached outputs by content hash
dvc repro download_dataset coco_to_yolo prepare_crops  # or full dvc repro
```

To bump the pinned dataset version (intentional, rare):

```bash
# Get new SHA:
python -c "from huggingface_hub import repo_info; print(repo_info('GIAR-UTN/allium-cepa-dataset', repo_type='dataset').sha)"
# Edit dvc.yaml: change --rev <old-sha> → --rev <new-sha>
dvc repro download_dataset
git add dvc.yaml dvc.lock
git commit -m "chore: bump HF dataset to <new-sha>"
```

### 256px Cell-Crop Dataset (`datasets/crops/vae_256`)

Rebuilt from the merged COCO annotations (not downloaded) plus the manually tagged legacy crops
in `datasets/crops/vae`. The legacy `vae` dataset and its stage stay until teammates migrate.

```bash
dvc repro prepare_vae_256_dataset                      # or:
uv run python scripts/utils/crop_dataset.py --dry-run  # counts + match report, writes nothing
uv run python scripts/utils/crop_dataset.py --width 256 --height 256 --margin 0.0
```

- **Cropping**: square window centred on the bbox, side `max(w,h)*(1+margin)`, resized to
  `--width x --height`. Aspect is preserved. **No padding/mirroring**: a cell whose square window is
  not fully inside the image (a *border cell*, 3,807 of 45,314 annotations) is dropped (manifest row with
  `dropped="border cell ..."`, no file). (The legacy 200x200 crops were bbox crops *squished* to a
  square; that distortion cannot be undone.)
- **Layout** (mirrors the legacy one): `train/{tagged/<class>,untagged/{mitotic,mixed}}`,
  `val/` the same, `test/<class>` (no untagged). Classes are the 4 phases + `interphase`.
  `manifest.csv` has one row per crop (origin, split, tag, source image, annotation id, bbox,
  stage, legacy flag, match score, notes).
- **Tags**: `mitosis_stage` 1/2/3 = metaphase/anaphase/telophase (forces `division=True`);
  `division=True` with stage 0 -> `untagged/mitotic`; `division=False` -> `interphase`.
  **Stage 0 is not prophase**: prophase cells are mostly annotated `division=False`, so
  `tagged/prophase` comes **only** from the legacy manual crops. Unmatched legacy prophase cells
  therefore also sit among the `interphase` crops (estimated <2% of it).
  `untagged/mixed` holds the rescanned, still unclassified YOLO cells. Mitotic-unknown crops from COCO `test`
  images are not written (test has no untagged).
- **Legacy crops** (phase = their folder) are matched to full-FOV cells by
  `scripts/utils/rescan_legacy.py` (see below), which writes `scripts/utils/legacy_matches.json`.
  A matched legacy crop is **replaced** by a native crop of that annotation (phase from the legacy
  folder, `legacy=0`, `legacy_original` set), or **dropped** if the matched cell is a border cell.
  Unmatched legacy crops are kept (upscaled 200->256, named `{origin}_legacy_{id}_{idx}.png`;
  `roboflow` ids = first 8 hash chars). On a stage/folder disagreement the folder wins.
  `annotation_overrides.yaml` holds the stage map and per-annotation fixes (the raw dataset is
  HF-pinned, so corrections live in the repo).
- **Rescan** (`rescan_legacy.py`, dry run by default, `--apply` writes): for the legacy crops whose
  source image is in the merged set (632 / 1194) it runs YOLO (`object_detection.pt`, conf 0.05)
  and LPIPS-matches (alex, grayscale, candidate = bbox squished at scales 1.0/1.3 + square window
  when inside the image) each legacy crop to annotations + new detections: mutual-best, LPIPS
  <= 0.30, best <= 0.75 x runner-up (ignoring overlapping boxes). New detections are appended to
  `{split}/data/annotations.json` (ids continue per split) and mirrored into
  `full_annotations.json` for the images it holds (1241 images in the splits vs 669 there).
  Matched to a legacy crop -> full attributes (`source="yolo_rescan"`, `phase` = legacy phase,
  `division`/`mitosis_stage`, `yolo_conf`, `yolo_p_hat`, `legacy_match`, `lpips`). Unmatched with
  YOLO conf >= `--review-conf` (0.5), not on the border -> **empty `attributes` (`{}`)**: detected
  only, no `division`/`mitosis_stage`/phase/detection attributes (YOLO does not classify, and any
  value would be a guess). `crop_dataset.py` treats an annotation with **no `division` key** (every
  original annotation has one) as unclassified and writes it to `train|val/untagged/mixed` (test has
  no untagged, so those are not written). To classify one, set `attributes.phase` to
  prophase/metaphase/anaphase/telophase/interphase. Originals are backed up to
  `datasets/allium_cepa_full_images_merged/_backups/<timestamp>/`. Re-running needs `--reset`, which
  discards yolo_rescan annotations and cells still unclassified.
  Caution: `classifier_dataset.py` reads a missing `division` as 0 (no mitosis).
  This edits the HF-pinned dataset in place: a fresh `dvc pull`/download does not contain it.
- **Names**: `{ina|onion|roboflow}_{img}_{annid}.png`; `roboflow` uses a sequential image number
  (see manifest). Origin comes from the source filename: `NNN_NNNNN` = ina, `[A-F]_N` = onion,
  anything else = roboflow. Annotation ids are only unique per COCO split.
- **Splits** follow the COCO image splits, so crops of one image never straddle splits. Legacy crops
  inherit their source image's split; those without a source image are grouped by hash-stripped
  name and assigned whole. The script exits non-zero if a content hash or source image appears in
  two splits, and drops cross-split pixel duplicates (kept in test > val > train).
- **Consumers**: `data.phases` (SD-VAE default `null` = every folder, so interphase trains; the
  legacy 200px VAE trainer defaults to the 4 mitotic phases) and `data.untagged_kinds` select what
  is read. The SD-VAE / adversarial trainers, `lora_dataset.py` and `prepare_mitosis_crops.py` now
  default to `data.vae_crops_dir: datasets/crops/vae_256` and load crops natively (no resize).
  `crop_loading.collect_untagged_paths` only reads loose legacy `untagged/*.png` when
  `include_loose=True` (the not-yet-migrated VAE `latent32` opts in; reworking it for 256 is deferred).
- **Not yet migrated**: `caption_controlnet_metadata.py` (matches crop stems).
  `augment_vae_crops.py` is not run on `vae_256` (online augmentation instead). Diffusion captions
  now come from the VLM tag JSON tree (`datasets/crops/vae_256_vlm-tags`, via
  `scripts/utils/vlm_tags.py`), not from the old filename source cue.

### Training

```bash
# Single experiment (calibration runs automatically after)
uv run python scripts/train_classifier.py --config experiments/binary_classifier/efficientnet_b1/config.yaml

# Flags: --no-calibrate, --dry-run (builds model + prints param count, no training)
uv run python scripts/train_classifier.py --config ... --dry-run

# Sweep all classifier configs
uv run python scripts/sweep.py --configs experiments/binary_classifier/*/config.yaml

# YOLO detector
uv run python scripts/train_detector.py --config experiments/yolo/yolo11n_200e/config.yaml

# VAE (unsupervised, no calibration stage)
uv run python scripts/train_vae.py --config experiments/vae/latent32_beta2/config.yaml
uv run python scripts/train_vae.py --config experiments/vae/latent32_beta2/config.yaml --dry-run

# SD VAE fine-tuning (synthetic data / concept adapters — standalone, NOT part of inference)
uv run python scripts/train_sd_vae.py --config experiments/sd_vae_finetune/vae_256/config.yaml
uv run python scripts/train_sd_vae.py --config experiments/sd_vae_finetune/vae_256/config.yaml --dry-run

# SD-VAE adversarial decoder fine-tuning (synthetic-data generator — standalone, NOT part of inference)
uv run python scripts/train_sd_vae_adversarial.py --config experiments/sd_vae_adversarial/vae_256/config.yaml
uv run python scripts/train_sd_vae_adversarial.py --config experiments/sd_vae_adversarial/vae_256/config.yaml --dry-run

# ControlNet (synthetic data generation — standalone, NOT part of inference)
uv run python scripts/train_controlnet.py --config experiments/controlnet/sd15_baseline/config.yaml
uv run python scripts/train_controlnet.py --config experiments/controlnet/sd15_baseline/config.yaml --dry-run
# Generate samples from a trained ControlNet:
uv run python scripts/generate_controlnet_samples.py --config experiments/controlnet/sd15_baseline/config.yaml

# LoRA fine-tuning (synthetic data / concept adapters — standalone, NOT part of inference)
# One-time setup on fresh clone: git submodule update --init --recursive
# Install lora deps: uv sync --all-groups

# Build named dataset versions (baseline / heavy_aug):
dvc repro prepare_lora_dataset@baseline prepare_lora_dataset@heavy_aug

# Single experiment:
uv run python scripts/train_lora.py --config experiments/lora/sd15_rank16/config.yaml
uv run python scripts/train_lora.py --config experiments/lora/sd15_rank16/config.yaml --dry-run

# Generate 3 samples per cell class (5×3 grid; interphase included):
uv run python scripts/generate_lora_samples.py --config experiments/lora/sd15_rank16/config.yaml

# Evaluate experiment (writes metrics.json):
uv run python scripts/evaluate_lora.py --config experiments/lora/sd15_rank16/config.yaml

# Sweep all experiments (train → generate → evaluate → HParams):
uv run python scripts/sweep_lora.py --configs experiments/lora/*/config.yaml

# Compare experiments in TensorBoard HParams tab:
tensorboard --logdir experiments/lora/_sweeps/<timestamp>
```

ControlNet training wraps a **vendored** diffusers script
(`scripts/vendor/train_controlnet.py`) launched via `accelerate launch`. It logs to
TensorBoard under `experiments/controlnet/<name>/logs/` (watch live with
`tensorboard --logdir experiments/controlnet/<name>/logs`). `--dry-run` validates the config,
the vendored script, and the prepared dataset, prints the assembled command, and exits.

ControlNet config notes:
- Total optimizer steps = `num_train_epochs × ceil(train_images / train_batch_size)` (e.g. 20
  epochs × ⌈4064/16⌉ = 5080). Set `training.max_train_steps: N` to **cap** the run regardless of
  epochs — handy for a smoke test (`max_train_steps: 5`); leave it unset/`null` for a full run.
- During training, samples are generated every `training.validation_steps` from
  `validation.prompt` + `validation.image` and logged to TensorBoard's **IMAGES** tab (not to disk).
- `generate_controlnet_samples.py` writes a control-vs-generated grid to `plots/controlnet_samples.png`
  and defaults to the first few **test**-split conditioning images (override with `--images`/`--prompts`).

### Mitosis-Phase / Cell-Phase Classifier (real vs +synthetic ablation)

A multi-class classifier (default 4 mitotic phases; a 5-class `phase5_*` variant adds
`interphase`) trained on real native-256 crops from `datasets/crops/vae_256`, with an optional
add-on of synthetic images decoded by the adversarial `vae_256`. Standalone (`AlliumCepaModel`
inference is untouched). All images are 256px natively — the trainer applies no resize. The two
training configs differ ONLY in `data.include_synthetic` — validation/test splits are always
real so the comparison is not confounded by synthetic eval data.

```bash
# 1) Generate 4000 balanced synthetic samples (1000/class, 4 mitotic phases) with the
#    vae256_tagcue LoRA, decoded by the ADVERSARIAL vae_256_tagcue. Prompts use observed
#    train VLM tag tuples; --phases stays explicit because the classifier ablation is 4-class.
uv run python scripts/generate_diffuser_latent_dataset.py \
  --config   experiments/lora/vae256_tagcue/config.yaml \
  --vae      experiments/sd_vae_adversarial/vae_256_tagcue/weights \
  --crops-dir datasets/crops/vae_256 --tags-dir datasets/crops/vae_256_vlm-tags \
  --resolution 256 --n-total 4000 --seed 1234 --save-images \
  --phases prophase metaphase anaphase telophase \
  --out      datasets/mitosis_synth/vae256_tagcue_adv

# 2) Assemble ImageFolder layouts (real: train/validation/test per phase; synth: per-phase dir)
uv run python scripts/utils/prepare_mitosis_crops.py \
  --synthetic-images-dir datasets/mitosis_synth/vae256_tagcue_adv/images

# 3) Train each arm (writes weights/, plots/, metrics.json in the config dir;
#    calibration runs afterwards unless --no-calibrate)
uv run python scripts/train_mitosis_classifier.py --config experiments/mitosis_classifier/real_only/config.yaml
uv run python scripts/train_mitosis_classifier.py --config experiments/mitosis_classifier/real_plus_synth/config.yaml

# Or run the whole chain via DVC:
dvc repro generate_mitosis_synthetic prepare_mitosis_crops train_mitosis_classifier calibrate_mitosis_classifier

# Compare: read experiments/mitosis_classifier/{real_only,real_plus_synth}/metrics.json
# (test_acc, test_macro_f1, per_class_f1, confusion_matrix.png) and HParams in
# experiments/mitosis_classifier/*/tensorboard.
```

**5-class variant (`phase5_*`)** — adds `interphase` to the vocabulary. The trainer is
class-count-agnostic; only the data plumbing differs. The ~26k interphase train crops are
capped to 500 (seeded) on train/validation; the test split keeps every crop, so macro-F1
stays the headline metric. Own layouts (`datasets/crops/mitosis_phase5{,_synth}`) and configs
(`experiments/mitosis_classifier/phase5_{real_only,real_plus_synth}`); the 4-class runs are
untouched and comparable.

```bash
# Real-only arm can train immediately (no synthetics needed):
uv run python scripts/utils/prepare_mitosis_crops.py \
  --classes prophase metaphase anaphase telophase interphase --out datasets/crops/mitosis_phase5
uv run python scripts/train_mitosis_classifier.py --config experiments/mitosis_classifier/phase5_real_only/config.yaml

# +synthetic arm: 5000 balanced synthetic samples (1000/class, all 5 phases = --phases default)
uv run python scripts/generate_diffuser_latent_dataset.py \
  --config experiments/lora/vae256_tagcue/config.yaml \
  --vae experiments/sd_vae_adversarial/vae_256_tagcue/weights \
  --crops-dir datasets/crops/vae_256 --tags-dir datasets/crops/vae_256_vlm-tags \
  --resolution 256 --n-total 5000 --seed 1234 --save-images \
  --out datasets/mitosis_synth/vae256_tagcue_adv5
uv run python scripts/utils/prepare_mitosis_crops.py \
  --classes prophase metaphase anaphase telophase interphase --out datasets/crops/mitosis_phase5 \
  --synthetic-images-dir datasets/mitosis_synth/vae256_tagcue_adv5/images \
  --synthetic-out datasets/crops/mitosis_phase5_tagcue_synth
uv run python scripts/train_mitosis_classifier.py --config experiments/mitosis_classifier/phase5_tagcue_plus_synth/config.yaml

# Or via DVC:
dvc repro generate_mitosis5_synthetic prepare_mitosis5_crops train_mitosis_classifier
```

**tagcue generator result (train-only, same 1722-real-crop budget):** judge acceptance
(pooled over synth) rose from 0.710 (old source-cue pool) to 0.846; prophase 0.516 → 0.923.
The 5-class test macro-F1 was 0.529 real-only, 0.600 with the old source-cue synth, and 0.662
with the tagcue synth (`phase5_tagcue_real_only` / `phase5_typecue_plus_synth_samebudget` /
`phase5_tagcue_plus_synth`). Anaphase acceptance remains the weak point (~0.59).

The trainer (`training/mitosis_phase_trainer.py`) is a separate, general-N-class path; the
binary `training/trainer.py` is unchanged. Config model: `config/mitosis_phase_config.py`
(`MitosisPhaseConfig`). Class weights default to sklearn "balanced" over the merged
real+synthetic training set; synthetic count is capped by `--n-total` (the generator enforces
`--n-total` divisible by the number of selected `--phases`). Set
`data.save_misclassifications: true` to copy each misclassified test crop to
`<run_dir>/misclassifications/<true_class>/<predicted_class>/` (off by default; the folder is
recreated on each run when enabled).

### Classifier Data-Budget Grid (I x R x S x G)

One script, one base config, one study root: `scripts/sweep_mitosis_data_budget.py`. Four axes
(validation/test always complete; only the train mix changes):
**I** = real interphase train/val cap (`--grid-i`; `full` = whole ~26k pool), **R** = uniform real
crops/class cap (`--grid-r`), **S** = synthetic images/class (`--grid-s`; 0 = real-only),
**G** = generator pool (`--synth-dirs name=path`). Every cell is repeated per seed and stored under
`<out>/seed{N}/i{I}_r{R}_s{S}_g{G}/`.

Dataset per I value: `datasets/crops/mitosis_phase5` for 500 (the standard DVC output) and
`datasets/crops/mitosis_phase5_ic{I}` otherwise; `--prepare` builds missing ones with
`prepare_mitosis_crops.py` (hardlinks).

```bash
# Presets: 1 = R x S at I=500; 2 = G axis; 3 = I axis at R=full; all = I x R x S cross
uv run python scripts/sweep_mitosis_data_budget.py --stage 3 --prepare --seeds 42 43 44 --dry-run
uv run python scripts/sweep_mitosis_data_budget.py --stage 1 --seeds 42 43 44
uv run python scripts/sweep_mitosis_data_budget.py --grid-i 500 1000 2000 4000 8000 16000 full \
  --grid-r full --grid-s 0 250 --seeds 42 43 44 --prepare
uv run python scripts/sweep_mitosis_data_budget.py --cells i500_rfull_s250_gfull --force
uv run python scripts/sweep_mitosis_data_budget.py --aggregate-only   # results + plots only
# Optional: also fit vector scaling per cell (off by default; aggregation never reads it):
uv run python scripts/sweep_mitosis_data_budget.py --stage 1 --calibrate
# Once a better generator exists, point the G axis at it (no code change):
uv run python scripts/sweep_mitosis_data_budget.py --stage 1 \
  --synth-dirs full=datasets/crops/mitosis_phase5_synth improved=datasets/mitosis_synth/<new>
```

Outputs in `experiments/mitosis_classifier/sweep/`: one `seed{N}/i{I}_r{R}_s{S}_g{G}/` dir per run
(used_config.yaml, train.log, metrics.json, predictions.npz, weights/, plots/; `--force` reruns;
`--calibrate` adds weights/classifier_calibrated.pt + calibration_metrics.json) plus
`results.csv`/`results.json` (one row per run, with the I axis), `results_seedstats.csv` (per
(I,R,S,G) mean/sd across seeds + the **paired** delta vs S=0 at the same seed), and
`plots/{macro_f1,balanced_acc,mit_only_f1,bin_f1,test_acc}_vs_real_budget.png` (facets I x G, x=R,
line per S), `plots/..._vs_interphase_budget.png` (x=I, line per S; R=full cells), and
`plots/per_class_f1_heatmap.png` (I=500, smallest R).

`--seeds` sets `data.seed` and, via `--vary`, `data.budget_seed`. Without `--seeds` a single run uses
the base config's seeds (seed 42, budget_seed 1234), so `--aggregate-only` is always reproducible
from the cell artifacts.

**Metric policy.** The test split is 90.5% interphase and prophase has a known labeling issue, so
`--aggregate-only` derives a battery from each cell's `predictions.npz`: `test_mit_only_f1` (4-class
macro-F1 on true-mitotic test cells only — phase discrimination, the primary readout),
`test_bin_f1` + `test_interphase_fpr` (mitosis-vs-interphase boundary), `test_no_pro_f1`
(metaphase/anaphase/telophase, prophase as error), `test_balanced_acc`. CIs are stratified paired
bootstraps over test samples (500, seed 1234) — test-set sampling only, not training-seed variance.
5-class `test_macro_f1` stays the system metric.

**Results (4 seeds at R in {25,250,full}, S=250 vs S=0, I=500; 3 seeds at I=4000).**
- No reliable 5-class macro-F1 synth gain at any R: +0.012 ± 0.057 (R=25), -0.002 ± 0.054
  (R=250), +0.035 ± 0.074 (R=full). The earlier single-seed "+0.14 at R=full" does not replicate
  (seed 42's baseline was 0.529 vs 0.596-0.655 for seeds 43-45). Single-seed cells have ±0.05-0.07
  macro-F1 noise — treat any single-cell delta below ~0.1 as unresolved.
- At R=25 synth trades the boundary for phase discrimination: `mit_only_f1` +0.104 ± 0.082 with 4/4
  seeds positive (not significant) while `bin_f1` is -0.031 ± 0.027 (3/4 negative). Net macro-F1 is
  a wash. At R>=250 synth is flat on every metric.
- Real interphase is the lever: real-only macro-F1 0.604 ± 0.067 (I=500) -> 0.663 ± 0.017 (1000) ->
  0.692 ± 0.009 (2000) -> 0.728 ± 0.020 (4000) -> 0.719 ± 0.052 (8000) -> 0.773 ± 0.031 (16000,
  2 seeds) -> 0.742 (full, 1 seed). Balanced-acc and mit-only F1 are flat at every I: the gain is
  precision at the interphase/mitotic boundary, not phase discrimination. Test accuracy rises
  0.90 -> 0.98 mostly because interphase is 90.5% of the test set.
- On top of I=4000, synth adds +0.006 ± 0.012 macro-F1 and -0.016 balanced acc / mit-only (3 seeds):
  nothing.
- Prophase stays broken (~0.1-0.2) in every cell; synth does not rescue it.

**Bottom line: do not adopt synthetic data for this classifier.** Across all tests the best synth
effect is a wash. The real win is more real interphase data, which is already on disk: raise
`prepare_mitosis_crops.py --interphase-cap` from 500 to ~2000-4000 and stop there. See
`untracked/generator_improve_proposal.md` for the generator-side follow-up (the current pool has
~33% label noise from `source ina` prompts producing blank fields).

### Experiment Logging

All three training paths write TensorBoard event files under `<run_dir>/tensorboard/<timestamp>/` or `<run_dir>/logs/<timestamp>/` with automatic timestamped run names. YOLO writes under `<run_dir>/yolo/` via the Ultralytics built-in integration. View a single run or all runs at once:

```bash
tensorboard --logdir experiments/binary_classifier/efficientnet_b1/tensorboard
tensorboard --logdir experiments/
```

Logging is controlled by `training.tensorboard: bool` (default `true`) in each config. Set to `false` to skip.

### Standalone Calibration

```bash
uv run python scripts/calibrate_classifier.py --experiment experiments/binary_classifier/efficientnet_b1/20260503-161453
uv run python scripts/calibrate_detector.py --experiment experiments/yolo/yolo11n_200e/20260503-211520
uv run python scripts/calibrate_mitosis_classifier.py --experiment experiments/mitosis_classifier/phase5_real_only
```

**Mitosis / cell-phase classifier** (`training/mitosis_calibrator.py`): same vector scaling as the
binary classifier but N-class (one temperature per phase), fitted on the `validation` split of
`data.crops_dir`. Writes `weights/classifier_calibrated.pt` (base weights under a `base_model.`
prefix + `temperature`), `plots/reliability_diagram.png` (one panel per class) and
`calibration_metrics.json` (`ece_before/after`, `nll_before/after`, `temperature_by_class`).
Argmax — and therefore every accuracy/F1 number — is unchanged; NLL is the objective, so 10-bin
ECE can move slightly up. Runs automatically at the end of `train_mitosis_classifier.py` unless
`--no-calibrate`; `dvc.yaml` mirrors the binary layout (`train_mitosis_classifier --no-calibrate`
then the `calibrate_mitosis_classifier` foreach stage). Not used by `AlliumCepaModel` inference.

## Architecture

### Experiment System

Each experiment has a canonical config at `experiments/<type>/<name>/config.yaml`. Classifier training runs create a timestamped subdirectory; VAE runs write directly into the config dir:

```
experiments/binary_classifier/efficientnet_b1/
├── config.yaml
└── 20260503-161453/
    ├── used_config.yaml         ← exact config snapshot
    ├── metrics.json             ← acc + ECE before/after calibration
    ├── weights/
    │   ├── classifier.pt
    │   └── classifier_calibrated.pt
    └── plots/

experiments/vae/latent32_beta2/
├── config.yaml
├── metrics.json
├── weights/
│   └── vae.pt                  ← encoder + decoder state dicts in one file
└── plots/
    ├── training_curves.png
    ├── reconstructions.png
    ├── random_samples.png
    ├── tsne_test_latents.png
    └── latent_walk.png

experiments/sd_vae_finetune/vae_256/
├── config.yaml
├── metrics.json
├── weights/                    ← diffusers format (AutoencoderKL)
│   ├── config.json
│   └── diffusion_pytorch_model.safetensors
└── plots/
    ├── training_curves.png
    ├── reconstructions.png
    ├── random_samples.png
    ├── tsne_test_latents.png
    └── latent_walk.png

experiments/controlnet/sd15_baseline/   ← runs write directly into the config dir
├── config.yaml
├── train.log                   ← captured stdout/stderr of the run
├── weights/                    ← diffusers format (DVC-tracked out)
│   ├── config.json
│   └── diffusion_pytorch_model.safetensors
├── logs/                       ← TensorBoard event files (kept out of weights/)
└── plots/
    └── controlnet_samples.png  ← from generate_controlnet_samples.py

experiments/mitosis_classifier/<name>/  ← name ∈ {real_only, real_plus_synth, phase5_real_only, phase5_real_plus_synth, phase5_tagcue_real_only, phase5_tagcue_plus_synth}; same layout as binary_classifier
├── config.yaml
├── train.log
├── metrics.json                ← test_acc, test_macro_f1, per_class_f1, include_synthetic
├── calibration_metrics.json    ← from calibrate_mitosis_classifier (ece/nll before-after)
├── weights/classifier.pt       ← uncalibrated (used by the adversarial decoder as D init)
├── weights/classifier_calibrated.pt   ← base weights under base_model.* + temperature vector
├── tensorboard/<timestamp>/    ← scalars + hparams (include_synthetic is a logged hparam)
└── plots/                      ← training_curves.png, confusion_matrix.png,
                                   classification_report.txt, reliability_diagram.png
```

### Config System

All configs are Pydantic v2 models extending `BaseConfig` (`src/allium_cepa_classifier/config/base_config.py`). `BaseConfig.from_yaml(path)` loads YAML into the model. `find_project_root()` walks up from `__file__` to `pyproject.toml` and is used to resolve absolute paths at import time.

| Config class | Purpose |
|---|---|
| `AlliumCepaConfig` | Inference: weights paths, image_size, batch_size |
| `ExperimentConfig` | Classifier training: model arch, hyperparams, data paths |
| `DetectorConfig` | YOLO training: weights, data.yaml, epochs, device |
| `TrainingConfig` | Dataset preparation: raw/processed paths |
| `VAEExperimentConfig` | VAE training: latent_dim, beta, KL annealing, data sources |
| `SDVAEExperimentConfig` | SD VAE fine-tuning: diffusers AutoencoderKL, resolution, decoder-only, LPIPS weights |
| `ControlNetExperimentConfig` | ControlNet training: SD model id, resolution, hyperparams, data paths |
| `MitosisPhaseConfig` | 4-class mitosis-phase classifier: classes, crops_dir, include_synthetic, synthetic_dir |
| `SDVAEAdversarialExperimentConfig` | SD-VAE adversarial fine-tuning (extends `SDVAEExperimentConfig`): discriminator init, recon/adv weights, `adversarial.latent_dataset` (256px latents) |

### Model Architecture (`training/model_builder.py`)

`build_model(cfg)` produces a `BackboneWithHead`:
- **Backbone**: timm model with `num_classes=0` (feature extractor). Supported: `efficientnet_b1`, `efficientnet_b2`, `resnet50`, `vgg19`.
- **Head**: MLP `[in_features → 512 → 256 → 128 → 2]` with LeakyReLU(0.2) + Dropout. **No softmax** — outputs raw logits.
- **Stage freezing**: `freeze_model_stages(model, arch, n)` keeps only the last `n` backbone stages trainable. Architecture-specific stage groupings are hardcoded.

### VAE Architecture (`training/vae_model.py`, `vae_trainer.py`, `vae_evaluator.py`)

`VAE` combines `Encoder` + `Decoder` with an optionally learnable prior:
- **Encoder**: 4× Conv2d(stride=2) blocks reduce 200→13 spatial, then FC bottleneck → parallel `z_mean` and `z_log_var` heads (both shape `(N, latent_dim)`).
- **Decoder**: FC projection → reshape to (N, 256, 13, 13) → 4× ConvTranspose2d(stride=2) blocks → crop 208→200 → Sigmoid output.
- **Learnable prior**: `prior_mean`, `prior_log_var` are `nn.Parameter` when `learnable_prior=True`; KL is computed against this prior instead of N(0,I).
- **`KLAnnealer`**: linearly ramps beta from 0 → `cfg.training.beta` over `duration_steps` gradient steps when `kl_annealing.enabled=True`.
- **`run_training()`** calls `run_evaluation()` at the end, which writes 5 PNGs: training curves, reconstructions, random samples, t-SNE, latent walk.
- **Checkpoint format** (`vae.pt`): encoder + decoder state dicts + prior tensors + metadata in one file.
- VAE weights are **not** used during inference (`AlliumCepaModel` only uses YOLO + classifier).
- VAE data: `datasets/crops/vae/train/tagged/{phase}/` (ImageFolder) + `datasets/crops/vae/train/untagged/` (flat dir) → combined with `ConcatDataset`.

### SD VAE Fine-tuning (`training/sd_vae_trainer.py`, `sd_vae_evaluator.py`)

`AutoencoderKL` from diffusers (Stable Diffusion VAE) fine-tuned on microscopy crops for use in downstream SD pipelines (LoRA, ControlNet).

- **Model**: `CompVis/stable-diffusion-v1-4` VAE, decoder-only fine-tuning by default (encoder frozen).
- **Data**: Native 256px RGB crops from `datasets/crops/vae_256` (`data.vae_crops_dir`; no resize is applied), normalized to [-1, 1]. `data.phases: null` (default) trains on all folders incl. `interphase`; `untagged_kinds` selects `untagged/<kind>`.
- **Loss**: `weight_l2 * MSE + weight_kl * KL + weight_lpips * LPIPS`. KL computed against standard normal prior. LPIPS uses `net="alex"`.
- **Training**: Adam, ReduceLROnPlateau, early stopping, mixed precision optional.
- **Checkpoint**: Saved in diffusers format via `model.save_pretrained(weights_dir)` for easy loading into SD pipelines.
- **Evaluator**: Training curves, reconstructions, random samples, t-SNE, latent walk.
- SD VAE weights are **standalone synthetic-data generators**, not loaded by `AlliumCepaModel` at inference.

### SD-VAE Adversarial Fine-tuning (`training/sd_vae_adversarial_trainer.py`)

Second-stage decoder fine-tuning: a patch-generator GAN on top of the SD-VAE decoder
(`scripts/train_sd_vae_adversarial.py --config experiments/sd_vae_adversarial/vae_256_tagcue/config.yaml`).

- **Real branch**: official `train` native 256px crops from `datasets/crops/vae_256` via the shared SD-VAE loaders (balanced sampling + RGB online augmentation); official `val` is monitoring only, `test` is never read. No 200px resize/degradation paths remain — real and fake inputs enter the discriminator with identical preprocessing (resize only to the discriminator checkpoint's own `image_size`).
- **Fake branch**: 256px latents (`(4,32,32)`) from `adversarial.latent_dataset`, produced by `scripts/generate_diffuser_latent_dataset.py` from the `vae256_tagcue` LoRA over **all 5 classes** (default `--phases`), so the decoder learns to sharpen interphase cells too, not just mitotic ones.
- **Discriminator**: the 5-class phase-classifier backbone (`experiments/mitosis_classifier/phase5_real_only/weights/classifier.pt`) with a rebuilt 1-logit head, so interphase has a meaningful representation; norm stats pinned; optional D warmup + λ ramp.
- Standalone generator pipeline; untouched by `AlliumCepaModel` inference. Its weights decode the synthetic images used by the `mitosis_classifier` ablation.

### ControlNet (synthetic data generation)

A ControlNet fine-tuned on SD1.5 that turns blurred conditioning micrographs into sharp ones — a **standalone synthetic-data generator**, **not** loaded by `AlliumCepaModel` at inference.

- **Vendored trainer**: `scripts/vendor/train_controlnet.py` is a near-verbatim copy of
  `Nictauro98/diffusers@c696ea5` (`examples/controlnet/train_controlnet.py`). The only diffs vs
  stock diffusers: `import os` + `from PIL import Image`, `check_min_version("0.35.1")`, and loading
  conditioning images from disk by relative path in `preprocess_train`. It is **excluded from ruff**
  (`pyproject.toml` `extend-exclude` + `force-exclude`). Re-sync instructions: `scripts/vendor/README.md`.
- **Wrapper** (`scripts/train_controlnet.py`): translates `ControlNetExperimentConfig` YAML into an
  `accelerate launch <vendored> <args>` subprocess, streaming output live to console + `train.log`.
  Drops wandb/`--push_to_hub`; uses `--report_to tensorboard`. `output_dir` → `weights/`, logs → `logs/`.
- **Generation** (`scripts/generate_controlnet_samples.py`): loads the trained `ControlNetModel` + an
  SD1.5 `StableDiffusionControlNetPipeline` + `UniPCMultistepScheduler`, runs over a few test-split
  (conditioning image, prompt) pairs, and writes a control-vs-generated grid to `plots/`.
- **Dataset loading**: the vendored script reads `datasets/crops/controlnet/train/` as an HF
  `imagefolder` — `metadata.jsonl`'s `file_name` becomes the decoded `image` (target) column, while
  `conditioning_image` stays a relative path loaded from disk, and `text` is the (empty) caption.

### LoRA Fine-Tuning (kohya_ss)

LoRA adapters fine-tuned on mitotic-cell crops — a **standalone synthetic-data generator**, **not** loaded by `AlliumCepaModel` at inference.

- **Submodule**: `scripts/vendor/sd-scripts/` pinned to a commit on the **`sd3` branch** of `kohya-ss/sd-scripts`. The `sd3` branch is a superset: it carries `train_network.py` (SD1.x/2.x), `sdxl_train_network.py`, and `sd3_train_network.py`. **Excluded from ruff** via the existing `scripts/vendor` glob. Re-sync: `scripts/vendor/README.md`.
- **Wrapper** (`scripts/train_lora.py`): translates `LoRAExperimentConfig` YAML into an `accelerate launch scripts/vendor/sd-scripts/<entrypoint> <args>` subprocess. Selects entrypoint by `model.model_family`. Sets `PYTHONPATH=scripts/vendor/sd-scripts` in the subprocess env so kohya's `library/` package is importable without a separate install. When `sampling.enabled` (default `true`), passes kohya `--sample_*` flags and calls `lora_tb_bridge.py` post-training to surface sample PNGs in TensorBoard IMAGES. Logs to `train.log`.
- **Generation** (`scripts/generate_lora_samples.py`): loads the trained LoRA via `pipe.load_lora_weights()` into the appropriate diffusers pipeline, generates 3 images per cell class (prophase/metaphase/anaphase/telophase/interphase), and writes a 5×3 grid to `plots/lora_samples.png`.
- **Division sequences** (`scripts/generate_division_sequence.py`): no-training same-cell sequence generation from the tagcue LoRA. Accepts `--tag-tuples-json` with ordered states (interphase, prophase, metaphase, anaphase, telophase), validates them with `vlm_tags.prompt_for`, and supports `--mode seed|anchor|chain`. `anchor` keeps cell identity by running every phase as an img2img edit of one anchor; `chain` edits each state from the previous one. Smooth animation uses VAE latent interpolation (`--interpolation latent`, default) or crossfade. Writes keyframes, frames, `animation.gif`, a grid, and `metadata.json`.
- **Dataset** (`scripts/utils/lora_dataset.py`): collects original (non-aug) tagged crops from the official `train` split of `datasets/crops/vae_256` across all 5 classes (4 mitotic phases + interphase; untagged is not collected), converts to RGB, generates one `_aug` copy per image with mild transforms, and writes to `datasets/crops/lora/<version>/img/10_allium mitosis/` with per-image `.txt` captions. Validation/test crops are never read. Interphase (~26k train crops) is capped to `--interphase-cap` (default 1000, seeded) so the concept folder stays balanced against the ~300/phase mitotic counts. Captions combine the folder phase with the selected VLM appearance tags from `scripts/utils/vlm_tags.py`; `detailed_mitotic_stage` is ignored. Pass `--version <name>` to build a named version (default `tagcue`); DVC stage is a foreach over `[no_aug, baseline, aug2x, heavy_aug, tagcue]`.
- **Manual tag combinations**: `vlm_tags.prompt_for(phase, tags)` is strict and fails loudly on unknown fields, values outside the fixed 7-field dictionary, and phase-specific fields used with the wrong phase. The training/synthetic-pool path uses the permissive `caption_for()`, which still omits rare unsupported VLM values. `generate_lora_samples.py` and `generate_diffuser_latent_dataset.py` accept `--tag-tuples-json` (list of `{phase, tags, repeat?}`) to generate exact non-observed but dictionary-valid combinations; without it they sample observed train tuples.
- **Evaluator** (`scripts/evaluate_lora.py`): reads loss scalars from the kohya TensorBoard event files in `<run_dir>/logs/` and writes `metrics.json` (`final_loss`, `min_loss`, `avg_loss`). Uses a pluggable registry — additional metrics (FID, CLIP, classifier-judge) can be added without touching the sweep driver.
- **TensorBoard bridge** (`scripts/utils/lora_tb_bridge.py`): parses the kohya `weights/sample/*.png` filenames (which encode step/epoch + prompt index), and writes them into the experiment TensorBoard logdir as IMAGES. Called automatically by `train_lora.py` after a successful run.
- **Sweep** (`scripts/sweep_lora.py`): runs train → generate → evaluate for each config, then logs one HParams row per experiment to `experiments/lora/_sweeps/<timestamp>/`. Prints a final summary ranked by `final_loss`. View with `tensorboard --logdir experiments/lora/_sweeps/<timestamp>`.
- **Dataset versioning**: `data.dataset_version` (default `baseline`) is the named subfolder under `data.dataset_dir`. The resolved train path is `dataset_dir / dataset_version / train_data_dir`.
- **SD3 caveat**: SD3 training requires `data.dataset_config` (a TOML file path) instead of `train_data_dir`, and `model.model_family: sd3` selects `sd3_train_network.py`. Optional `clip_l`/`clip_g`/`t5xxl` paths are auto-detected when using a unified `.safetensors`.
- **`max_train_epochs` vs `max_train_steps`**: never set both at the same time. kohya unconditionally overwrites `max_train_steps` with `max_train_epochs × steps_per_epoch` whenever `max_train_epochs` is present in the command — the step cap is silently ignored. Use `max_train_steps` alone for time-bounded sweeps; use `max_train_epochs` alone (leave `max_train_steps` unset) for full epoch-based runs.

### Classifier Training Flow (`training/trainer.py`)

1. `ImageFolder` datasets from `datasets/crops/binary_classifier/{train,validation,test}/`
2. Class weights via sklearn `compute_class_weight("balanced")` with per-class multipliers from config (default: mitosis×2.0)
3. Adam + `ReduceLROnPlateau`, `CrossEntropyLoss` with class weights, early stopping on val loss
4. Saves `classifier.pt` with state dict + metadata (arch, image_size, class_to_idx, normalization)

### Calibration

**Classifier** (`training/calibrator.py`): Optimizes a per-class temperature vector (shape `[2]`) via L-BFGS-B on val set logits. `CalibratedClassifier` divides logits by the temperature vector before softmax. Bounds: `[0.01, 10.0]` per class.

**Detector** (`training/detector_calibrator.py`): Runs YOLO on val images at conf=0.01, matches predictions to ground truth via greedy IoU≥0.5, then fits `IsotonicRegression` (confidence → TP/FP). Saved as pickle.

### Inference (`data_models/allium_cepa_model.py`)

```python
from allium_cepa_classifier import AlliumCepaModel, AlliumCepaConfig

model = AlliumCepaModel(AlliumCepaConfig())
result = model.predict("path/to/image.png")   # or a directory
result.get_counts()         # {"total_cells": N, "mitotic_cells": M, "mitotic_index": float}
result.get_counts_with_ci() # includes mi, ci_lower, ci_upper, sigma_mi (+ all get_counts keys)
result.show_annotated()     # PIL image with bounding boxes
result.save_csv("out.csv")
```

Per-image: YOLO → isotonic calibration → crop cells → batch through classifier → temperature scaling → softmax → `AlliumCepaResult`.

The detector's isotonic calibrator (`yolo_isotonic_calibrator.pkl`) must sit beside `object_detection.pt` in `src/allium_cepa_classifier/weights/` for `get_counts_with_ci()` to produce calibrated CIs. If the pickle is absent, a warning is issued and raw YOLO confidence is used as `p_hat`.

### Dataset Conventions

- Raw: COCO-format at `datasets/allium_cepa_full_images_merged_v3/{split}/data/annotations.json`. `attributes.division == 1` → mitosis.
- Classifier crops: `datasets/crops/binary_classifier/{split}/{mitosis,no_mitosis}/`
- YOLO: `datasets/yolo_dataset/{split}/{images,labels}/` + `data.yaml`
- VAE crops (legacy, 200x200): `datasets/crops/vae/train/tagged/{phase}/`, `datasets/crops/vae/train/untagged/`, `datasets/crops/vae/test/{phase}/`
- Cell crops (256x256, current): `datasets/crops/vae_256/{train,val}/{tagged/<class>,untagged/{mitotic,mixed}}`, `datasets/crops/vae_256/test/<class>`, `manifest.csv`; classes = 4 phases + `interphase`. See "256px Cell-Crop Dataset".
- ControlNet: `datasets/crops/controlnet/{train,test}/{blurred_upscaled,sharp_upscaled}/*.png` + `metadata.jsonl` (HF `imagefolder` with `file_name`/`conditioning_image`/`text` columns). Prepared by the `prepare_controlnet_dataset` DVC stage from `cropped/controlnet_dataset`.
- LoRA: `datasets/crops/lora/<version>/img/10_allium mitosis/*.{png,txt}` — kohya DreamBooth layout. Prepared by `prepare_lora_dataset` DVC foreach stage (versions: `baseline`, `heavy_aug`, …, `tagcue`) from the official `train` split of `datasets/crops/vae_256`. All 5 cell classes (4 mitotic phases + capped interphase) in one concept folder; class encoded by the folder phase and appearance by the selected VLM tags from `datasets/crops/vae_256_vlm-tags` (`scripts/utils/vlm_tags.py`). `data.dataset_version` in each config selects which version is used.
- Mitosis phase (4-class): `datasets/crops/mitosis_phase/{train,validation,test}/{phase}/` (real, hardlinked from `datasets/crops/vae_256`, native 256px) + `datasets/crops/mitosis_phase_synth/{phase}/` (synthetic, regrouped from `generate_diffuser_latent_dataset.py` output by parsing the phase token in the filename). Prepared by the `prepare_mitosis_crops` DVC stage.
- Cell phase (5-class): `datasets/crops/mitosis_phase5/{train,validation,test}/{class}/` + `datasets/crops/mitosis_phase5_synth/{class}/` — same builder with `--classes … interphase`; interphase capped at 500/split on train/validation (test complete). Prepared by `prepare_mitosis5_crops`.
- HuggingFace: `GIAR-UTN/allium-cepa-dataset` (parquet shards)

## Key Design Decisions

- **No softmax in model output**: `build_model()` returns raw logits; softmax is applied only at inference time. This lets calibration operate directly on logits.
- **Vector scaling over scalar temperature**: Per-class temperature `[2]` allows asymmetric calibration of the two classes.
- **Isotonic regression for detector**: Makes no assumptions about calibration function shape; handles non-monotonic confidence distributions.
- **Experiment isolation**: `used_config.yaml` is snapshot at run start so exact config is always co-located with artifacts.
- **Delta Method for MI confidence intervals**: `compute_mi_with_ci()` (`statistics/error_propagation.py`) propagates per-detection Bernoulli uncertainty through both detector and classifier via the Delta Method, giving a closed-form 95.45% CI (MI ± 2σ) without bootstrap. The covariance term `cov(N_mit, N_cel) = var_mit` follows from the same detections contributing to both sums under the independence assumption.

## Tech Stack

- Python 3.12 (strict), `uv` + `hatchling`, CUDA cu123
- PyTorch ≥ 2.3, `timm` ≥ 1.0, Ultralytics ≥ 8.3
- Ruff (lint + format), line length 100, rules: E, W, F, I, B, C4, UP
