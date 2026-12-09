# Changelog

All notable changes to this toolkit are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.0.0] - 2026-12-08

This release changes the config format and some defaults, so results are not directly comparable with 1.0.0. See
[Migrating from 1.0.0](#migrating-from-100) below.

### Added

- **Padding-invariant model.** `AcousticCNNClassifier` accepts `masked_batch_norm` and `masked_mean_pooling`. Sequences
  of different lengths are zero-padded within each batch, and before this release that padding entered the batch
  normalization statistics and the temporal average, so the duration of each sample (relative to the rest of its
  batch) could leak into the prediction. With both options enabled, padded frames are ignored. See
  [Padding-invariant model](README.md#padding-invariant-model) in the README.
- **Length-only control** (`length_only` in the feature params): the same sequences with every frame replaced by ones,
  to measure how much the duration alone predicts the class.
- **Enhancement section** (`enhancements` in the config, `src/enhancement/`). Each entry combines a loudness
  normalization (`strict_linear` or `ffmpeg_normalize`) with an optional denoiser (`deepfilternet` or `noisereduce`) and
  builds one subset per base subset in `apply_to`. `noisereduce` can take its noise statistics only from the non-speech
  of each audio (`noise_aligns`).
- Several models per config (`models:` list).
- Regression models: `predict_column` selects the target column, models whose name contains `Regression` are trained
  with MSE and evaluated with R². Segment duration and count targets are computed from the alignment.
- Optional feature standardization with training-split statistics (`normalize` in the model params).
- Extra stratification columns for the splits (`stratify_columns`).
- Non-speech controls in the aligner params: `non_speech_trim` (seconds removed next to speech) and
  `non_speech_min_duration`.
- Clipping options: `type: min`, `keep_from: random` (with `seed`) and `drop_shorter`.
- `audio_name` aligner param, to tell apart alternative audio sources whose folder is always called `audios`.
- `ignore_c0` for MFCC features.
- Notebook helpers `cross_validate` and `bootstrap_metrics` (`notebooks/utils.py`), which reproduce the pipeline splits
  and bootstrapping for sklearn baselines.

### Changed

- **Breaking:** the dataset option `apply_enhance` was replaced by the `enhancements` section. Configs that still use it
  fail with an explicit error.
- **Breaking:** non-speech intervals shorter than 0.5 s are no longer dropped by default
  (`non_speech_min_duration` defaults to 0).
- **Breaking:** clipping keeps samples shorter than the threshold whole instead of dropping them (set
  `drop_shorter: true` for the previous behavior).
- Each fold is trained with a fixed seed (`repetition * 1000 + fold`), so runs are reproducible.
- Early stopping was rewritten: the selected epoch is never earlier than `min_epochs`, and without `patience` training
  stops at the first epoch that does not improve.
- Experiments are stored under a folder named after their splits file, and the splits file name includes the
  stratification columns, so different splits never overwrite each other.
- Resampling writes one lossless `.wav` folder per subset (subsets that share samples used to overwrite each other),
  caches the sample rates it reads, and enhanced subsets are built from the resampled audios.
- MFCC and spectrogram extractors skip segments shorter than one analysis window (`n_fft`).
- A non-default `min_duration` now appears in the feature folder name, so features filtered differently are not mixed
  up in the cache.
- Example configs use the new format, the padding-invariant model, `min_epochs: 5`, and the strictly linear loudness
  normalization with DeepFilterNet, stationary noisereduce, and normalization only.

### Fixed

- Pyannote alignments were relative to the cut segment instead of the whole audio, and overlapping speaker turns were
  counted twice; they are now shifted and merged.
- SpeechBrain ignored the sample rate of its model when it was set.
- `resolve_audio_path` matched partial names (`0_cookie-jar` matched `40_cookie-jar`); it now requires the whole name and
  fails when more than one file matches.
- Non-speech intervals could extend past the end of the audio.
- TorchVAD could produce intervals whose end was before their start.
- Silero used as a post-process no longer fails when it finds no residual speech.
- The pipeline and the VAD review script now pass the same parameters to the manual aligner.
- Clipping failed whenever it was enabled (wrong call when building its folder name).
- `keep_segments_that_contain` failed with a `TypeError` (it searched text inside a path object).
- Duplicate `sample_id`s in the metadata now raise an error instead of silently inflating the dataset.
- `run.sh` failed to find any config, and did not exclude the templates.

### Removed

- `src/dataset_readers/enhancer.py`, replaced by `src/enhancement/`.

### Migrating from 1.0.0

1. Replace `apply_enhance: true` in the `dataset` section with an `enhancements` section. To keep the previous
   enhancement (ffmpeg-normalize + DeepFilterNet, subset `enhanced-original`):

   ```yaml
   enhancements:
     - apply_to: [original]
       normalization: ffmpeg_normalize
       denoiser:
         name: deepfilternet
   ```

2. Rename `model:` to `models:` and turn it into a list (a single `model:` mapping still works).
3. To reproduce the previous non-speech and clipping behavior, add `non_speech_min_duration: 0.5` to the aligner params
   and `drop_shorter: true` to `clip`.
4. Leave `masked_batch_norm` and `masked_mean_pooling` unset to keep the previous (non-masked) model.

Cached results are not reused, because the output folder layout changed.

## [1.0.0] - 2026-03-19

Initial public release: dataset-agnostic pipeline with readers for ADReSSo and SpanishAD, automatic and manual VAD
alignments, MFCC, spectrogram, mel-spectrogram and Wav2Vec 2.0 features, CNN and Wav2Vec classifiers with early
stopping and bootstrapping, speech enhancement with ffmpeg-normalize and DeepFilterNet, and analysis notebooks.
