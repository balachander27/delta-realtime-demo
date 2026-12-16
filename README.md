# delta-realtime-demo
 
Per-frame ("real-time") preprocessing and segmentation for
[DeLTA](https://gitlab.com/delta-microscopy/delta) 3.0.0: a working prototype of
[delta#125](https://gitlab.com/delta-microscopy/delta/-/issues/125).
 
- **Bit-identical to DeLTA's batch pipeline:** every image and mask matches
  `Position.preprocess` / `Position.segment` exactly on DeLTA's test movie.
- **About 650 ms per frame on a laptop CPU**, under 0.4% of a 3-minute imaging interval.
- **DeLTA is an unmodified dependency.** The code follows DeLTA's ruff rules and
  passes `mypy --strict` with 100% test coverage.
- **Five DeLTA behaviours found along the way** ([below](#delta-behaviour-found)).
 
## Live demo
 
<!-- Paste the uploaded video URL (https://github.com/user-attachments/assets/...)
     on its own line here. -->
 
Raw frame (left), drift-corrected frame with cell labels (right), and the
frame number, drift and latency in the corner. Frame 20 is blanked to show a
skipped frame.
 
```sh
uv sync --extra demo
uv run python scripts/demo.py --blank-frame 20   # DeLTA's demo movie, 1 frame/s
uv run python scripts/benchmark.py               # headless latency per stage
```
 
## DeLTA behaviour found
 
- **Drift aliasing:** the drift search range (±2.5%, 17 px here) is smaller
  than the chamber spacing (about 38 px), so a 25 px drift matches the
  neighbouring chamber as −13 px with a high score. Batch applies it silently.
- **`drift_template`:** chambers near the top give a negative bottom
  coordinate, and the template then covers almost the whole frame.
- **`CroppingBox.crop`:** returns the wrong shape for boxes outside the image.
  <!-- Add the GitLab issue link here once it is filed. -->
- **`ROI.__init__`:** a flat ROI divides by zero and gives NaN.
- **`create_windows`:** a ROI taller but narrower than the model input causes
  an `IndexError` in `ROI.get_segmentation_inputs`.
 
## Latency
 
Apple M1 Pro, JAX CPU backend, no GPU. DeLTA's demo movie: 193 frames,
520×696 px, 18 chambers.
 
| Stage | Mean | p95 |
|---|---|---|
| Preprocessing (rotate, drift, crop, normalise) | 7.0 ms | 7.3 ms |
| Segmentation (U-Net, 18 chambers) | 641.5 ms | 660.1 ms |
 
## How it maps to #125
 
The `process_new_frame` / `ROIRT` code #125 mentions isn't in DeLTA 3.0.0, so
this builds the described behaviour on top of 3.0.0.
 
| #125 asks for | Here |
|---|---|
| Incremental rotation and drift correction | `FramePreprocessor.from_reference()` once, then `process()` per frame |
| Crop frames into rolling ROI buffers | `crop()` (NumPy `CroppingBox.crop`), `RoiBuffer` ring, no copies |
| Single-frame normalisation, defined at zero range | `normalize_frame()`: same bits as `ROI.__init__`, zeros for flat images |
| Reuse `affine_transform`, wrap `compute_drift` | `estimate_drift()`, which also returns match score and edge flag |
| Track missing fluorescence channels | `process(frame, acquired=...)`, `RoiBuffer.fluo(channel)` |
 
It also adds per-frame segmentation (one `predict_on_batch` per frame, 24%
faster than DeLTA's batch size of 1, same masks). Tracking is not done yet.
 
## Usage
 
```python
from delta_rt.buffers import FrameBuffers
from delta_rt.preprocess import DriftCheck, DriftMatchError, FramePreprocessor
from delta_rt.segment import FrameSegmenter, mothermachine_config, store_segmentation
 
config = mothermachine_config()
pre = FramePreprocessor.from_reference(reference, config, n_channels=2,
                                       drift_check=DriftCheck(max_step=5))
segmenter = FrameSegmenter.from_config(config)
buffers = FrameBuffers.for_preprocessor(pre)
 
for frame, acquired in acquire():
    try:
        result = pre.process(frame, acquired=acquired)
    except DriftMatchError as err:
        continue  # frame skipped; err.reasons says why
    buffers.push(result)
    store_segmentation(buffers, segmenter.segment(result))
```
 
**Drift failures:** a blank, noisy or out-of-range frame raises
`DriftMatchError` and is skipped without changing any state. `max_step`
rejects the aliasing jump above. Known limitation: a real step larger than
`max_step` is not recovered from yet.
 
## Development
 
```sh
uv sync                  # Python 3.12+
uv run pytest --cov      # fast suite; downloads DeLTA's test movie (76 MB) once
uv run pytest -m slow    # segmentation equivalence with the real models (~250 MB)
uv run ruff check . && uv run mypy
```
 
MIT, the same as DeLTA.
