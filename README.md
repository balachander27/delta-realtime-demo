# delta-realtime-demo

Per-frame ("real-time") preprocessing for [DeLTA](https://gitlab.com/delta-microscopy/delta)
3.0.0. It is a standalone prototype of
[delta#125, "Milestone 3: Per-frame real-time preprocessing"](https://gitlab.com/delta-microscopy/delta/-/issues/125).

DeLTA's batch pipeline (`Position.preprocess`) needs the whole movie before it
starts. It computes the rotation angle from the first frame, rotates every frame,
measures drift for the whole stack, crops the ROIs and normalises them. This
package does the same work one frame at a time, as frames come off the
microscope, and its output is **bit-identical** to the batch pipeline's. DeLTA is
used as an unmodified library dependency.

## Usage

```python
from delta.config import Config

from delta_rt.buffers import FrameBuffers
from delta_rt.preprocess import DriftCheck, DriftMatchError, FramePreprocessor

config = Config.default("mothermachine")  # downloads DeLTA's models on first use

# Once, from the first frame: rotation angle, ROI boxes, drift template.
reference = snap_phase_contrast()  # your code: 2D phase-contrast image
pre = FramePreprocessor.from_reference(
    reference, config, n_channels=2, drift_check=DriftCheck(max_step=5)
)
buffers = FrameBuffers.for_preprocessor(pre)  # current + previous frame per ROI

for frame, acquired in acquire():  # your code: (channels, y, x) frames as they arrive
    try:
        result = pre.process(frame, acquired=acquired)  # e.g. {0} without fluorescence
    except DriftMatchError as err:
        print(f"frame {err.frame_index} skipped: {err.reason}")
        continue
    buffers.push(result)
    for roi in buffers:
        image = roi.image()  # normalised phase contrast of the current frame
        # ... segment `image`, then roi.set_segmentation(mask), roi.set_labels(labels)
```

- **Frames** are arrays of shape `(channels, y, x)`. Channel 0 is phase contrast
  and the rest are fluorescence. Values are floats in [0, 1], or uint8/16/32,
  which are rescaled the way DeLTA's reader rescales them.
- **`acquired`** lists the channels present in a frame. Planes of the other
  channels are never read. Channel 0 is required.
- **Each processed frame** is a `ProcessedFrame(index, acquired, drift,
  corrected, rois)`. `corrected` is the whole phase-contrast frame after
  rotation and drift correction, for display. Each ROI is a
  `RoiFrame(image, fluo)`, where `fluo` maps channel index to image and holds
  only the channels acquired in that frame.
- **`DriftMatchError`** has `frame_index`, `reasons` (a tuple, most important
  first, each short enough to display), `reason` (all of them joined, for logs)
  and the rejected `estimate`.
- **ROIs:** without a `rois` model in the config, there is one full-frame ROI,
  as in DeLTA.
- **Speed:** `process()` plus `buffers.push()` takes about 7 ms for a 520×696
  two-channel frame with 18 chambers on an Apple M1 Pro. `from_reference()`
  takes about 0.1 s, plus the ROI U-Net if the config has one.

## How it maps to delta#125

The `process_new_frame`, `_preprocess_new_frame` and `ROIRT` code that #125
refers to is not part of DeLTA 3.0.0 and was not available, so this demo builds
the behaviour the issue describes on top of 3.0.0. The issue's points are
paraphrased in the left column.

| # | #125 asks for | Here |
|---|---|---|
| 1 | Port the behaviour of `process_new_frame` / `_preprocess_new_frame` | `FramePreprocessor.from_reference()` does the one-time setup and `process()` handles each new frame. Rows 2–9 give the details. |
| 2 | Apply rotation and drift correction incrementally | The angle and drift template are computed once from the reference. Each `process()` call rotates the frame and estimates and corrects the drift of that frame alone. |
| 3 | Crop each incoming frame into ROI buffers | `process()` crops every ROI; `FrameBuffers.push()` stores the crops. |
| 4 | Roll current image, segmentation and labels into previous-frame slots before writing new data | `RoiBuffer.push()`. The ring has a fixed size (`depth=2` by default) and is allocated once. Rolling moves an index; no image is copied. |
| 5 | Single-frame normalisation aligned with `ROI.__init__` and `imgops.rescale_image`, with defined behaviour at zero dynamic range | `normalize_frame()` gives the same bits as `ROI.__init__`, and zeros plus a logged warning for a flat image. Integer frames go through `imgops.rescale_image`. |
| 6 | Reuse `imgops.affine_transform` for rotation; wrap `compute_drift` / `correct_drift` for one frame | Rotation and the drift shift both call `imgops.affine_transform`, which is what `correct_drift` applies to each image. `estimate_drift()` is the single-frame `compute_drift`. It also returns the match score and whether the peak is on the edge of the search range. |
| 7 | Use `CroppingBox.crop` consistently, or a NumPy-friendly crop helper | `crop()` is a NumPy version of `CroppingBox.crop` for any `(..., y, x)` array and dtype, with the same zero padding. It is used for every channel and is tested against `CroppingBox.crop`. |
| 8 | Keep the real-time stacks as rolling buffers; keep `ROI` append-only for postprocessing | The rolling stacks are `RoiBuffer`'s image, segmentation and label slots. DeLTA's `ROI` is not touched. |
| 9 | Track missing fluorescence channels so a frame updates only the channels acquired | `process(frame, acquired=...)`, `ProcessedFrame.acquired` and `FramePreprocessor.last_acquired` track them. `RoiBuffer.fluo(channel)` returns the latest image together with the index of the frame it came from. |

## Equivalence with DeLTA's batch pipeline

[`tests/test_equivalence.py`](tests/test_equivalence.py) uses DeLTA's
mother-machine test movie: 2 positions, 10 frames, phase contrast plus
fluorescence, 520×696 pixels. Each position is fed to `FramePreprocessor` one
frame at a time. The test then compares the result with `Position.preprocess`
using `np.array_equal`, with no tolerance. It compares the rotation angle, the
drift values, the ROI boxes, every normalised phase image and every
fluorescence image. It covers:

- **Full-frame ROI** with rotation and drift correction, drift only, and
  rotation only.
- **The chambers DeLTA's ROI model found:** 18 for position 1 and 19 for
  position 2. They are read from DeLTA's expected results and injected into
  both pipelines, so no model runs. The drift template is tried both above the
  chambers and whole-frame.

The results match exactly because the per-frame path uses DeLTA's own
`deskew`, `drift_template` and `affine_transform`. It runs the same template
match on the same uint8 conversion and does the same float32 crop and min-max
arithmetic.

## Drift failures

A frame whose drift cannot be estimated reliably raises `DriftMatchError`. The
error carries `frame_index`, a readable `reason` and the rejected estimate.
The frame still uses up its index, but nothing else changes: the
preprocessor's state and the buffers stay as they were, so the next frame can
be processed. `DriftCheck` sets the rules:

| Rule | Default | Catches |
|---|---|---|
| `min_score` | 0.8 | Blank, noisy or wrong-channel frames. On the test movie, good matches score at least 0.979; a fluorescence frame in the phase channel scores 0.48 and noise about 0. |
| `reject_edge` | on | A peak on the edge of the search range, which means the true drift may be larger. This also rejects drift exactly equal to the margin. |
| `max_step` | off | A jump of more than N px from the last accepted drift (see below). |

DeLTA searches for drift within ±2.5% of the frame, which is 17 px in x and
13 px in y here. Mother-machine chambers repeat about every 38 px. A 25 px
x-drift is therefore matched to the neighbouring chamber as −13 px, with a
score of 0.976 and away from the edge. One frame compared against a fixed
reference cannot reveal this, and DeLTA's batch pipeline applies that wrong
shift silently. A real-time pipeline knows the previous frame's drift, so
`DriftCheck(max_step=...)` can reject the jump. It is off by default so that
`process()` stays independent of earlier frames unless you ask for it.

## Intentional differences from DeLTA's batch behaviour

- **Flat ROI:** a ROI with zero dynamic range becomes zeros plus a warning.
  DeLTA produces NaN from a division by zero.
- **Unreliable drift:** raises `DriftMatchError`. DeLTA applies the best match
  whatever its quality.
- **Missing channels:** a frame may lack fluorescence channels. DeLTA's reader
  requires every channel in every frame.
- **Bad float input:** values outside [0, 1] or non-finite raise `ValueError`.
  DeLTA relies on an `assert` in `to_integer_values`.
- **Bad crop boxes:** `crop()` rejects boxes that have no positive size or lie
  outside the image. `CroppingBox.crop` returns a wrongly shaped array for
  those.

## DeLTA behaviour found while building this

These are notes for #125. All of them are reproduced here, except where listed
above.

- **`drift_template` with chambers near the top:** if the chambers start
  within 2.5% of the top of the frame, the template's bottom coordinate goes
  negative. It is then read as counted from the end, so the template silently
  covers almost the whole frame, chambers included. This demo keeps that
  behaviour, to stay identical to batch.
- **Aliasing:** a periodic chamber array aliases drift larger than the search
  range, as described above.
- **`CroppingBox.crop` outside the image:** returns arrays of the wrong shape.
- **Flat ROIs in `ROI.__init__`:** the per-frame min-max divides by zero.

## Development

Python 3.12 or later, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync                        # project + dev tools from uv.lock
uv sync --extra demo           # also napari + PyQt6 for the live demo
uv run pytest                  # full suite, with coverage via --cov
uv run pytest -m "not movie"   # offline: skip tests that need the test movie
uv run ruff check . && uv run ruff format --check .
uv run mypy                    # --strict
uv run pre-commit install      # run ruff and mypy on every commit
```

`uv sync` makes `.venv` match `uv.lock` exactly, so it uninstalls anything the
lockfile doesn't list, including the `demo` extra if you leave out
`--extra demo`. Add `--inexact` to keep other packages you installed yourself.

**Test data.** The first run of the `movie` tests downloads DeLTA 3.0.0's
sdist from PyPI (76 MB, SHA-256 pinned) and extracts only the test movie and
expected results. The download is cached in the OS cache folder
(`~/.cache/delta-realtime-demo` on Linux, `~/Library/Caches/delta-realtime-demo`
on macOS); set `DELTA_RT_DATA_DIR` to use a different folder. DeLTA and its
test data are MIT-licensed. The data is downloaded at test time, not
redistributed.

**Backend.** DeLTA imports Keras. The `jax-cpu` extra provides the backend, and
the tests set `KERAS_BACKEND=jax`.

**CI.** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs lint, types
and tests as separate jobs. The tests run twice: once with the core
dependencies only, and once with the `demo` extra. The second run matters
because napari's pytest plugin changes how log messages are formatted.
Coverage below 95% fails either run.

## Layout

```text
src/delta_rt/preprocess.py   crop(), normalize_frame(), estimate_drift(), DriftCheck,
                             DriftMatchError, FramePreprocessor, ProcessedFrame, RoiFrame
src/delta_rt/buffers.py      RoiBuffer, FrameBuffers
tests/test_equivalence.py    bit-for-bit comparison with Position.preprocess
tests/test_movie_drift.py    injected drift on real frames, failure cases
tests/test_*.py              unit tests on synthetic data (offline)
tests/conftest.py            test-movie download fixture
```

## License

MIT, the same as DeLTA. See [LICENSE](LICENSE).
