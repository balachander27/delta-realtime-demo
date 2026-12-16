# delta-realtime-demo

Per-frame ("real-time") preprocessing and segmentation for
[DeLTA](https://gitlab.com/delta-microscopy/delta) 3.0.0. It is a standalone
prototype of
[delta#125, "Milestone 3: Per-frame real-time preprocessing"](https://gitlab.com/delta-microscopy/delta/-/issues/125),
plus per-frame segmentation and a live napari demo. There is no tracking.

DeLTA's batch pipeline needs the whole movie before it starts.
`Position.preprocess` computes the rotation angle from the first frame,
rotates every frame, measures drift for the whole stack, crops the ROIs and
normalises them; `Position.segment` then runs the U-Net on every frame at once.
This package does the same work one frame at a time, as frames come off the
microscope, and its output is **bit-identical** to the batch pipeline's. DeLTA
is used as an unmodified library dependency.

## Live demo

<!-- GIF placeholder: record docs/demo.gif from `uv run python scripts/demo.py
     --blank-frame 20` and replace this block with ![Live demo](docs/demo.gif) -->
> **Demo GIF placeholder** (`docs/demo.gif`, not recorded yet): the napari
> window during a simulated acquisition, with the raw frame on the left, the
> drift-corrected frame with coloured cell labels on the right, and the frame
> number, drift and latency in the corner.

```sh
uv sync --extra demo                                # napari + PyQt6
uv run python scripts/demo.py                       # DeLTA's demo movie, 1 frame/s
uv run python scripts/demo.py --blank-frame 20      # also show a skipped frame
uv run python scripts/demo.py --movie "/data/Pos{p}Chan{c}Frames{t}.png" --position 2 --fps 2
uv run python scripts/benchmark.py                  # headless latency per stage
```

The demo simulates an acquisition. A napari worker thread reads the movie one
frame at a time at `--fps` frames per second, so the viewer stays responsive,
and runs each frame through preprocessing and segmentation. The window shows:

- the **raw frame** as acquired, on the left;
- the **drift-corrected frame** with the **cell labels** on top, on the right;
- a **text overlay** with the frame number, the measured drift (x, y) and the
  per-frame latency (preprocessing + segmentation).

A frame whose drift cannot be measured is skipped, and the overlay shows
`frame N skipped: <reason>`, with the first reason only. The full reason goes
to the log. `--blank-frame N` replaces frame N with a blank frame so you can
see this; the demo movie has no natural failures. Frames are never dropped: if
processing is slower than `--fps`, the next frame starts as soon as the
previous one is done and the overlay says how far behind the acquisition it
is. The latency report is printed when the movie ends or the window closes.

`--movie` takes a file-name pattern with `{p}`, `{c}` and `{t}` for position,
channel and frame numbers, as DeLTA's `XPReader` does. Without it, the demo
uses DeLTA's mother-machine demo movie (3 positions, 193 frames, 2 channels).
On first use DeLTA downloads that movie (549 MB) and the ROI and segmentation
models (124 MB each) and caches them (`~/Library/Caches/delta` on macOS,
`~/.cache/delta` on Linux). The tracking model is not downloaded.

Setup takes about 6 s: loading the models, deskewing, finding the chambers and
cutting the drift template. The viewer may pause for up to half a second while
the model loads and again while it compiles on the first frame. After that,
in a short test run, the GUI thread was never blocked for more than 87 ms.

## Latency against real acquisition intervals

`scripts/benchmark.py` on an Apple M1 Pro laptop (8 CPU cores, Keras on the
JAX CPU backend, no GPU). Input: DeLTA's demo movie, position 1, 193 frames of
520×696 px with 2 channels and 18 chambers, processed one at a time:

| Stage | Mean | p95 |
|---|---|---|
| Preprocessing (rotate, drift, crop, normalise) | 7.0 ms | 7.3 ms |
| Segmentation (U-Net on 18 chambers, masks, labels) | 641.5 ms | 660.1 ms |
| **Per frame** | **about 650 ms** | |

The first frame takes 842 ms to segment, because the model is compiled for the
batch shape.

Mother-machine experiments typically image each position every few minutes.
At a 3-minute interval, about 650 ms per frame is under 0.4% of the time
between two frames of a position, so a laptop CPU is far inside the real-time
budget. Even 100 positions at that interval would take about 65 s of every
180 s. The demo's default of 1 frame/s compresses that time scale more than a
hundredfold so the movie plays in a few minutes; `--fps 2` is faster than the
CPU can segment, so the overlay shows the backlog growing.

In the demo window, preprocessing takes about 10–50 ms because it shares the
CPU and Python's global interpreter lock with napari's rendering. The table comes from
the headless benchmark.

## Usage as a library

```python
from delta_rt.buffers import FrameBuffers
from delta_rt.preprocess import DriftCheck, DriftMatchError, FramePreprocessor
from delta_rt.segment import FrameSegmenter, mothermachine_config, store_segmentation

# DeLTA's ROI and segmentation models, downloaded on first use, then cached.
config = mothermachine_config()

# Once, from the first frame: rotation angle, chamber boxes, drift template.
reference = snap_phase_contrast()  # your code: 2D phase-contrast image
pre = FramePreprocessor.from_reference(
    reference, config, n_channels=2, drift_check=DriftCheck(max_step=5)
)
segmenter = FrameSegmenter.from_config(config)
buffers = FrameBuffers.for_preprocessor(pre)  # current + previous frame per chamber

for frame, acquired in acquire():  # your code: (channels, y, x) frames as they arrive
    try:
        result = pre.process(frame, acquired=acquired)  # e.g. {0} without fluorescence
    except DriftMatchError as err:
        print(f"frame {err.frame_index} skipped: {err.reasons[0]}")  # log err.reason
        continue
    segmented = segmenter.segment(result)  # one model call for all chambers
    buffers.push(result)
    store_segmentation(buffers, segmented)
    for roi in buffers:
        labels = roi.labels()  # this frame's cells; roi.labels(lag=1) for the previous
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
- **Segmentation:** `FrameSegmenter.segment()` returns one
  `RoiSegmentation(mask, labels)` per chamber. `mask` is at the model's
  resolution (256×32 for mother-machine chambers), exactly like DeLTA's
  `ROI.seg_stack`. `labels` are the
  connected components resized to the chamber, the way DeLTA resizes its labels
  after tracking, and numbered 1, 2, … by their lowest point (there is no
  lineage). `store_segmentation()` writes the labels and `labels > 0` into the
  buffers.
- **ROIs:** without a `rois` model in the config, there is one full-frame ROI,
  as in DeLTA. `mothermachine_config()` is `Config.default("mothermachine")`
  without the tracking model.
- **`delta_rt.live`** has the demo's headless building blocks: `LivePipeline`
  (one call per frame, with skip handling and timing), `compose_labels()`,
  `read_frames()` and `paced()`.

## Relation to delta#125

The `process_new_frame`, `_preprocess_new_frame` and `ROIRT` code that #125
refers to is not part of DeLTA 3.0.0 and was not available, so this demo builds
the behaviour the issue describes on top of 3.0.0. The issue's points are
paraphrased in the left column.

| # | #125 asks for | Here |
|---|---|---|
| 1 | Port the behaviour of `process_new_frame` / `_preprocess_new_frame` | `FramePreprocessor.from_reference()` does the one-time setup and `process()` handles each new frame. Rows 2–9 give the details. |
| 2 | Apply rotation and drift correction incrementally | The angle and drift template are computed once from the reference. Each `process()` call rotates the frame and estimates and corrects the drift of that frame alone. |
| 3 | Crop each incoming frame into ROI buffers | `process()` crops every ROI; `FrameBuffers.push()` stores the crops. |
| 4 | Roll current image, segmentation and labels into previous-frame slots before writing new data | `RoiBuffer.push()`. The ring has a fixed size (`depth=2` by default) and is allocated once. Rolling moves an index; no image is copied. `store_segmentation()` fills the segmentation and label slots of the new frame. |
| 5 | Single-frame normalisation aligned with `ROI.__init__` and `imgops.rescale_image`, with defined behaviour at zero dynamic range | `normalize_frame()` gives the same bits as `ROI.__init__`, and zeros plus a logged warning for a flat image. Integer frames go through `imgops.rescale_image`. |
| 6 | Reuse `imgops.affine_transform` for rotation; wrap `compute_drift` / `correct_drift` for one frame | Rotation and the drift shift both call `imgops.affine_transform`, which is what `correct_drift` applies to each image. `estimate_drift()` is the single-frame `compute_drift`. It also returns the match score and whether the peak is on the edge of the search range. |
| 7 | Use `CroppingBox.crop` consistently, or a NumPy-friendly crop helper | `crop()` is a NumPy version of `CroppingBox.crop` for any `(..., y, x)` array and dtype, with the same zero padding. It is used for every channel and is tested against `CroppingBox.crop`. |
| 8 | Keep the real-time stacks as rolling buffers; keep `ROI` append-only for postprocessing | The rolling stacks are `RoiBuffer`'s image, segmentation and label slots. DeLTA's `ROI` is not touched. |
| 9 | Track missing fluorescence channels so a frame updates only the channels acquired | `process(frame, acquired=...)`, `ProcessedFrame.acquired` and `FramePreprocessor.last_acquired` track them. `RoiBuffer.fluo(channel)` returns the latest image together with the index of the frame it came from. |

**Beyond #125.** #125 stops at preprocessing. This repository goes one stage
further and stops before tracking:

- **Per-frame segmentation** (`delta_rt.segment`). Model inputs are prepared as
  `ROI.get_segmentation_inputs` prepares them, and outputs are post-processed as
  `ROI.process_segmentation_outputs` does, for the chambers of one frame. The
  results go into the rolling buffers.
- **A live display** (`scripts/demo.py`) and a latency benchmark
  (`scripts/benchmark.py`).
- **Not done:** tracking and lineage (`ROI.track`, `Lineage`). The buffers
  already keep the previous frame's labels, which a per-frame tracker would
  read.

## Equivalence with DeLTA's batch pipeline

All tests use DeLTA's mother-machine test movie: 2 positions, 10 frames, phase
contrast plus fluorescence, 520×696 pixels. Each position is fed to `delta_rt`
one frame at a time and the result is compared with DeLTA's batch pipeline
using `np.array_equal`, with no tolerance.

**Preprocessing** ([`tests/test_equivalence.py`](tests/test_equivalence.py))
compares the rotation angle, the drift values, the ROI boxes, every normalised
phase image and every fluorescence image with `Position.preprocess`. It covers:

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

**Segmentation**
([`tests/test_segment_equivalence.py`](tests/test_segment_equivalence.py)) runs
the real models. The ROI model finds the chambers, then `Position.segment`
(whole movie) and `FrameSegmenter` (one frame at a time) must give the same
masks for every chamber and frame. DeLTA calls `model.predict` with a batch
size of 1. `FrameSegmenter` sends all chambers of a frame through one
`predict_on_batch` call instead, which was 24% faster in a local probe (640
instead of 839 ms per frame), and this test enforces that the masks still
match bit for bit. These tests are marked `slow`
because they need the two models (about 250 MB from Google Drive on first use).
They are deselected by default and in CI, so an outage at Google Drive cannot
fail CI. Run them locally with:

```sh
uv run pytest -m slow
```

Local result (2026-12-08, Apple M1 Pro, models already cached): **2 passed in
42 s**. Positions 1 and 2 (18 and 19 chambers × 10 frames) gave identical
masks.

## Drift failures

A frame whose drift cannot be estimated reliably raises `DriftMatchError`. The
error carries `frame_index`, the `reasons` (most important first, joined in
`reason`) and the rejected estimate. The frame still uses up its index, but
nothing else changes: the preprocessor's state and the buffers stay as they
were, so the next frame can be processed. The live demo shows the first reason
in the overlay and logs the full `reason`. `DriftCheck` sets the rules:

| Rule | Default | Catches |
|---|---|---|
| `min_score` | 0.8 | Blank, noisy or wrong-channel frames. On the test movie, good matches score at least 0.979; a fluorescence frame in the phase channel scores 0.48 and noise about 0. |
| `reject_edge` | on | A peak on the edge of the search range, which means the true drift may be larger. This also rejects drift exactly equal to the margin. |
| `max_step` | off | A jump of more than N px from the last accepted drift (see below). The demo uses 5 px. |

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
- **Model calls:** one `predict_on_batch` call per frame for all chambers,
  instead of `model.predict(batch_size=1)`. The masks are the same.
- **ROIs DeLTA cannot split into windows** raise a `ValueError` that explains
  why, instead of DeLTA's `IndexError` (see below).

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
- **`create_windows` on tall, narrow ROIs:** a ROI taller than the model input
  but narrower (for example 300×24 for a 256×32 model) makes `create_windows`
  return a 1-D array, and `ROI.get_segmentation_inputs` fails with an
  `IndexError`.

## Development

Python 3.12 or later, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync                        # project + dev tools from uv.lock
uv sync --extra demo           # also napari + PyQt6 for the live demo
uv run pytest                  # suite without the slow tests, with coverage via --cov
uv run pytest -m slow          # only the slow tests: real models, ~250 MB on first use
uv run pytest -m "not movie"   # offline: also skip tests that need the test movie
uv run ruff check . && uv run ruff format --check .
uv run mypy                    # --strict, including scripts/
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
redistributed. The `slow` tests also use DeLTA's models, which DeLTA downloads
and caches itself (`DELTA_ASSETS_CACHE` overrides the folder).

**Backend.** DeLTA imports Keras. The `jax-cpu` extra provides the backend; the
tests and scripts set `KERAS_BACKEND=jax` unless it is already set.

**CI.** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs lint, types
and tests as separate jobs. The tests run twice: once with the core
dependencies only, and once with the `demo` extra. The second run matters
because napari's pytest plugin changes how log messages are formatted. The
`slow` tests are skipped in CI. Coverage below 95% fails either run. mypy
treats napari as untyped, so the types job does not need the `demo` extra.

## Layout

```text
src/delta_rt/preprocess.py         crop(), normalize_frame(), estimate_drift(), DriftCheck,
                                   DriftMatchError, FramePreprocessor, ProcessedFrame, RoiFrame
src/delta_rt/buffers.py            RoiBuffer, FrameBuffers
src/delta_rt/segment.py            FrameSegmenter, RoiSegmentation, SegmentedFrame,
                                   store_segmentation(), mothermachine_config()
src/delta_rt/live.py               LivePipeline, FrameUpdate, compose_labels(), read_frames(),
                                   paced(), LatencyLog: the demo without a GUI
scripts/demo.py                    live napari demo (needs the demo extra)
scripts/benchmark.py               headless per-stage latency
tests/test_equivalence.py          bit-for-bit comparison with Position.preprocess
tests/test_segment_equivalence.py  bit-for-bit comparison with Position.segment (slow)
tests/test_movie_drift.py          injected drift on real frames, failure cases
tests/test_*.py                    unit tests on synthetic data (offline)
tests/conftest.py                  test-movie download fixture
```

## License

MIT, the same as DeLTA. See [LICENSE](LICENSE).
