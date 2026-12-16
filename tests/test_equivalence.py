"""
Per-frame output must equal DeLTA's batch output on the same movie.

DeLTA's `Position.preprocess` rotates the whole movie, computes drift with
`imgops.compute_drift`, corrects it with `imgops.correct_drift`, crops every
ROI and normalises the phase-contrast channel in `ROI.__init__`. Here the same
movie is fed to `FramePreprocessor` one frame at a time and every output is
compared bit for bit.
"""

import numpy as np
import pytest
import xarray as xr
from delta.config import Config
from delta.imgops import CroppingBox
from delta.pipeline import Position

from delta_rt.preprocess import (
    FramePreprocessor,
    ProcessedFrame,
    crop,
    normalize_frame,
)

from ._support import make_config

pytestmark = pytest.mark.movie


def batch_preprocess(frames: xr.DataArray, config: Config) -> Position:
    position = Position(0, config)
    position.preprocess(frames, frames=range(len(frames)))
    return position


def realtime_preprocess(
    frames: xr.DataArray, config: Config
) -> tuple[FramePreprocessor, list[ProcessedFrame]]:
    stack = frames.to_numpy()
    pre = FramePreprocessor.from_reference(
        stack[0, 0], config, n_channels=stack.shape[1]
    )
    return pre, [pre.process(frame) for frame in stack]


def assert_equivalent(
    pre: FramePreprocessor, results: list[ProcessedFrame], batch: Position
) -> None:
    assert pre.angle == (batch.rotate if batch.config.correct_rotation else None)
    if batch.config.correct_drift:
        shifts = [r.drift.shift for r in results if r.drift is not None]
        assert shifts == [(int(x), int(y)) for x, y in batch.drift_values]
    else:
        assert all(r.drift is None for r in results)
    assert pre.roi_boxes == tuple(roi.box for roi in batch.rois)
    for iroi, roi in enumerate(batch.rois):
        images = roi.img_stack.to_numpy()
        fluo = roi.fluo_stack.to_numpy()
        for t, result in enumerate(results):
            assert result.rois[iroi].image.dtype == images.dtype
            np.testing.assert_array_equal(
                normalize_frame(crop(result.corrected, roi.box)), images[t]
            )
            np.testing.assert_array_equal(result.rois[iroi].image, images[t])
            np.testing.assert_array_equal(result.rois[iroi].fluo[1], fluo[t, 0])


@pytest.mark.parametrize("position", [1, 2])
@pytest.mark.parametrize(
    "correct_rotation, correct_drift", [(True, True), (False, True), (True, False)]
)
def test_full_frame_roi_matches_batch(
    movies: dict[int, xr.DataArray],
    position: int,
    *,
    correct_rotation: bool,
    correct_drift: bool,
) -> None:
    config = make_config(correct_rotation=correct_rotation, correct_drift=correct_drift)
    frames = movies[position]

    batch = batch_preprocess(frames, config)
    pre, results = realtime_preprocess(frames, config)

    assert_equivalent(pre, results, batch)
    if correct_drift:
        assert max(abs(v) for d in batch.drift_values for v in d) > 0  # real drift


@pytest.mark.parametrize("position", [1, 2])
@pytest.mark.parametrize("whole_frame_drift", [False, True])
def test_chamber_rois_match_batch(
    movies: dict[int, xr.DataArray],
    chamber_boxes: dict[int, list[CroppingBox]],
    monkeypatch: pytest.MonkeyPatch,
    position: int,
    *,
    whole_frame_drift: bool,
) -> None:
    """Use the chambers DeLTA's ROI model found (18 and 19), without the model."""
    boxes = chamber_boxes[position]
    monkeypatch.setattr(
        Position, "find_roi_boxes", staticmethod(lambda _ref, _config: boxes)
    )
    config = make_config(rois=True, whole_frame_drift=whole_frame_drift)
    frames = movies[position]

    batch = batch_preprocess(frames, config)
    pre, results = realtime_preprocess(frames, config)

    assert len(pre.roi_boxes) == {1: 18, 2: 19}[position]
    assert_equivalent(pre, results, batch)
