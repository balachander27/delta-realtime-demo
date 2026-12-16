"""
Per-frame segmentation must equal DeLTA's batch segmentation on the test movie.

Uses DeLTA's real mother-machine models: the ROI model finds the chambers in
the first frame, then `Position.segment` (batch, every frame at once) and
`FrameSegmenter.segment` (one frame at a time, one `predict_on_batch` call per
frame) must give the same masks bit for bit.

Marked ``slow``: deselected by default and in CI. Run with ``pytest -m slow``;
the first run downloads the two models (about 250 MB) from Google Drive.
"""

import numpy as np
import pytest
import xarray as xr
from delta.config import Config
from delta.pipeline import Position

from delta_rt.buffers import FrameBuffers
from delta_rt.preprocess import FramePreprocessor
from delta_rt.segment import FrameSegmenter, mothermachine_config, store_segmentation

pytestmark = [pytest.mark.slow, pytest.mark.movie]


@pytest.fixture(scope="module")
def config() -> Config:
    return mothermachine_config()


@pytest.fixture(scope="module")
def segmenter(config: Config) -> FrameSegmenter:
    return FrameSegmenter.from_config(config)


@pytest.mark.parametrize("position", [1, 2])
def test_per_frame_segmentation_matches_batch(
    movies: dict[int, xr.DataArray],
    config: Config,
    segmenter: FrameSegmenter,
    position: int,
) -> None:
    frames = movies[position]
    first = int(frames.frame[0])  # DeLTA selects ROI frames by label, from 1 here
    frame_range = range(first, first + len(frames))
    batch = Position(0, config)
    batch.preprocess(frames, frames=frame_range)
    batch.segment(frame_range)

    stack = frames.to_numpy()
    pre = FramePreprocessor.from_reference(
        stack[0, 0], config, n_channels=stack.shape[1]
    )
    buffers = FrameBuffers.for_preprocessor(pre)

    assert pre.roi_boxes == tuple(roi.box for roi in batch.rois)
    assert len(pre.roi_boxes) >= 18
    n_cells = 0
    for t, frame in enumerate(stack):
        result = pre.process(frame)
        segmented = segmenter.segment(result)
        buffers.push(result)
        store_segmentation(buffers, segmented)
        for roi, seg, buffer in zip(batch.rois, segmented.rois, buffers, strict=True):
            np.testing.assert_array_equal(seg.mask, roi.seg_stack[t])
            np.testing.assert_array_equal(buffer.labels(), seg.labels)
            n_cells += int(seg.labels.max())
    assert n_cells > 10 * len(pre.roi_boxes)  # cells found, not empty masks
