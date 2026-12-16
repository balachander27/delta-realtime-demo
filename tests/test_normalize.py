import logging

import numpy as np
import pytest
import xarray as xr
from delta.imgops import CroppingBox, Image
from delta.pipeline import ROI

from delta_rt.preprocess import normalize_frame

from ._support import make_config


def delta_roi_images(frames: Image) -> Image:
    """Normalise a ``(frame, y, x)`` stack the way DeLTA's ROI does."""
    stack = xr.DataArray(frames[:, np.newaxis], dims=("frame", "channel", "yc", "xc"))
    roi = ROI(
        stack=stack,
        roi_nb=0,
        first_frame=0,
        box=CroppingBox.full(frames[0]),
        config=make_config(),
    )
    return roi.img_stack.to_numpy()


def test_matches_delta_roi() -> None:
    rng = np.random.default_rng(0)
    lows = rng.uniform(0, 0.3, (6, 1, 1))
    highs = rng.uniform(0.4, 1.0, (6, 1, 1))
    frames = (lows + (highs - lows) * rng.uniform(0, 1, (6, 40, 24))).astype(np.float32)

    expected = delta_roi_images(frames)

    for frame, frame_expected in zip(frames, expected, strict=True):
        result = normalize_frame(frame)
        assert result.dtype == np.float32
        np.testing.assert_array_equal(result, frame_expected)


def test_output_spans_unit_interval() -> None:
    frame = np.linspace(0.2, 0.7, 50, dtype=np.float32).reshape(5, 10)

    result = normalize_frame(frame)

    assert result.min() == 0
    assert result.max() == 1


def test_flat_frame_gives_zeros_and_warns(caplog: pytest.LogCaptureFixture) -> None:
    frame = np.full((8, 6), 0.25, dtype=np.float32)

    with caplog.at_level(logging.WARNING, logger="delta_rt.preprocess"):
        result = normalize_frame(frame)

    assert result.dtype == np.float32
    assert result.shape == frame.shape
    assert np.all(result == 0)
    assert caplog.messages == [
        "Image has zero dynamic range (all pixels equal 0.25); returning zeros."
    ]
    # Without napari installed the text check passes even for an np.float32
    # argument, so check the type too: napari's LogRecord factory str()s
    # anything that isn't a builtin number, which breaks %g.
    (record,) = caplog.records
    assert isinstance(record.args, tuple)
    assert [type(arg) for arg in record.args] == [float]


def test_delta_gives_nan_on_flat_frame() -> None:
    """Document the DeLTA behaviour that `normalize_frame` replaces."""
    frames = np.full((1, 8, 6), 0.25, dtype=np.float32)

    with np.errstate(invalid="ignore"):
        expected = delta_roi_images(frames)

    assert np.all(np.isnan(expected))
