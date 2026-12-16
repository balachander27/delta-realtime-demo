"""
Drift estimation on real mother-machine frames with injected shifts.

Rotation correction is off so that injected integer shifts stay integer. The
search margin is 2.5% of the frame on each side: 17 px along x and 13 px along
y for these 520 x 696 frames. Chambers repeat about every 38 px along x.
"""

import numpy as np
import pytest
import xarray as xr
from delta.imgops import Image

from delta_rt.preprocess import DriftCheck, DriftMatchError, FramePreprocessor

from ._support import make_config, shift_image

pytestmark = pytest.mark.movie

MARGIN_X, MARGIN_Y = 17, 13


@pytest.fixture(scope="module")
def frame(movies: dict[int, xr.DataArray]) -> Image:
    """First frame of position 1, shape ``(2, 520, 696)``."""
    return np.asarray(movies[1].to_numpy()[0], dtype=np.float32)


def shifted(frame: Image, dx: int, dy: int) -> Image:
    return np.stack([shift_image(plane, dx, dy) for plane in frame])


def make(frame: Image, drift_check: DriftCheck | None = None) -> FramePreprocessor:
    pre = FramePreprocessor.from_reference(
        frame[0],
        make_config(correct_rotation=False),
        n_channels=2,
        drift_check=drift_check,
    )
    assert pre.drift_box is not None
    assert (pre.drift_box.xtl, pre.drift_box.ytl) == (MARGIN_X, MARGIN_Y)
    return pre


@pytest.mark.parametrize(
    "shift",
    [
        (0, 0),
        (1, 0),
        (0, 1),
        (3, -8),
        (-9, 4),
        (MARGIN_X - 1, MARGIN_Y - 1),
        (-(MARGIN_X - 1), -(MARGIN_Y - 1)),
    ],
)
def test_recovers_injected_shifts_exactly(frame: Image, shift: tuple[int, int]) -> None:
    result = make(frame).process(shifted(frame, *shift))

    assert result.drift is not None
    assert result.drift.shift == shift
    assert result.drift.score > 0.97


@pytest.mark.parametrize(
    "shift", [(MARGIN_X + 1, 0), (0, MARGIN_Y + 1), (0, -30), (30, 30)]
)
def test_drift_beyond_margin_is_rejected(frame: Image, shift: tuple[int, int]) -> None:
    pre = make(frame)

    with pytest.raises(DriftMatchError, match="edge of the search range") as excinfo:
        pre.process(shifted(frame, *shift))

    assert excinfo.value.estimate.at_edge


def test_aliased_drift_is_missed_by_default_checks(frame: Image) -> None:
    """
    Document the limitation that `DriftCheck.max_step` addresses.

    25 px is beyond the 17 px margin, but the template then matches the
    neighbouring chamber 38 px away, with a high score and away from the edge.
    """
    result = make(frame).process(shifted(frame, 25, 0))

    assert result.drift is not None
    assert result.drift.shift == (25 - 38, 0)
    assert result.drift.score > 0.95
    assert not result.drift.at_edge


def test_max_step_catches_aliased_drift(frame: Image) -> None:
    pre = make(frame, DriftCheck(max_step=5))
    pre.process(frame)

    with pytest.raises(DriftMatchError, match=r"jumped from \(0, 0\) to \(-13, 0\)"):
        pre.process(shifted(frame, 25, 0))


def test_fluorescence_in_phase_channel_is_rejected(frame: Image) -> None:
    pre = make(frame)
    swapped = frame[::-1].copy()

    with pytest.raises(DriftMatchError, match="low match score"):
        pre.process(swapped)


def test_blank_frame_is_rejected(frame: Image) -> None:
    pre = make(frame)
    blank = np.zeros_like(frame)

    with pytest.raises(DriftMatchError, match="low match score"):
        pre.process(blank)
