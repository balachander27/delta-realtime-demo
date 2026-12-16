import math
from collections.abc import Callable

import numpy as np
import pytest
from delta import imgops
from delta.imgops import CroppingBox

from delta_rt.preprocess import (
    DriftCheck,
    DriftEstimate,
    DriftMatchError,
    estimate_drift,
)

from ._support import shift_image, synthetic_texture

TEXTURE = synthetic_texture((400, 600))
BOX, TEMPLATE = imgops.drift_template(
    [CroppingBox.full(TEXTURE)], TEXTURE, whole_frame=True
)
MARGIN_X, MARGIN_Y = BOX.xtl, BOX.ytl  # 15, 10


@pytest.mark.parametrize(
    "shift",
    [
        (0, 0),
        (1, 0),
        (0, -1),
        (5, -3),
        (-7, 9),
        (MARGIN_X - 1, -(MARGIN_Y - 1)),
        (-(MARGIN_X - 1), MARGIN_Y - 1),
    ],
)
def test_recovers_integer_shifts(shift: tuple[int, int]) -> None:
    frame = shift_image(TEXTURE, *shift)

    estimate = estimate_drift(frame, BOX, TEMPLATE)

    assert estimate.shift == shift
    assert not estimate.at_edge
    assert estimate.score > 0.99
    assert [estimate.shift] == imgops.compute_drift(frame[np.newaxis], BOX, TEMPLATE)


@pytest.mark.parametrize("shift", [(MARGIN_X, 0), (0, -MARGIN_Y)])
def test_shift_at_margin_is_on_edge(shift: tuple[int, int]) -> None:
    estimate = estimate_drift(shift_image(TEXTURE, *shift), BOX, TEMPLATE)

    assert estimate.shift == shift
    assert estimate.at_edge


@pytest.mark.parametrize(
    "shift, clamped",
    [((MARGIN_X + 5, 0), (MARGIN_X, 0)), ((0, -(MARGIN_Y + 4)), (0, -MARGIN_Y))],
)
def test_shift_beyond_margin_is_clamped_on_edge(
    shift: tuple[int, int], clamped: tuple[int, int]
) -> None:
    estimate = estimate_drift(shift_image(TEXTURE, *shift), BOX, TEMPLATE)

    assert estimate.shift == clamped
    assert estimate.at_edge


def test_axis_without_search_range_is_not_an_edge() -> None:
    image = synthetic_texture((60, 20), seed=3)
    box = CroppingBox(xtl=0, ytl=4, xbr=20, ybr=56)  # full width: no x search
    template = image[4:56, :]

    estimate = estimate_drift(shift_image(image, 0, 2), box, template)

    assert estimate.shift == (0, 2)
    assert not estimate.at_edge


def test_rejects_non_2d_image() -> None:
    with pytest.raises(ValueError, match="must be 2D"):
        estimate_drift(TEXTURE[np.newaxis], BOX, TEMPLATE)


def test_rejects_template_larger_than_image() -> None:
    with pytest.raises(ValueError, match="larger than the image"):
        estimate_drift(TEMPLATE[:10, :10], BOX, TEMPLATE)


GOOD = DriftEstimate(shift=(2, -3), score=0.98, at_edge=False)


def test_check_accepts_good_estimate() -> None:
    assert DriftCheck().reasons(GOOD) == []


@pytest.mark.parametrize("score", [0.5, -0.2, math.nan])
def test_check_rejects_low_or_invalid_score(score: float) -> None:
    reasons = DriftCheck().reasons(DriftEstimate((2, -3), score, at_edge=False))

    assert len(reasons) == 1
    assert "low match score" in reasons[0]


def test_check_rejects_edge_unless_disabled() -> None:
    estimate = DriftEstimate((15, 0), 0.99, at_edge=True)

    assert len(DriftCheck().reasons(estimate)) == 1
    assert "edge of the search range" in DriftCheck().reasons(estimate)[0]
    assert DriftCheck(reject_edge=False).reasons(estimate) == []


def test_check_reports_every_reason() -> None:
    estimate = DriftEstimate((15, 0), 0.3, at_edge=True)

    assert len(DriftCheck().reasons(estimate)) == 2


def test_max_step_rule() -> None:
    check = DriftCheck(max_step=3)

    assert check.reasons(GOOD) == []  # no previous drift: rule skipped
    assert check.reasons(GOOD, previous=(0, 0)) == []  # step of 3 px
    reasons = check.reasons(GOOD, previous=(-2, -3))  # step of 4 px
    assert len(reasons) == 1
    assert "jumped from (-2, -3) to (2, -3)" in reasons[0]
    assert DriftCheck().reasons(GOOD, previous=(-30, 40)) == []  # rule off


@pytest.mark.parametrize(
    "make_check",
    [
        lambda: DriftCheck(min_score=1.5),
        lambda: DriftCheck(min_score=-2.0),
        lambda: DriftCheck(max_step=-1),
    ],
)
def test_check_rejects_invalid_parameters(make_check: Callable[[], DriftCheck]) -> None:
    with pytest.raises(ValueError, match="must be"):
        make_check()


def test_drift_match_error_carries_details() -> None:
    reasons = ["low match score 0.100 (minimum 0.800)", "drift (5, 0) is at the edge"]
    error = DriftMatchError(7, reasons, GOOD)

    assert error.frame_index == 7
    assert error.reasons == tuple(reasons)
    assert error.reason == (
        "low match score 0.100 (minimum 0.800); drift (5, 0) is at the edge"
    )
    assert error.estimate is GOOD
    assert str(error) == f"Drift match failed on frame 7: {error.reason}"


def test_drift_match_error_needs_a_sequence_of_reasons() -> None:
    with pytest.raises(ValueError, match="At least one reason"):
        DriftMatchError(0, [], GOOD)
    with pytest.raises(TypeError, match="not a single string"):
        DriftMatchError(0, "low match score", GOOD)
