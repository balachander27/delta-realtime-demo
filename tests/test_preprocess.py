import logging

import numpy as np
import pytest
from delta import imgops
from delta.config import Config
from delta.imgops import CroppingBox, Image
from delta.pipeline import Position

from delta_rt.preprocess import (
    DriftCheck,
    DriftMatchError,
    FramePreprocessor,
    crop,
    normalize_frame,
)

from ._support import make_config, shift_image, synthetic_texture

SHAPE = (240, 320)
PHASE = synthetic_texture(SHAPE, seed=10)
FLUO = synthetic_texture(SHAPE, seed=11)
NO_ROTATION = make_config(correct_rotation=False)


def frame_of(dx: int = 0, dy: int = 0) -> Image:
    """Two-channel frame whose content moved by ``(dx, dy)``."""
    return np.stack([shift_image(PHASE, dx, dy), shift_image(FLUO, dx, dy)])


def make(
    config: Config = NO_ROTATION, drift_check: DriftCheck | None = None
) -> FramePreprocessor:
    return FramePreprocessor.from_reference(
        PHASE, config, n_channels=2, drift_check=drift_check
    )


def test_from_reference_without_rois_model_uses_full_frame() -> None:
    pre = make()

    box, template = imgops.drift_template(
        [CroppingBox.full(PHASE)], PHASE, whole_frame=False
    )
    assert pre.roi_boxes == (CroppingBox.full(PHASE),)
    assert pre.angle is None
    assert pre.drift_box == box
    assert pre.template is not None
    np.testing.assert_array_equal(pre.template, template)
    assert not pre.template.flags.writeable
    assert pre.frame_shape == SHAPE
    assert pre.n_channels == 2
    assert pre.drift_check == DriftCheck()


def test_from_reference_computes_rotation_like_delta() -> None:
    pre = make(make_config(correct_rotation=True))

    assert pre.angle == imgops.deskew(PHASE)


def test_rotation_is_applied_to_every_channel() -> None:
    pre = make(make_config(correct_rotation=True, correct_drift=False))
    assert pre.angle is not None

    result = pre.process(frame_of())

    rotated = [
        imgops.affine_transform(p, angle=pre.angle, order=1) for p in (PHASE, FLUO)
    ]
    np.testing.assert_array_equal(result.corrected, rotated[0])
    np.testing.assert_array_equal(result.rois[0].image, normalize_frame(rotated[0]))
    np.testing.assert_array_equal(result.rois[0].fluo[1], rotated[1])


def test_reference_frame_has_zero_drift() -> None:
    result = make().process(frame_of())

    assert result.index == 0
    assert result.acquired == {0, 1}
    assert result.drift is not None
    assert result.drift.shift == (0, 0)
    assert result.drift.score > 0.999
    assert len(result.rois) == 1
    np.testing.assert_array_equal(result.rois[0].image, normalize_frame(PHASE))
    assert list(result.rois[0].fluo) == [1]
    np.testing.assert_array_equal(result.rois[0].fluo[1], FLUO)


@pytest.mark.parametrize("shift", [(1, 0), (0, -1), (3, -4), (-7, 5)])
def test_recovers_synthetic_drift_exactly(shift: tuple[int, int]) -> None:
    pre = make()

    result = pre.process(frame_of(*shift))

    assert result.drift is not None
    assert result.drift.shift == shift
    assert pre.last_drift == shift
    # Away from the replicated borders, the corrected content is the reference.
    m = 10
    np.testing.assert_array_equal(result.rois[0].fluo[1][m:-m, m:-m], FLUO[m:-m, m:-m])
    np.testing.assert_array_equal(result.corrected[m:-m, m:-m], PHASE[m:-m, m:-m])


def test_drift_correction_disabled() -> None:
    pre = make(make_config(correct_rotation=False, correct_drift=False))
    frame = frame_of(3, 2)

    result = pre.process(frame)

    assert pre.drift_box is None
    assert pre.template is None
    assert result.drift is None
    np.testing.assert_array_equal(result.corrected, frame[0])
    np.testing.assert_array_equal(result.rois[0].image, normalize_frame(frame[0]))
    np.testing.assert_array_equal(result.rois[0].fluo[1], frame[1])


def test_corrected_frame_is_not_a_view_of_the_input() -> None:
    pre = make(make_config(correct_rotation=False, correct_drift=False))
    frame = frame_of()

    result = pre.process(frame)
    frame[0] = 0

    np.testing.assert_array_equal(result.corrected, PHASE)


def test_indices_count_processed_frames() -> None:
    pre = make()

    indices = [pre.process(frame_of(i, 0)).index for i in range(3)]

    assert indices == [0, 1, 2]
    assert pre.frames_seen == 3


def test_missing_fluorescence_channel_is_skipped() -> None:
    pre = make()
    frame = frame_of()
    frame[1] = np.nan  # never read when channel 1 is not acquired

    result = pre.process(frame, acquired={0})

    assert result.acquired == {0}
    assert dict(result.rois[0].fluo) == {}
    assert pre.last_acquired == {0: 0}

    pre.process(frame_of())
    assert pre.last_acquired == {0: 1, 1: 1}

    pre.process(frame, acquired=[0])
    assert pre.last_acquired == {0: 2, 1: 1}


def test_channel_0_must_be_acquired() -> None:
    pre = make()

    with pytest.raises(ValueError, match="Channel 0"):
        pre.process(frame_of(), acquired={1})
    assert pre.frames_seen == 0


def test_unknown_channel_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown channel"):
        make().process(frame_of(), acquired={0, 2})


@pytest.mark.parametrize(
    "shape", [(1, *SHAPE), (2, SHAPE[0], SHAPE[1] + 1), SHAPE, (2, 1, *SHAPE)]
)
def test_wrong_shape_is_rejected(shape: tuple[int, ...]) -> None:
    pre = make()

    with pytest.raises(ValueError, match="Expected a frame of shape"):
        pre.process(np.zeros(shape, dtype=np.float32))
    assert pre.frames_seen == 0


@pytest.mark.parametrize("bad_value", [1.5, -0.1, np.nan, np.inf])
def test_float_values_outside_unit_interval_are_rejected(bad_value: float) -> None:
    pre = make()
    frame = frame_of()
    frame[1, 5, 5] = bad_value

    with pytest.raises(ValueError, match=r"within \[0, 1\]"):
        pre.process(frame)
    assert pre.frames_seen == 0


def test_unsupported_dtype_is_rejected() -> None:
    with pytest.raises(TypeError, match="Unsupported dtype"):
        make().process(np.zeros((2, *SHAPE), dtype=np.int16))


def test_integer_frames_are_rescaled_like_delta() -> None:
    frame = imgops.to_integer_values(frame_of(2, -1), np.uint16)

    from_int = make().process(frame)
    from_float = make().process(imgops.rescale_image(frame))

    assert from_int.drift == from_float.drift
    np.testing.assert_array_equal(from_int.rois[0].image, from_float.rois[0].image)
    np.testing.assert_array_equal(from_int.rois[0].fluo[1], from_float.rois[0].fluo[1])


@pytest.mark.parametrize(
    "bad_frame",
    [
        np.full((2, *SHAPE), 0.3, dtype=np.float32),
        np.random.default_rng(0).uniform(0, 1, (2, *SHAPE)).astype(np.float32),
    ],
    ids=["flat", "noise"],
)
def test_drift_failure_raises_and_leaves_state_unchanged(bad_frame: Image) -> None:
    pre = make()
    pre.process(frame_of(1, 1))

    with pytest.raises(DriftMatchError, match="low match score") as excinfo:
        pre.process(bad_frame)

    assert excinfo.value.frame_index == 1
    assert excinfo.value.reasons[0].startswith("low match score")
    assert excinfo.value.reason == "; ".join(excinfo.value.reasons)
    assert pre.frames_seen == 2
    assert pre.last_drift == (1, 1)
    assert pre.last_acquired == {0: 0, 1: 0}
    assert pre.process(frame_of(2, 1)).index == 2


def test_drift_beyond_search_margin_raises() -> None:
    pre = make()
    assert pre.drift_box is not None
    margin_x = pre.drift_box.xtl

    with pytest.raises(DriftMatchError, match="edge of the search range") as excinfo:
        pre.process(frame_of(margin_x + 5, 0))

    assert excinfo.value.estimate.shift == (margin_x, 0)


def test_max_step_rejects_jumps_against_last_accepted_drift() -> None:
    pre = make(drift_check=DriftCheck(max_step=2))
    for dx in range(3):
        pre.process(frame_of(dx, 0))

    with pytest.raises(DriftMatchError, match="jumped from"):
        pre.process(frame_of(6, 0))

    result = pre.process(frame_of(3, 0))
    assert result.drift is not None
    assert result.drift.shift == (3, 0)


def test_flat_roi_gives_zero_image(caplog: pytest.LogCaptureFixture) -> None:
    pre = make(make_config(correct_rotation=False, correct_drift=False))

    with caplog.at_level(logging.WARNING, logger="delta_rt.preprocess"):
        result = pre.process(np.full((2, *SHAPE), 0.3, dtype=np.float32))

    assert np.all(result.rois[0].image == 0)
    assert caplog.messages == [
        "Image has zero dynamic range (all pixels equal 0.3); returning zeros."
    ]


CHAMBERS = [
    CroppingBox(xtl=-5, ytl=60, xbr=40, ybr=200),  # overhangs left
    CroppingBox(xtl=100, ytl=62, xbr=140, ybr=250),  # overhangs bottom
    CroppingBox(xtl=300, ytl=61, xbr=330, ybr=190),  # overhangs right
]


def test_rois_from_model_are_cropped_with_padding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        Position, "find_roi_boxes", staticmethod(lambda _ref, _config: CHAMBERS)
    )
    pre = make(make_config(correct_rotation=False, rois=True))
    frame = frame_of(2, 1)

    result = pre.process(frame)

    assert pre.roi_boxes == tuple(CHAMBERS)
    # Drift template sits above the chambers, as in DeLTA.
    assert pre.drift_box is not None
    assert pre.drift_box.ybr == 62 - pre.drift_box.ytl
    assert result.drift is not None
    assert result.drift.shift == (2, 1)
    corrected = imgops.affine_transform(frame[1], shift=(2, 1), order=1)
    for box, roi in zip(CHAMBERS, result.rois, strict=True):
        assert roi.image.shape == box.shape
        np.testing.assert_array_equal(roi.fluo[1], crop(corrected, box))
    assert np.all(result.rois[0].fluo[1][:, :5] == 0)


def test_no_roi_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        Position, "find_roi_boxes", staticmethod(lambda _ref, _config: [])
    )

    with pytest.raises(ValueError, match="No ROI detected"):
        make(make_config(correct_rotation=False, rois=True))


def test_empty_drift_template(monkeypatch: pytest.MonkeyPatch) -> None:
    # Template rows would be [6, 10 - 6): empty.
    top = [CroppingBox(xtl=10, ytl=10, xbr=50, ybr=200)]
    monkeypatch.setattr(
        Position, "find_roi_boxes", staticmethod(lambda _ref, _config: top)
    )

    with pytest.raises(ValueError, match="drift template"):
        make(make_config(correct_rotation=False, rois=True))


def test_reference_must_be_2d() -> None:
    with pytest.raises(ValueError, match="2D image"):
        FramePreprocessor.from_reference(frame_of(), NO_ROTATION)


VALID = {
    "frame_shape": SHAPE,
    "n_channels": 2,
    "roi_boxes": [CroppingBox.full(PHASE)],
    "angle": None,
    "drift_box": None,
    "template": None,
}


@pytest.mark.parametrize(
    "override, message",
    [
        ({"n_channels": 0}, "at least 1"),
        ({"roi_boxes": []}, "At least one ROI"),
        ({"roi_boxes": [CroppingBox(xtl=5, ytl=5, xbr=5, ybr=9)]}, "positive size"),
        ({"roi_boxes": [CroppingBox(xtl=400, ytl=0, xbr=420, ybr=9)]}, "overlap"),
        ({"drift_box": CroppingBox(xtl=1, ytl=1, xbr=9, ybr=9)}, "both"),
        ({"drift_box": CroppingBox(1, 1, 9, 9), "template": PHASE[0]}, "2D image"),
    ],
)
def test_constructor_validates_arguments(
    override: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        FramePreprocessor(**(VALID | override))  # type: ignore[arg-type]
