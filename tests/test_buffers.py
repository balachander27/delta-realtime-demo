from types import MappingProxyType

import numpy as np
import pytest
from delta.imgops import CroppingBox, Image

from delta_rt.buffers import FrameBuffers, RoiBuffer
from delta_rt.preprocess import DriftMatchError, FramePreprocessor, RoiFrame

from ._support import make_config, shift_image, synthetic_texture

SHAPE = (6, 4)


def roi_frame(value: float, fluo: dict[int, float] | None = None) -> RoiFrame:
    """ROI frame whose images are filled with constant values."""
    return RoiFrame(
        image=np.full(SHAPE, value, dtype=np.float32),
        fluo=MappingProxyType(
            {c: np.full(SHAPE, v, dtype=np.float32) for c, v in (fluo or {}).items()}
        ),
    )


def value_of(image: Image) -> float:
    assert np.all(image == image.flat[0])
    return float(image.flat[0])


def test_push_moves_current_frame_to_previous() -> None:
    buffer = RoiBuffer(SHAPE)

    buffer.push(roi_frame(0.1), index=0)
    assert buffer.n_frames == 1
    assert value_of(buffer.image()) == pytest.approx(0.1)
    with pytest.raises(IndexError, match="lag"):
        buffer.image(1)

    buffer.push(roi_frame(0.2), index=1)
    assert buffer.n_frames == 2
    assert value_of(buffer.image(0)) == pytest.approx(0.2)
    assert value_of(buffer.image(1)) == pytest.approx(0.1)

    buffer.push(roi_frame(0.3), index=2)
    assert buffer.n_frames == 2
    assert value_of(buffer.image(0)) == pytest.approx(0.3)
    assert value_of(buffer.image(1)) == pytest.approx(0.2)
    assert [buffer.frame_index(0), buffer.frame_index(1)] == [2, 1]
    with pytest.raises(IndexError, match="lag"):
        buffer.image(2)


@pytest.mark.parametrize("depth", [1, 3, 4])
def test_keeps_last_depth_frames_in_order(depth: int) -> None:
    buffer = RoiBuffer(SHAPE, depth=depth)

    for index in range(7):
        buffer.push(roi_frame(index / 10), index=index)

    assert buffer.depth == depth
    assert buffer.n_frames == depth
    assert [buffer.frame_index(lag) for lag in range(depth)] == list(
        range(6, 6 - depth, -1)
    )
    assert [value_of(buffer.image(lag)) for lag in range(depth)] == pytest.approx(
        [i / 10 for i in range(6, 6 - depth, -1)]
    )


def test_segmentation_and_labels_roll_with_the_image() -> None:
    buffer = RoiBuffer(SHAPE)
    buffer.push(roi_frame(0.1), index=0)
    seg = np.zeros(SHAPE, dtype=np.uint8)
    seg[1:3, 1:3] = 1
    labels = seg.astype(np.uint16) * 7

    buffer.set_segmentation(seg)
    buffer.set_labels(labels)
    buffer.push(roi_frame(0.2), index=1)

    np.testing.assert_array_equal(buffer.segmentation(1), seg)
    np.testing.assert_array_equal(buffer.labels(1), labels)
    with pytest.raises(LookupError, match="No segmentation"):
        buffer.segmentation(0)
    with pytest.raises(LookupError, match="No labels"):
        buffer.labels(0)


def test_overwritten_slot_forgets_old_segmentation() -> None:
    buffer = RoiBuffer(SHAPE, depth=1)
    buffer.push(roi_frame(0.1), index=0)
    buffer.set_segmentation(np.ones(SHAPE, dtype=bool))

    buffer.push(roi_frame(0.2), index=1)

    with pytest.raises(LookupError):
        buffer.segmentation(0)


def test_fluorescence_keeps_last_acquired_image() -> None:
    buffer = RoiBuffer(SHAPE, fluo_channels=[1, 2])
    assert buffer.fluo_channels == (1, 2)

    buffer.push(roi_frame(0.1, {1: 0.5}), index=0)
    buffer.push(roi_frame(0.2), index=1)  # no fluorescence acquired

    latest = buffer.fluo(1)
    assert latest is not None
    assert value_of(latest[0]) == pytest.approx(0.5)
    assert latest[1] == 0
    assert buffer.fluo(2) is None

    buffer.push(roi_frame(0.3, {1: 0.6, 2: 0.7}), index=2)
    latest_1, latest_2 = buffer.fluo(1), buffer.fluo(2)
    assert latest_1 is not None
    assert latest_2 is not None
    assert value_of(latest_1[0]) == pytest.approx(0.6)
    assert value_of(latest_2[0]) == pytest.approx(0.7)
    assert latest_1[1] == latest_2[1] == 2
    with pytest.raises(KeyError, match="not kept"):
        buffer.fluo(3)


def test_returned_arrays_are_read_only_views() -> None:
    buffer = RoiBuffer(SHAPE, fluo_channels=[1])
    buffer.push(roi_frame(0.1, {1: 0.5}), index=0)
    buffer.set_segmentation(np.zeros(SHAPE, dtype=np.uint8))
    buffer.set_labels(np.zeros(SHAPE, dtype=np.uint16))
    latest = buffer.fluo(1)
    assert latest is not None

    for array in (
        buffer.image(),
        buffer.segmentation(),
        buffer.labels(),
        latest[0],
    ):
        assert not array.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            array[0, 0] = 1


def test_push_copies_input() -> None:
    buffer = RoiBuffer(SHAPE)
    frame = roi_frame(0.1)

    buffer.push(frame, index=0)
    frame.image[...] = 0.9

    assert value_of(buffer.image()) == pytest.approx(0.1)


def test_rejects_invalid_pushes() -> None:
    buffer = RoiBuffer(SHAPE, fluo_channels=[1])
    buffer.push(roi_frame(0.1), index=3)

    with pytest.raises(ValueError, match="must increase"):
        buffer.push(roi_frame(0.2), index=3)
    with pytest.raises(ValueError, match="not kept"):
        buffer.push(roi_frame(0.2, {2: 0.5}), index=4)
    with pytest.raises(ValueError, match="Expected an image of shape"):
        buffer.push(RoiFrame(np.zeros((3, 3), np.float32), {}), index=4)
    with pytest.raises(ValueError, match="Expected channel 1"):
        buffer.push(
            RoiFrame(np.zeros(SHAPE, np.float32), {1: np.zeros((3, 3), np.float32)}),
            index=4,
        )
    assert buffer.n_frames == 1


def test_rejects_invalid_segmentation_and_labels() -> None:
    buffer = RoiBuffer(SHAPE)
    with pytest.raises(LookupError, match="No frame"):
        buffer.set_segmentation(np.zeros(SHAPE, dtype=np.uint8))

    buffer.push(roi_frame(0.1), index=0)
    with pytest.raises(ValueError, match="Expected an array of shape"):
        buffer.set_labels(np.zeros((2, 2), dtype=np.uint16))
    with pytest.raises(TypeError):
        buffer.set_segmentation(np.zeros(SHAPE, dtype=np.float32))


@pytest.mark.parametrize(
    "kwargs, message",
    [({"depth": 0}, "depth"), ({"shape": (0, 4)}, "shape")],
)
def test_rejects_invalid_construction(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        RoiBuffer(**({"shape": SHAPE} | kwargs))  # type: ignore[arg-type]


def test_frame_buffers_follow_a_preprocessor() -> None:
    phase = synthetic_texture((240, 320), seed=20)
    fluo = synthetic_texture((240, 320), seed=21)
    boxes = [
        CroppingBox(xtl=10, ytl=40, xbr=50, ybr=200),
        CroppingBox(xtl=200, ytl=40, xbr=240, ybr=230),
    ]
    pre = FramePreprocessor(
        frame_shape=(240, 320),
        n_channels=2,
        roi_boxes=boxes,
        angle=None,
        drift_box=CroppingBox(xtl=8, ytl=6, xbr=312, ybr=234),
        template=phase[6:234, 8:312],
    )
    buffers = FrameBuffers.for_preprocessor(pre)
    assert len(buffers) == 2
    assert [b.shape for b in buffers] == [box.shape for box in boxes]
    assert buffers[0].fluo_channels == (1,)

    def frame(dx: int) -> Image:
        return np.stack([shift_image(phase, dx, 0), shift_image(fluo, dx, 0)])

    accepted = []
    for incoming in (frame(0), np.zeros((2, 240, 320), np.float32), frame(1)):
        try:
            result = pre.process(incoming)
        except DriftMatchError:
            continue  # skipped: the buffers do not move
        buffers.push(result)
        accepted.append(result)

    assert [r.index for r in accepted] == [0, 2]
    for buffer, iroi in zip(buffers, range(2), strict=True):
        assert [buffer.frame_index(0), buffer.frame_index(1)] == [2, 0]
        np.testing.assert_array_equal(buffer.image(0), accepted[1].rois[iroi].image)
        np.testing.assert_array_equal(buffer.image(1), accepted[0].rois[iroi].image)


def test_frame_buffers_reject_wrong_number_of_rois() -> None:
    pre = FramePreprocessor.from_reference(
        synthetic_texture((60, 80)), make_config(correct_rotation=False)
    )
    result = pre.process(synthetic_texture((60, 80))[np.newaxis])
    buffers = FrameBuffers([CroppingBox(0, 0, 4, 4)] * 2)

    with pytest.raises(ValueError, match="Expected 2 ROIs, got 1"):
        buffers.push(result)
