"""
Offline tests of per-frame segmentation, with a fake model.

The real model is only needed to check results against DeLTA's batch
segmentation (see test_segment_equivalence.py). Here a fake model turns inputs
into logits deterministically, and the inputs it receives and the masks made
from its outputs are compared with DeLTA's own `ROI.get_segmentation_inputs`
and `ROI.process_segmentation_outputs`.
"""

import numpy as np
import numpy.typing as npt
import pytest
import xarray as xr
from delta import imgops
from delta.assets import MODEL, PRESETS
from delta.config import Config, ModelConfig
from delta.imgops import CroppingBox, Image
from delta.pipeline import ROI

from delta_rt.buffers import FrameBuffers
from delta_rt.preprocess import ProcessedFrame, RoiFrame
from delta_rt.segment import (
    FrameSegmenter,
    SegmentedFrame,
    mothermachine_config,
    store_segmentation,
)

from ._support import make_config, synthetic_texture

CONFIG = make_config()
SEG = CONFIG.models["seg"]
# Seg target size is (256, 32): the first ROI is resized to it, the other two
# are split into overlapping windows.
SHAPES = [(207, 23), (300, 50), (250, 32)]


class FakeModel:
    """Logits = input - 0.5, so the mask is ``input > 0.5``."""

    def __init__(self) -> None:
        self.calls: list[npt.NDArray[np.float32]] = []

    def predict_on_batch(self, x: npt.NDArray[np.float32], /) -> npt.ArrayLike:
        self.calls.append(x.copy())
        return (x - 0.5).astype(np.float32)


def delta_roi(image: Image) -> ROI:
    stack = xr.DataArray(
        image[np.newaxis, np.newaxis],
        dims=("frame", "channel", "yc", "xc"),
        coords={"frame": [0]},
    )
    box = CroppingBox(xtl=0, ytl=0, xbr=image.shape[1], ybr=image.shape[0])
    return ROI(stack=stack, roi_nb=0, first_frame=0, box=box, config=CONFIG)


def processed(images: list[Image], index: int = 0) -> ProcessedFrame:
    return ProcessedFrame(
        index=index,
        acquired=frozenset({0}),
        drift=None,
        corrected=np.zeros((1, 1), dtype=np.float32),
        rois=tuple(RoiFrame(image=image, fluo={}) for image in images),
    )


@pytest.fixture
def rois() -> list[ROI]:
    return [
        delta_roi(synthetic_texture(shape, seed=i)) for i, shape in enumerate(SHAPES)
    ]


def test_matches_delta_roi_inputs_and_outputs(rois: list[ROI]) -> None:
    model = FakeModel()
    images = [roi.get_img(0) for roi in rois]

    result = FrameSegmenter(model, SEG).segment(processed(images, index=4))

    expected_inputs = []
    for roi in rois:
        x, windows = roi.get_segmentation_inputs(0)
        expected_inputs.append(x)
        roi.process_segmentation_outputs(x - 0.5, frame=0, windows=windows)
    assert len(model.calls) == 1  # one model call for all ROIs
    np.testing.assert_array_equal(model.calls[0], np.concatenate(expected_inputs))
    assert result.index == 4
    assert len(result.rois) == len(rois)
    for seg, roi in zip(result.rois, rois, strict=True):
        assert seg.mask.dtype == np.uint8
        np.testing.assert_array_equal(seg.mask, roi.seg_stack[0])


def test_labels_are_at_roi_resolution(rois: list[ROI]) -> None:
    images = [roi.get_img(0) for roi in rois]

    result = FrameSegmenter(FakeModel(), SEG).segment(processed(images))

    resized, *windowed = result.rois
    assert resized.mask.shape == SEG.target_size
    np.testing.assert_array_equal(
        resized.labels, imgops.resize_labels(imgops.label_seg(resized.mask), SHAPES[0])
    )
    for seg, shape in zip(windowed, SHAPES[1:], strict=True):
        assert seg.mask.shape == shape
        np.testing.assert_array_equal(seg.labels, imgops.label_seg(seg.mask))
    for seg, shape in zip(result.rois, SHAPES, strict=True):
        assert seg.labels.dtype == np.uint16
        assert seg.labels.shape == shape
        n_cells = int(seg.labels.max())
        assert n_cells > 0
        assert set(np.unique(seg.labels)) == set(range(n_cells + 1))


def test_roi_delta_cannot_split_is_rejected_clearly() -> None:
    # Taller than the model input but narrower: DeLTA's ROI raises IndexError.
    image = synthetic_texture((300, 24))
    with pytest.raises(IndexError):
        delta_roi(image).get_segmentation_inputs(0)

    with pytest.raises(ValueError, match=r"cannot split a \(300, 24\) ROI"):
        FrameSegmenter(FakeModel(), SEG).segment(processed([image]))


def test_frame_without_rois_skips_the_model() -> None:
    model = FakeModel()

    result = FrameSegmenter(model, SEG).segment(processed([], index=2))

    assert result == SegmentedFrame(index=2, rois=())
    assert model.calls == []


def test_wrong_model_output_is_rejected() -> None:
    class BadModel:
        @staticmethod
        def predict_on_batch(x: npt.NDArray[np.float32], /) -> npt.ArrayLike:
            return x[:-1]

    image = synthetic_texture(SHAPES[0])
    with pytest.raises(ValueError, match=r"Expected logits of shape \(1, y, x, 1\)"):
        FrameSegmenter(BadModel(), SEG).segment(processed([image]))


def test_from_config_loads_the_seg_model(monkeypatch: pytest.MonkeyPatch) -> None:
    model = FakeModel()
    monkeypatch.setattr(ModelConfig, "model", lambda _self: model)

    segmenter = FrameSegmenter.from_config(CONFIG)
    segmenter.segment(processed([synthetic_texture(SHAPES[0])]))

    assert segmenter.model_config is SEG
    assert len(model.calls) == 1


def test_from_config_needs_a_seg_model() -> None:
    config = Config(models={}, backends={}, correct_rotation=False, correct_drift=False)
    with pytest.raises(KeyError, match="seg"):
        FrameSegmenter.from_config(config)


def test_mothermachine_config_is_delta_default_without_tracking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_download(
        cls: type[ModelConfig], model: MODEL, presets: PRESETS
    ) -> ModelConfig:
        return cls._default_without_model(model, presets)

    monkeypatch.setattr(ModelConfig, "default", classmethod(no_download))

    expected = Config.default("mothermachine")
    del expected.models["track"]
    assert mothermachine_config() == expected
    assert set(mothermachine_config().models) == {"rois", "seg"}


def test_store_segmentation_fills_current_buffer_slots(rois: list[ROI]) -> None:
    images = [roi.get_img(0) for roi in rois]
    boxes = [roi.box for roi in rois]
    buffers = FrameBuffers(boxes)
    frame = processed(images, index=3)
    segmented = FrameSegmenter(FakeModel(), SEG).segment(frame)

    buffers.push(frame)
    store_segmentation(buffers, segmented)

    for buffer, seg in zip(buffers, segmented.rois, strict=True):
        np.testing.assert_array_equal(buffer.labels(), seg.labels)
        np.testing.assert_array_equal(buffer.segmentation(), seg.labels > 0)


def test_store_segmentation_checks_rois_and_frame(rois: list[ROI]) -> None:
    images = [roi.get_img(0) for roi in rois]
    buffers = FrameBuffers([roi.box for roi in rois])
    segmenter = FrameSegmenter(FakeModel(), SEG)
    segmented = segmenter.segment(processed(images, index=1))

    with pytest.raises(ValueError, match="current frame is None"):
        store_segmentation(buffers, segmented)

    buffers.push(processed(images, index=0))
    with pytest.raises(
        ValueError, match="current frame is 0, not the segmented frame 1"
    ):
        store_segmentation(buffers, segmented)
    with pytest.raises(ValueError, match="Expected 3 ROIs, got 1"):
        store_segmentation(buffers, SegmentedFrame(index=0, rois=segmented.rois[:1]))
    assert all(buffer.n_frames == 1 for buffer in buffers)
    with pytest.raises(LookupError):
        buffers[0].labels()  # nothing was stored by the failed calls
