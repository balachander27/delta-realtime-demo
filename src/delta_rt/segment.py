"""
Per-frame segmentation with DeLTA's mother-machine U-Net.

DeLTA's batch pipeline segments a whole movie at once:
:py:meth:`delta.pipeline.ROI.segment` stacks the inputs of every frame, runs
the model, then post-processes each frame. Here the same input preparation
(:py:meth:`~delta.pipeline.ROI.get_segmentation_inputs`) and post-processing
(:py:meth:`~delta.pipeline.ROI.process_segmentation_outputs`) are applied to
the ROIs of a single frame, with one model call per frame.
"""

from dataclasses import dataclass
from typing import Protocol, Self

import numpy as np
import numpy.typing as npt
from delta import imgops
from delta.config import Config, ModelConfig
from delta.imgops import Image, Labels, SegmentationMask

from delta_rt.buffers import FrameBuffers
from delta_rt.preprocess import ProcessedFrame

type _Windows = tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]


class Predictor(Protocol):
    """Anything with Keras' ``predict_on_batch``, such as a ``keras.Model``."""

    def predict_on_batch(self, x: npt.NDArray[np.float32], /) -> npt.ArrayLike:
        """
        Run the model on one batch.

        Parameters
        ----------
        x : np.ndarray
            Batch of inputs, shape ``(n, y, x, 1)``.

        Returns
        -------
        np.ndarray
            Logits, shape ``(n, y, x, 1)``.
        """


def mothermachine_config() -> Config:
    """
    Return DeLTA's default mother-machine configuration, without tracking.

    Same as ``Config.default("mothermachine")`` but with only the ``rois`` and
    ``seg`` models, so the 124 MB tracking model is not downloaded. DeLTA
    downloads the models from Google Drive with pooch on first use and caches
    them (see :py:mod:`delta.assets`).

    Returns
    -------
    Config
        Configuration with rotation and drift correction enabled.
    """
    models = {m: ModelConfig.default(m, "mothermachine") for m in ("rois", "seg")}
    return Config(models=models, backends={}, correct_rotation=True, correct_drift=True)


@dataclass(frozen=True, slots=True)
class RoiSegmentation:
    """Segmentation of one ROI in one frame."""

    mask: SegmentationMask
    """Binary mask (0 or 1) at the model's resolution, exactly the frame's entry
    in DeLTA's ``ROI.seg_stack``."""
    labels: Labels
    """Cell labels at the ROI's resolution: connected components of `mask`
    numbered 1, 2, ... by their lowest point, then resized to the ROI the way
    DeLTA resizes its labels after tracking."""


@dataclass(frozen=True, slots=True)
class SegmentedFrame:
    """Segmentation of every ROI of one processed frame."""

    index: int
    """Index of the processed frame (`ProcessedFrame.index`)."""
    rois: tuple[RoiSegmentation, ...]
    """One segmentation per ROI, in the order of the frame's ROIs."""


class FrameSegmenter:
    """
    Segment the ROIs of processed frames, one frame at a time.

    Parameters
    ----------
    model : Predictor
        Segmentation model, usually ``config.models["seg"].model()``.
    model_config : ModelConfig
        Its configuration, usually ``config.models["seg"]``: target size,
        resizing tolerance and minimum object area.
    """

    def __init__(self, model: Predictor, model_config: ModelConfig) -> None:
        self._model = model
        self._config = model_config

    @classmethod
    def from_config(cls, config: Config) -> Self:
        """
        Load the segmentation model of a DeLTA configuration.

        Parameters
        ----------
        config : Config
            Configuration with a ``seg`` model, such as
            :py:func:`mothermachine_config`.

        Returns
        -------
        FrameSegmenter
            Segmenter using that model.

        Raises
        ------
        KeyError
            If `config` has no ``seg`` model.
        """
        model_config = config.models["seg"]
        return cls(model_config.model(), model_config)

    @property
    def model_config(self) -> ModelConfig:
        """Configuration of the segmentation model."""
        return self._config

    def segment(self, frame: ProcessedFrame) -> SegmentedFrame:
        """
        Segment every ROI of a processed frame.

        The inputs of all ROIs go through the model in one
        ``predict_on_batch`` call. DeLTA calls ``model.predict`` with a batch
        size of 1 instead; the results are the same (checked bit for bit
        against DeLTA's batch segmentation by the ``slow`` tests).

        Parameters
        ----------
        frame : ProcessedFrame
            Output of :py:meth:`delta_rt.preprocess.FramePreprocessor.process`.

        Returns
        -------
        SegmentedFrame
            Masks and labels of each ROI.

        Raises
        ------
        ValueError
            If the model returns the wrong number of outputs.
        """
        if not frame.rois:
            return SegmentedFrame(index=frame.index, rois=())
        prepared = [self._inputs(roi.image) for roi in frame.rois]
        inputs = np.concatenate([x for x, _ in prepared])
        logits = np.asarray(self._model.predict_on_batch(inputs))
        if logits.ndim != 4 or len(logits) != len(inputs):
            msg = (
                f"Expected logits of shape ({len(inputs)}, y, x, 1) from the "
                f"model, got {logits.shape}."
            )
            raise ValueError(msg)
        splits = np.cumsum([len(x) for x, _ in prepared])[:-1]
        rois = tuple(
            self._outputs(roi_logits, windows, roi.image.shape)
            for roi_logits, (_, windows), roi in zip(
                np.split(logits, splits), prepared, frame.rois, strict=True
            )
        )
        return SegmentedFrame(index=frame.index, rois=rois)

    def _inputs(self, image: Image) -> tuple[Image, _Windows | None]:
        """
        Prepare the model inputs of one ROI, as ``ROI.get_segmentation_inputs``.

        Parameters
        ----------
        image : Image
            Normalised phase-contrast image of the ROI.

        Returns
        -------
        inputs : Image
            Model inputs, shape ``(windows, *target_size, 1)``.
        windows : tuple of 2 arrays, or None
            y and x coordinates of the windows, or None if the image was
            resized instead.

        Raises
        ------
        ValueError
            If DeLTA cannot split the image into windows.
        """
        target_size = self._config.target_size
        if not self._config.resizing_tolerable(image.shape):
            x, windows_y, windows_x = imgops.create_windows(
                image, target_size=target_size
            )
            if x.ndim != 3:  # DeLTA's ROI fails here too, with an IndexError
                msg = (
                    f"DeLTA cannot split a {image.shape} ROI into "
                    f"{target_size} windows: it must not be narrower than the "
                    "model input along one axis and larger along the other."
                )
                raise ValueError(msg)
            return x[:, :, :, np.newaxis], (windows_y, windows_x)
        x = imgops.resize_image(image, target_size)
        return x[np.newaxis, :, :, np.newaxis], None

    def _outputs(
        self,
        logits: npt.NDArray[np.float32],
        windows: _Windows | None,
        shape: tuple[int, int],
    ) -> RoiSegmentation:
        """
        Turn the logits of one ROI into a mask and labels.

        The mask is made as ``ROI.process_segmentation_outputs`` makes it.

        Parameters
        ----------
        logits : np.ndarray
            Model outputs for this ROI, shape ``(windows, *target_size, 1)``.
        windows : tuple of 2 arrays, or None
            Window coordinates returned by `_inputs`.
        shape : tuple[int, int]
            Shape of the ROI image.

        Returns
        -------
        RoiSegmentation
            Mask at the model's resolution and labels at the ROI's.
        """
        if windows is None:
            stitched = logits[0, :, :, 0]
        else:
            stitched = imgops.stitch_pic(logits[..., 0], windows[0], windows[1])
        mask = imgops.binarize_threshold(stitched, threshold=0).astype(np.uint8)
        resized = self._config.resizing_tolerable(shape)
        if not resized:
            mask = mask[: shape[0], : shape[1]]
        mask = imgops.filter_areas(mask, min_area=self._config.min_area)

        labels = imgops.label_seg(mask)
        if resized:
            labels = imgops.resize_labels(labels, shape)
        return RoiSegmentation(mask=mask, labels=labels)


def store_segmentation(buffers: FrameBuffers, segmented: SegmentedFrame) -> None:
    """
    Store a frame's segmentation in the current slots of rolling buffers.

    Call it after pushing the same frame with :py:meth:`FrameBuffers.push`.
    Each buffer gets the ROI-resolution labels and the matching binary mask
    (``labels > 0``).

    Parameters
    ----------
    buffers : FrameBuffers
        Buffers whose current frame is the segmented one.
    segmented : SegmentedFrame
        Output of :py:meth:`FrameSegmenter.segment`.

    Raises
    ------
    ValueError
        If the number of ROIs differs, or the buffers' current frame is not
        the segmented frame.
    """
    if len(segmented.rois) != len(buffers):
        msg = f"Expected {len(buffers)} ROIs, got {len(segmented.rois)}."
        raise ValueError(msg)
    for buffer in buffers:
        current = buffer.frame_index() if buffer.n_frames else None
        if current != segmented.index:
            msg = (
                f"The buffers' current frame is {current}, not the segmented "
                f"frame {segmented.index}; push the frame first."
            )
            raise ValueError(msg)
    for buffer, roi in zip(buffers, segmented.rois, strict=True):
        buffer.set_segmentation(roi.labels > 0)
        buffer.set_labels(roi.labels)
