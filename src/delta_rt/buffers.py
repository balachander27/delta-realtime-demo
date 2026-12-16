"""
Fixed-size rolling buffers of recent frames, one per ROI.

DeLTA's batch ``ROI`` keeps whole stacks (``img_stack``, ``seg_stack``,
``label_stack``) for the movie. In real time only the last few frames are
needed: tracking compares the current frame with the previous one. These
buffers keep exactly that, in memory allocated once.
"""

from collections.abc import Collection, Iterator, Sequence
from typing import Any, Self

import numpy as np
import numpy.typing as npt
from delta.imgops import CroppingBox, Image, Labels, SegmentationMask

from delta_rt.preprocess import FramePreprocessor, ProcessedFrame, RoiFrame


class RoiBuffer:
    """
    Rolling buffer of one ROI's last `depth` frames.

    Each slot holds the normalised phase-contrast image, the segmentation mask
    and the labels of one frame. :py:meth:`push` turns the current frame into
    the previous one (and so on) before writing the new image; the oldest frame
    is dropped. Segmentation and labels of the new frame are empty until set
    with :py:meth:`set_segmentation` and :py:meth:`set_labels`.

    Fluorescence channels are not rolled: the buffer keeps the latest image of
    each channel together with the index of the frame it was acquired in, so a
    frame without a given channel leaves that channel's last image in place.

    Parameters
    ----------
    shape : tuple[int, int]
        Shape ``(y, x)`` of the ROI images.
    depth : int
        Number of frames kept. 2 keeps the current and previous frames.
    fluo_channels : Collection[int]
        Indices of the fluorescence channels to keep.

    Raises
    ------
    ValueError
        If `depth` is less than 1 or `shape` is not positive.

    Notes
    -----
    Rolling only moves an index; no image is copied. Arrays returned by the
    accessors are read-only views into the buffer: copy them if they must
    outlive later pushes.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        *,
        depth: int = 2,
        fluo_channels: Collection[int] = (),
    ) -> None:
        if depth < 1:
            msg = f"`depth` must be at least 1, got {depth}."
            raise ValueError(msg)
        if min(shape) <= 0:
            msg = f"`shape` must be two positive integers, got {shape}."
            raise ValueError(msg)
        self._shape = (int(shape[0]), int(shape[1]))
        self._depth = depth
        self._images = np.zeros((depth, *self._shape), dtype=np.float32)
        self._segmentations = np.zeros((depth, *self._shape), dtype=np.uint8)
        self._labels = np.zeros((depth, *self._shape), dtype=np.uint16)
        self._indices = np.full(depth, -1, dtype=np.int64)
        self._has_segmentation = np.zeros(depth, dtype=bool)
        self._has_labels = np.zeros(depth, dtype=bool)
        self._head = -1
        self._n_pushed = 0
        self._fluo = {
            c: np.zeros(self._shape, dtype=np.float32) for c in sorted(fluo_channels)
        }
        self._fluo_indices: dict[int, int] = {}

    @property
    def shape(self) -> tuple[int, int]:
        """Shape ``(y, x)`` of the ROI images."""
        return self._shape

    @property
    def depth(self) -> int:
        """Number of frames kept."""
        return self._depth

    @property
    def n_frames(self) -> int:
        """Number of frames currently held (at most `depth`)."""
        return min(self._n_pushed, self._depth)

    @property
    def fluo_channels(self) -> tuple[int, ...]:
        """Indices of the fluorescence channels kept."""
        return tuple(self._fluo)

    def push(self, roi: RoiFrame, index: int) -> None:
        """
        Add a new frame, moving the existing ones back by one slot.

        Parameters
        ----------
        roi : RoiFrame
            Preprocessed images of this ROI for the new frame.
        index : int
            Index of the new frame. Must be larger than the previous one.

        Raises
        ------
        ValueError
            If the images have the wrong shape, a fluorescence channel is not
            kept by this buffer, or `index` does not increase.
        """
        if roi.image.shape != self._shape:
            msg = f"Expected an image of shape {self._shape}, got {roi.image.shape}."
            raise ValueError(msg)
        unknown = sorted(set(roi.fluo) - set(self._fluo))
        if unknown:
            msg = f"Fluorescence channel(s) {unknown} are not kept by this buffer."
            raise ValueError(msg)
        for channel, image in roi.fluo.items():
            if image.shape != self._shape:
                msg = (
                    f"Expected channel {channel} of shape {self._shape}, "
                    f"got {image.shape}."
                )
                raise ValueError(msg)
        if self._n_pushed and index <= self._indices[self._head]:
            msg = (
                f"Frame index must increase: got {index} after "
                f"{self._indices[self._head]}."
            )
            raise ValueError(msg)

        # The slot after the current one holds the oldest frame: reuse it.
        self._head = (self._head + 1) % self._depth
        self._images[self._head] = roi.image
        self._indices[self._head] = index
        self._has_segmentation[self._head] = False
        self._has_labels[self._head] = False
        self._n_pushed += 1
        for channel, image in roi.fluo.items():
            self._fluo[channel][...] = image
            self._fluo_indices[channel] = index

    def set_segmentation(self, segmentation: npt.NDArray[Any]) -> None:
        """
        Store the segmentation mask of the current frame.

        Parameters
        ----------
        segmentation : np.ndarray
            Integer or boolean mask of the ROI's shape.

        Raises
        ------
        LookupError
            If no frame has been pushed yet.
        ValueError
            If the mask has the wrong shape.
        """
        self._store(self._segmentations, self._has_segmentation, segmentation)

    def set_labels(self, labels: npt.NDArray[Any]) -> None:
        """
        Store the cell labels of the current frame.

        Parameters
        ----------
        labels : np.ndarray
            Integer labels of the ROI's shape.

        Raises
        ------
        LookupError
            If no frame has been pushed yet.
        ValueError
            If the labels have the wrong shape.
        """
        self._store(self._labels, self._has_labels, labels)

    def image(self, lag: int = 0) -> Image:
        """
        Return a normalised phase-contrast image.

        Parameters
        ----------
        lag : int
            0 for the current frame, 1 for the previous one, and so on.

        Returns
        -------
        Image
            Read-only view of the image.
        """
        return _read_only(self._images[self._slot(lag)])

    def segmentation(self, lag: int = 0) -> SegmentationMask:
        """
        Return a segmentation mask.

        Parameters
        ----------
        lag : int
            0 for the current frame, 1 for the previous one, and so on.

        Returns
        -------
        SegmentationMask
            Read-only view of the mask.

        Raises
        ------
        LookupError
            If the segmentation of that frame has not been set.
        """
        slot = self._slot(lag)
        if not self._has_segmentation[slot]:
            msg = f"No segmentation set for the frame at lag {lag}."
            raise LookupError(msg)
        return _read_only(self._segmentations[slot])

    def labels(self, lag: int = 0) -> Labels:
        """
        Return cell labels.

        Parameters
        ----------
        lag : int
            0 for the current frame, 1 for the previous one, and so on.

        Returns
        -------
        Labels
            Read-only view of the labels.

        Raises
        ------
        LookupError
            If the labels of that frame have not been set.
        """
        slot = self._slot(lag)
        if not self._has_labels[slot]:
            msg = f"No labels set for the frame at lag {lag}."
            raise LookupError(msg)
        return _read_only(self._labels[slot])

    def frame_index(self, lag: int = 0) -> int:
        """
        Return the index of a buffered frame.

        Parameters
        ----------
        lag : int
            0 for the current frame, 1 for the previous one, and so on.

        Returns
        -------
        int
            Frame index given to :py:meth:`push`.
        """
        return int(self._indices[self._slot(lag)])

    def fluo(self, channel: int) -> tuple[Image, int] | None:
        """
        Return the latest image of a fluorescence channel.

        Parameters
        ----------
        channel : int
            Fluorescence channel index.

        Returns
        -------
        tuple[Image, int] | None
            Read-only view of the latest image and the index of the frame it
            was acquired in, or None if the channel has not been acquired yet.

        Raises
        ------
        KeyError
            If the channel is not kept by this buffer.
        """
        if channel not in self._fluo:
            msg = f"Fluorescence channel {channel} is not kept by this buffer."
            raise KeyError(msg)
        if channel not in self._fluo_indices:
            return None
        return _read_only(self._fluo[channel]), self._fluo_indices[channel]

    def _slot(self, lag: int) -> int:
        if not 0 <= lag < self.n_frames:
            msg = f"`lag` must be in [0, {self.n_frames}), got {lag}."
            raise IndexError(msg)
        return (self._head - lag) % self._depth

    def _store(
        self,
        store: npt.NDArray[Any],
        is_set: npt.NDArray[np.bool_],
        array: npt.NDArray[Any],
    ) -> None:
        if not self._n_pushed:
            msg = "No frame has been pushed yet."
            raise LookupError(msg)
        if array.shape != self._shape:
            msg = f"Expected an array of shape {self._shape}, got {array.shape}."
            raise ValueError(msg)
        np.copyto(store[self._head], array, casting="same_kind")
        is_set[self._head] = True


class FrameBuffers:
    """
    One :py:class:`RoiBuffer` per ROI, fed with whole processed frames.

    Parameters
    ----------
    boxes : Sequence[CroppingBox]
        ROI boxes; each buffer has the shape of its box.
    depth : int
        Number of frames kept per ROI.
    fluo_channels : Collection[int]
        Indices of the fluorescence channels to keep.
    """

    def __init__(
        self,
        boxes: Sequence[CroppingBox],
        *,
        depth: int = 2,
        fluo_channels: Collection[int] = (),
    ) -> None:
        self._buffers = tuple(
            RoiBuffer(box.shape, depth=depth, fluo_channels=fluo_channels)
            for box in boxes
        )

    @classmethod
    def for_preprocessor(cls, preprocessor: FramePreprocessor, depth: int = 2) -> Self:
        """
        Create buffers matching a preprocessor's ROIs and channels.

        Parameters
        ----------
        preprocessor : FramePreprocessor
            Preprocessor whose output will be pushed.
        depth : int
            Number of frames kept per ROI.

        Returns
        -------
        FrameBuffers
            Empty buffers.
        """
        return cls(
            preprocessor.roi_boxes,
            depth=depth,
            fluo_channels=range(1, preprocessor.n_channels),
        )

    def push(self, frame: ProcessedFrame) -> None:
        """
        Push every ROI of a processed frame into its buffer.

        Parameters
        ----------
        frame : ProcessedFrame
            Output of :py:meth:`FramePreprocessor.process`.

        Raises
        ------
        ValueError
            If the frame does not have one ROI per buffer.
        """
        if len(frame.rois) != len(self._buffers):
            msg = f"Expected {len(self._buffers)} ROIs, got {len(frame.rois)}."
            raise ValueError(msg)
        for buffer, roi in zip(self._buffers, frame.rois, strict=True):
            buffer.push(roi, frame.index)

    def __len__(self) -> int:
        """
        Return the number of ROIs.

        Returns
        -------
        int
            Number of ROI buffers.
        """
        return len(self._buffers)

    def __getitem__(self, index: int) -> RoiBuffer:
        """
        Return the buffer of one ROI.

        Parameters
        ----------
        index : int
            ROI index.

        Returns
        -------
        RoiBuffer
            Buffer of that ROI.
        """
        return self._buffers[index]

    def __iter__(self) -> Iterator[RoiBuffer]:
        """
        Iterate over the ROI buffers.

        Returns
        -------
        Iterator[RoiBuffer]
            ROI buffers in ROI order.
        """
        return iter(self._buffers)


def _read_only[T: np.generic](array: npt.NDArray[T]) -> npt.NDArray[T]:
    view = array.view()
    view.flags.writeable = False
    return view
