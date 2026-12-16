"""
Per-frame preprocessing of time-lapse microscopy frames for DeLTA.

DeLTA's batch pipeline (:py:meth:`delta.pipeline.Position.preprocess`)
needs the whole movie up front. This module does the same work on one frame
at a time, as frames arrive from the microscope.
"""

import logging
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Self

import cv2
import numpy as np
import numpy.typing as npt
from delta import imgops
from delta.config import Config
from delta.imgops import CroppingBox, Image, to_integer_values
from delta.pipeline import Position

LOGGER = logging.getLogger(__name__)


def crop[T: np.generic](image: npt.NDArray[T], box: CroppingBox) -> npt.NDArray[T]:
    """
    Crop the last two axes of an array to a box, zero-padding outside.

    NumPy equivalent of :py:meth:`delta.imgops.CroppingBox.crop`, which only
    accepts xarray objects. Parts of the box that fall outside the image are
    filled with zeros, as in DeLTA.

    Parameters
    ----------
    image : np.ndarray
        Array of shape ``(..., y, x)``. Leading axes (for example channels)
        are kept.
    box : CroppingBox
        Box to cut out. It must have a positive size and overlap the image.

    Returns
    -------
    np.ndarray
        New array of shape ``(..., box.ybr - box.ytl, box.xbr - box.xtl)``
        with the same dtype as `image`.

    Raises
    ------
    ValueError
        If `image` has fewer than two dimensions, if `box` has a non-positive
        size, or if `box` does not overlap the image.

    Notes
    -----
    DeLTA also accepts negative bottom-right coordinates, counted from the end
    of the axis like Python slices (see :py:func:`delta.imgops.drift_template`).
    Those boxes do not have a well-defined size, so they are rejected here.
    """
    if image.ndim < 2:
        msg = f"`image` must have at least 2 dimensions, got shape {image.shape}."
        raise ValueError(msg)
    height, width = image.shape[-2:]
    box_height, box_width = box.shape
    if box_height <= 0 or box_width <= 0:
        msg = f"{box} must have a positive size."
        raise ValueError(msg)
    if box.ytl >= height or box.ybr <= 0 or box.xtl >= width or box.xbr <= 0:
        msg = f"{box} does not overlap the image of shape {(height, width)}."
        raise ValueError(msg)

    src_y = slice(max(box.ytl, 0), min(box.ybr, height))
    src_x = slice(max(box.xtl, 0), min(box.xbr, width))
    dst_y = slice(src_y.start - box.ytl, src_y.stop - box.ytl)
    dst_x = slice(src_x.start - box.xtl, src_x.stop - box.xtl)

    out = np.zeros((*image.shape[:-2], box_height, box_width), dtype=image.dtype)
    out[..., dst_y, dst_x] = image[..., src_y, src_x]
    return out


def normalize_frame(image: Image) -> Image:
    """
    Rescale an image to [0, 1] with min-max normalisation.

    Same arithmetic as :py:class:`delta.pipeline.ROI` applies to each frame of
    the phase-contrast stack, so results are bit-identical. Unlike DeLTA, an
    image with zero dynamic range (all pixels equal) gives zeros instead of a
    division by zero.

    Parameters
    ----------
    image : Image
        Finite float32 image of any shape.

    Returns
    -------
    Image
        Normalised float32 image of the same shape, or zeros if `image` has
        zero dynamic range.
    """
    low = image.min()
    high = image.max()
    if high == low:
        LOGGER.warning(
            "Image has zero dynamic range (all pixels equal %g); returning zeros.",
            # A plain float, not np.float32: some LogRecord factories (napari's
            # pytest plugin, for one) str() any other type, which breaks %g.
            float(low),
        )
        return np.zeros(image.shape, dtype=np.float32)
    normalized: npt.NDArray[Any] = (image - low) / (high - low)
    return normalized.astype(np.float32, copy=False)


@dataclass(frozen=True, slots=True)
class DriftEstimate:
    """Drift of one frame relative to the reference."""

    shift: tuple[int, int]
    """Drift ``(x, y)`` in pixels, with DeLTA's sign convention: how far the
    image content moved since the reference frame."""
    score: float
    """Peak normalised cross-correlation (``cv2.TM_CCOEFF_NORMED``), in
    [-1, 1]. Close to 1 for a good match."""
    at_edge: bool
    """Whether the peak lies on the border of the correlation map, in which case
    the true drift may extend beyond the search range."""


def estimate_drift(image: Image, box: CroppingBox, template: Image) -> DriftEstimate:
    """
    Estimate the drift of a single frame against the drift template.

    Single-frame version of :py:func:`delta.imgops.compute_drift`, which
    requires a stack. It finds the same shift, and also reports the match
    score and whether the peak is on the edge of the search range, so that
    failures can be detected.

    Parameters
    ----------
    image : Image
        2D image with values in [0, 1], already rotation-corrected.
    box : CroppingBox
        Box where `template` was cut from the reference frame, as returned by
        :py:func:`delta.imgops.drift_template`.
    template : Image
        Drift template with values in [0, 1].

    Returns
    -------
    DriftEstimate
        Estimated drift, match score and edge flag.

    Raises
    ------
    ValueError
        If `image` or `template` is not 2D, or `template` is larger than
        `image`.
    """
    if image.ndim != 2 or template.ndim != 2:
        msg = (
            "`image` and `template` must be 2D, got shapes "
            f"{image.shape} and {template.shape}."
        )
        raise ValueError(msg)
    if template.shape[0] > image.shape[0] or template.shape[1] > image.shape[1]:
        msg = f"Template {template.shape} is larger than the image {image.shape}."
        raise ValueError(msg)

    scores = cv2.matchTemplate(
        to_integer_values(image, np.uint8),
        to_integer_values(template, np.uint8),
        cv2.TM_CCOEFF_NORMED,
    )
    _, max_score, _, (x, y) = cv2.minMaxLoc(scores)
    rows, cols = scores.shape
    # An axis without any search range (size 1) cannot have an edge hit.
    at_edge = (cols > 1 and x in {0, cols - 1}) or (rows > 1 and y in {0, rows - 1})
    return DriftEstimate(
        shift=(int(x) - box.xtl, int(y) - box.ytl),
        score=float(max_score),
        at_edge=at_edge,
    )


@dataclass(frozen=True, slots=True)
class DriftCheck:
    """
    Rules for rejecting a drift estimate.

    The defaults were chosen on DeLTA's mother-machine test movie, where good
    matches score at least 0.979, while blank, noisy or wrong-channel frames
    score below 0.5.
    """

    min_score: float = 0.8
    """Reject matches whose score is below this value."""
    reject_edge: bool = True
    """Reject matches whose peak is on the edge of the search range. The true
    drift may then be larger than the range, so the estimate is clamped. This
    also rejects drift exactly equal to the search margin."""
    max_step: int | None = None
    """If set, reject drift that differs from the previously accepted drift by
    more than this many pixels along x or y. This catches drift beyond the
    search range that aliases onto a periodic structure (such as the next
    mother-machine chamber) with a high score and away from the edge."""

    def __post_init__(self) -> None:
        """
        Validate the parameters.

        Raises
        ------
        ValueError
            If `min_score` is not in [-1, 1] or `max_step` is negative.
        """
        if not -1 <= self.min_score <= 1:
            msg = f"`min_score` must be in [-1, 1], got {self.min_score}."
            raise ValueError(msg)
        if self.max_step is not None and self.max_step < 0:
            msg = f"`max_step` must be None or non-negative, got {self.max_step}."
            raise ValueError(msg)

    def reasons(
        self, estimate: DriftEstimate, previous: tuple[int, int] | None = None
    ) -> list[str]:
        """
        List the reasons, if any, to reject a drift estimate.

        Parameters
        ----------
        estimate : DriftEstimate
            Drift estimate to check.
        previous : tuple[int, int] | None
            Last accepted drift ``(x, y)``, used by the `max_step` rule. If
            None, that rule is skipped.

        Returns
        -------
        list[str]
            Human-readable reasons; empty if the estimate is acceptable.
        """
        reasons = []
        if not math.isfinite(estimate.score) or estimate.score < self.min_score:
            reasons.append(
                f"low match score {estimate.score:.3f} (minimum {self.min_score:.3f})"
            )
        if self.reject_edge and estimate.at_edge:
            reasons.append(
                f"drift {estimate.shift} is at the edge of the search range; "
                "the true drift may be larger"
            )
        if self.max_step is not None and previous is not None:
            step = max(
                abs(estimate.shift[0] - previous[0]),
                abs(estimate.shift[1] - previous[1]),
            )
            if step > self.max_step:
                reasons.append(
                    f"drift jumped from {previous} to {estimate.shift} "
                    f"({step} px, maximum {self.max_step} px)"
                )
        return reasons


class DriftMatchError(RuntimeError):
    """
    Raised when the drift of a frame cannot be estimated reliably.

    Parameters
    ----------
    frame_index : int
        Index of the rejected frame, counting processed frames from 0.
    reasons : Sequence[str]
        Human-readable reasons for rejecting the estimate, most important
        first, as returned by :py:meth:`DriftCheck.reasons`. Must not be empty.
    estimate : DriftEstimate
        The rejected estimate.

    Raises
    ------
    TypeError
        If `reasons` is a single string instead of a sequence of strings.
    ValueError
        If `reasons` is empty.
    """

    def __init__(
        self, frame_index: int, reasons: Sequence[str], estimate: DriftEstimate
    ) -> None:
        if isinstance(reasons, str):
            msg = "reasons must be a sequence of strings, not a single string."
            raise TypeError(msg)
        if not reasons:
            msg = "At least one reason is required."
            raise ValueError(msg)
        self.frame_index = frame_index
        """Index of the rejected frame, counting processed frames from 0."""
        self.reasons = tuple(reasons)
        """Reasons for rejecting the estimate, most important first. Short
        enough for display one at a time."""
        self.reason = "; ".join(self.reasons)
        """All reasons joined with ``"; "``, for logs."""
        self.estimate = estimate
        """The rejected estimate."""
        super().__init__(f"Drift match failed on frame {frame_index}: {self.reason}")


@dataclass(frozen=True, slots=True)
class RoiFrame:
    """Preprocessed images of one ROI for one frame."""

    image: Image
    """Phase-contrast image (channel 0), min-max normalised to [0, 1]."""
    fluo: Mapping[int, Image]
    """Fluorescence images by channel index, for the channels acquired in this
    frame only. Values are not normalised, as in DeLTA's ``ROI.fluo_stack``."""


@dataclass(frozen=True, slots=True)
class ProcessedFrame:
    """Result of preprocessing one frame."""

    index: int
    """Index of the frame, counting calls to `FramePreprocessor.process` from 0
    (frames rejected for drift included)."""
    acquired: frozenset[int]
    """Channels acquired in this frame (always includes 0)."""
    drift: DriftEstimate | None
    """Drift of this frame, or None if drift correction is disabled."""
    corrected: Image
    """Phase-contrast channel of the whole frame after rotation and drift
    correction, before cropping and normalisation (float32 in [0, 1])."""
    rois: tuple[RoiFrame, ...]
    """Preprocessed images, one per ROI, in the order of
    `FramePreprocessor.roi_boxes`."""


class FramePreprocessor:
    """
    Preprocess microscopy frames one at a time, as they are acquired.

    Applies the same corrections as DeLTA's batch
    :py:meth:`delta.pipeline.Position.preprocess`: rotation, drift correction
    against a fixed reference, cropping into ROIs, and per-frame min-max
    normalisation of the phase-contrast channel. Everything that depends on
    the reference frame (rotation angle, ROI boxes, drift template) is computed
    once, usually with :py:meth:`from_reference`.

    Parameters
    ----------
    frame_shape : tuple[int, int]
        Shape ``(y, x)`` of the incoming frames.
    n_channels : int
        Number of channels per frame. Channel 0 is phase contrast, the others
        are fluorescence.
    roi_boxes : Sequence[CroppingBox]
        ROI boxes, in the rotated frame coordinates.
    angle : float | None
        Rotation correction angle in degrees, or None to disable rotation
        correction.
    drift_box : CroppingBox | None
        Box where `template` was cut from the reference, or None to disable
        drift correction.
    template : Image | None
        Drift template, or None to disable drift correction.
    drift_check : DriftCheck
        Rules for rejecting unreliable drift estimates.

    Raises
    ------
    ValueError
        If the arguments are inconsistent.
    """

    def __init__(
        self,
        *,
        frame_shape: tuple[int, int],
        n_channels: int,
        roi_boxes: Sequence[CroppingBox],
        angle: float | None,
        drift_box: CroppingBox | None,
        template: Image | None,
        drift_check: DriftCheck | None = None,
    ) -> None:
        if n_channels < 1:
            msg = f"`n_channels` must be at least 1, got {n_channels}."
            raise ValueError(msg)
        if not roi_boxes:
            msg = "At least one ROI box is required."
            raise ValueError(msg)
        height, width = frame_shape
        for box in roi_boxes:
            if box.shape[0] <= 0 or box.shape[1] <= 0:
                msg = f"ROI {box} must have a positive size."
                raise ValueError(msg)
            if box.ytl >= height or box.ybr <= 0 or box.xtl >= width or box.xbr <= 0:
                msg = f"ROI {box} does not overlap frames of shape {frame_shape}."
                raise ValueError(msg)
        if (drift_box is None) != (template is None):
            msg = "`drift_box` and `template` must be both given or both None."
            raise ValueError(msg)
        if template is not None:
            if template.ndim != 2 or template.size == 0:
                msg = f"The drift template must be a non-empty 2D image, got shape {template.shape}."
                raise ValueError(msg)
            template = template.copy()
            template.flags.writeable = False

        self._frame_shape = (height, width)
        self._n_channels = n_channels
        self._roi_boxes = tuple(roi_boxes)
        self._angle = angle
        self._drift_box = drift_box
        self._template = template
        self._drift_check = drift_check if drift_check is not None else DriftCheck()
        self._next_index = 0
        self._last_drift: tuple[int, int] | None = None
        self._last_acquired: dict[int, int] = {}

    @classmethod
    def from_reference(
        cls,
        reference: npt.NDArray[Any],
        config: Config,
        *,
        n_channels: int = 1,
        drift_check: DriftCheck | None = None,
    ) -> Self:
        """
        Set up a preprocessor from a reference frame, as DeLTA does in batch.

        Follows :py:meth:`delta.pipeline.Position.preprocess`: compute the
        rotation angle with :py:func:`delta.imgops.deskew`, rotate the
        reference, detect ROIs with the ``rois`` model if the configuration has
        one (otherwise use one full-frame ROI), and cut the drift template with
        :py:func:`delta.imgops.drift_template`.

        Parameters
        ----------
        reference : np.ndarray
            2D phase-contrast image of the reference frame (usually the first
            frame), either float with values in [0, 1] or uint8/uint16/uint32.
        config : Config
            DeLTA configuration. ``correct_rotation``, ``correct_drift``,
            ``whole_frame_drift`` and the presence of a ``rois`` model are used.
        n_channels : int
            Number of channels in the incoming frames.
        drift_check : DriftCheck | None
            Rules for rejecting unreliable drift estimates. Defaults to
            ``DriftCheck()``.

        Returns
        -------
        FramePreprocessor
            Preprocessor ready for :py:meth:`process`.

        Raises
        ------
        ValueError
            If `reference` is not a valid 2D image, if no ROI is detected, or if
            the drift template is empty.
        TypeError
            If `reference` has an unsupported dtype.
        """
        if reference.ndim != 2:
            msg = f"The reference must be a 2D image, got shape {reference.shape}."
            raise ValueError(msg)
        image = _as_unit_float(reference, "reference")

        angle = None
        if config.correct_rotation:
            angle = imgops.deskew(image)
            LOGGER.info("Rotation correction: %.2f degrees", angle)
            image = imgops.affine_transform(image, angle=angle, order=1)

        if "rois" in config.models:
            roi_boxes = Position.find_roi_boxes(image, config)
            if not roi_boxes:
                msg = "No ROI detected in the reference frame."
                raise ValueError(msg)
        else:
            roi_boxes = [CroppingBox.full(image)]
        LOGGER.info("%d ROI(s) detected.", len(roi_boxes))

        drift_box = template = None
        if config.correct_drift:
            drift_box, template_ = imgops.drift_template(
                roi_boxes, image, whole_frame=config.whole_frame_drift
            )
            template = np.asarray(template_, dtype=np.float32)
            if template.size == 0:
                msg = (
                    f"The drift template ({drift_box}) is empty: the ROIs leave "
                    "no room above them. Set `whole_frame_drift` in the config."
                )
                raise ValueError(msg)

        return cls(
            frame_shape=(image.shape[0], image.shape[1]),
            n_channels=n_channels,
            roi_boxes=roi_boxes,
            angle=angle,
            drift_box=drift_box,
            template=template,
            drift_check=drift_check,
        )

    @property
    def frame_shape(self) -> tuple[int, int]:
        """Shape ``(y, x)`` of the incoming frames."""
        return self._frame_shape

    @property
    def n_channels(self) -> int:
        """Number of channels per frame."""
        return self._n_channels

    @property
    def angle(self) -> float | None:
        """Rotation correction angle in degrees, or None if disabled."""
        return self._angle

    @property
    def roi_boxes(self) -> tuple[CroppingBox, ...]:
        """ROI boxes, in the rotated frame coordinates."""
        return self._roi_boxes

    @property
    def drift_box(self) -> CroppingBox | None:
        """Box of the drift template in the reference, or None if disabled."""
        return self._drift_box

    @property
    def template(self) -> Image | None:
        """Read-only drift template, or None if drift correction is disabled."""
        return self._template

    @property
    def drift_check(self) -> DriftCheck:
        """Rules for rejecting unreliable drift estimates."""
        return self._drift_check

    @property
    def frames_seen(self) -> int:
        """Number of frames passed to :py:meth:`process`, rejected ones included."""
        return self._next_index

    @property
    def last_drift(self) -> tuple[int, int] | None:
        """Drift ``(x, y)`` of the last accepted frame, if any."""
        return self._last_drift

    @property
    def last_acquired(self) -> Mapping[int, int]:
        """Index of the last accepted frame in which each channel was acquired."""
        return MappingProxyType(self._last_acquired)

    def process(
        self, frame: npt.NDArray[Any], *, acquired: Collection[int] | None = None
    ) -> ProcessedFrame:
        """
        Preprocess one frame.

        Parameters
        ----------
        frame : np.ndarray
            Frame of shape ``(n_channels, y, x)``, either float with values in
            [0, 1] or uint8/uint16/uint32 (rescaled like DeLTA's reader does).
        acquired : Collection[int] | None
            Channels actually acquired in this frame. Planes of other channels
            are never read, so they may hold anything. Must include channel 0.
            Defaults to all channels.

        Returns
        -------
        ProcessedFrame
            Drift estimate and preprocessed images of each ROI.

        Raises
        ------
        ValueError
            If `frame` has the wrong shape or values, or `acquired` is invalid.
            The frame does not consume an index in that case.
        TypeError
            If `frame` has an unsupported dtype.
        DriftMatchError
            If the drift of the frame cannot be estimated reliably (see
            `drift_check`). The frame consumes an index but nothing else
            changes, so processing can continue with the next frame.
        """
        expected_shape = (self._n_channels, *self._frame_shape)
        if frame.shape != expected_shape:
            msg = f"Expected a frame of shape {expected_shape}, got {frame.shape}."
            raise ValueError(msg)
        channels = self._check_acquired(acquired)
        planes = {c: _as_unit_float(frame[c], f"channel {c}") for c in channels}

        index = self._next_index
        self._next_index += 1

        if self._angle is not None:
            angle = self._angle
            planes = {
                c: imgops.affine_transform(p, angle=angle, order=1)
                for c, p in planes.items()
            }

        drift = None
        if self._drift_box is not None and self._template is not None:
            drift = estimate_drift(planes[0], self._drift_box, self._template)
            reasons = self._drift_check.reasons(drift, self._last_drift)
            if reasons:
                raise DriftMatchError(index, reasons, drift)
            shift = drift.shift
            planes = {
                c: imgops.affine_transform(p, shift=shift, order=1)
                for c, p in planes.items()
            }
            self._last_drift = shift

        rois = tuple(
            RoiFrame(
                image=normalize_frame(crop(planes[0], box)),
                fluo=MappingProxyType(
                    {c: crop(planes[c], box) for c in channels if c != 0}
                ),
            )
            for box in self._roi_boxes
        )
        corrected = planes[0]
        if np.shares_memory(corrected, frame):  # float32 input, no correction
            corrected = corrected.copy()
        for c in channels:
            self._last_acquired[c] = index
        return ProcessedFrame(
            index=index,
            acquired=frozenset(channels),
            drift=drift,
            corrected=corrected,
            rois=rois,
        )

    def _check_acquired(self, acquired: Collection[int] | None) -> tuple[int, ...]:
        if acquired is None:
            return tuple(range(self._n_channels))
        channels = tuple(sorted(set(acquired)))
        if 0 not in channels:
            msg = (
                "Channel 0 (phase contrast) must be acquired in every frame: it "
                "drives drift correction and segmentation."
            )
            raise ValueError(msg)
        invalid = [c for c in channels if not 0 <= c < self._n_channels]
        if invalid:
            msg = f"Unknown channel(s) {invalid}; frames have {self._n_channels}."
            raise ValueError(msg)
        return channels


def _as_unit_float(image: npt.NDArray[Any], name: str) -> Image:
    """
    Return `image` as float32 with values in [0, 1].

    Integer images are rescaled with :py:func:`delta.imgops.rescale_image`,
    like DeLTA's reader does. Float images are checked and cast to float32.

    Parameters
    ----------
    image : np.ndarray
        Image to convert.
    name : str
        Name of the image, for error messages.

    Returns
    -------
    Image
        Float32 image with values in [0, 1].

    Raises
    ------
    TypeError
        If the dtype is not supported.
    ValueError
        If a float image has values outside [0, 1] or non-finite values.
    """
    if image.dtype.type in {np.uint8, np.uint16, np.uint32}:
        return imgops.rescale_image(image)
    if not np.issubdtype(image.dtype, np.floating):
        msg = f"Unsupported dtype {image.dtype} for {name}; use float or uint8/16/32."
        raise TypeError(msg)
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        msg = f"Float values of {name} must be finite and within [0, 1]."
        raise ValueError(msg)
    return image.astype(np.float32, copy=False)
