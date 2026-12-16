"""
Per-frame preprocessing of time-lapse microscopy frames for DeLTA.

DeLTA's batch pipeline (:py:meth:`delta.pipeline.Position.preprocess`)
needs the whole movie up front. This module does the same work on one frame
at a time, as frames arrive from the microscope.
"""

import logging
import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
from delta.imgops import CroppingBox, Image, to_integer_values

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
            low,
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
    reason : str
        Human-readable explanation, suitable for display.
    estimate : DriftEstimate
        The rejected estimate.
    """

    def __init__(self, frame_index: int, reason: str, estimate: DriftEstimate) -> None:
        super().__init__(f"Drift match failed on frame {frame_index}: {reason}")
        self.frame_index = frame_index
        """Index of the rejected frame, counting processed frames from 0."""
        self.reason = reason
        """Human-readable explanation, suitable for display."""
        self.estimate = estimate
        """The rejected estimate."""
