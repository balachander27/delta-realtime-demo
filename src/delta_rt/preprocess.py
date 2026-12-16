"""
Per-frame preprocessing of time-lapse microscopy frames for DeLTA.

DeLTA's batch pipeline (:py:meth:`delta.pipeline.Position.preprocess`)
needs the whole movie up front. This module does the same work on one frame
at a time, as frames arrive from the microscope.
"""

import logging
from typing import Any

import numpy as np
import numpy.typing as npt
from delta.imgops import CroppingBox, Image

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
