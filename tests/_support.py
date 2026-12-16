"""Helpers shared by the tests."""

from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
from delta import imgops
from delta.config import Config, ModelConfig
from delta.imgops import Image


def make_config(
    *,
    correct_rotation: bool = True,
    correct_drift: bool = True,
    whole_frame_drift: bool = False,
    rois: bool = False,
) -> Config:
    """
    Build a DeLTA configuration without downloading any model.

    `Position.preprocess` only reads the ``seg`` model's target size, and the
    ``rois`` entry only decides whether ROIs are detected; no weights are loaded
    as long as `Position.find_roi_boxes` is not actually run.

    Parameters
    ----------
    correct_rotation, correct_drift, whole_frame_drift : bool
        Copied to the corresponding `Config` fields.
    rois : bool
        Whether to include a ``rois`` model entry.

    Returns
    -------
    Config
        Mother-machine-like configuration.
    """
    models = {
        "seg": ModelConfig(
            model_path=Path(),
            target_size=(256, 32),
            min_area=20,
            tolerable_resizing_factor=1,
            batch_size=1,
            chunk_size=64,
        )
    }
    if rois:
        models["rois"] = ModelConfig(
            model_path=Path(),
            target_size=(512, 512),
            min_area=500,
            tolerable_resizing_factor=4,
            batch_size=1,
            chunk_size=1,
        )
    return Config(
        models=models,
        backends={},
        correct_rotation=correct_rotation,
        correct_drift=correct_drift,
        whole_frame_drift=whole_frame_drift,
    )


def synthetic_texture(shape: tuple[int, int], seed: int = 0) -> Image:
    """
    Make a smooth, non-periodic random texture with values in [0.1, 0.9].

    Parameters
    ----------
    shape : tuple[int, int]
        Image shape ``(y, x)``.
    seed : int
        Random seed.

    Returns
    -------
    Image
        Float32 texture.
    """
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(shape).astype(np.float32)
    smooth = np.asarray(cv2.GaussianBlur(noise, (0, 0), 3), dtype=np.float32)
    smooth -= smooth.min()
    smooth /= smooth.max()
    return np.asarray(0.1 + 0.8 * smooth, dtype=np.float32)


def shift_image(image: Image, dx: int, dy: int) -> Image:
    """
    Move image content by an integer number of pixels.

    Uses DeLTA's own `affine_transform` (replicated borders), so that the
    drift DeLTA reports for the result is exactly ``(dx, dy)``.

    Parameters
    ----------
    image : Image
        2D image.
    dx, dy : int
        Displacement of the content along x and y.

    Returns
    -------
    Image
        Shifted image.
    """
    return np.asarray(
        imgops.affine_transform(image, shift=(-dx, -dy), order=1), dtype=np.float32
    )


class FakeModel:
    """
    Stand-in for the segmentation U-Net: logits = input - 0.5.

    The mask DeLTA makes from these logits is ``input > 0.5`` (area-filtered).
    Inputs of every call are recorded in `calls`.
    """

    def __init__(self) -> None:
        self.calls: list[npt.NDArray[np.float32]] = []

    def predict_on_batch(self, x: npt.NDArray[np.float32], /) -> npt.ArrayLike:
        """
        Return ``x - 0.5`` and record `x`.

        Parameters
        ----------
        x : np.ndarray
            Batch of inputs.

        Returns
        -------
        np.ndarray
            Fake logits, same shape as `x`.
        """
        self.calls.append(x.copy())
        return (x - 0.5).astype(np.float32)
