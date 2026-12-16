from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import xarray as xr
from delta.imgops import CroppingBox

from delta_rt.preprocess import crop

SHAPE = (37, 53)


def delta_crop(image: npt.NDArray[Any], box: CroppingBox) -> npt.NDArray[Any]:
    """Crop with DeLTA's xarray-based implementation."""
    dims = [f"d{i}" for i in range(image.ndim - 2)] + ["y", "x"]
    return box.crop(xr.DataArray(image, dims=dims)).to_numpy()


def overlaps(box: CroppingBox, shape: tuple[int, int]) -> bool:
    return box.ytl < shape[0] and box.ybr > 0 and box.xtl < shape[1] and box.xbr > 0


@pytest.mark.parametrize(
    "box",
    [
        CroppingBox(xtl=5, ytl=3, xbr=20, ybr=30),  # inside
        CroppingBox(xtl=0, ytl=0, xbr=SHAPE[1], ybr=SHAPE[0]),  # full frame
        CroppingBox(xtl=-4, ytl=3, xbr=10, ybr=30),  # overhangs left
        CroppingBox(xtl=40, ytl=3, xbr=60, ybr=30),  # overhangs right
        CroppingBox(xtl=5, ytl=-6, xbr=20, ybr=10),  # overhangs top
        CroppingBox(xtl=5, ytl=30, xbr=20, ybr=45),  # overhangs bottom
        CroppingBox(xtl=-3, ytl=-2, xbr=60, ybr=41),  # larger than image
        CroppingBox(xtl=52, ytl=36, xbr=53, ybr=37),  # single pixel corner
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.uint8, np.uint16])
@pytest.mark.parametrize("leading", [(), (2,), (3, 2)])
def test_matches_delta(
    box: CroppingBox, dtype: type[np.generic], leading: tuple[int, ...]
) -> None:
    rng = np.random.default_rng(0)
    image = (rng.uniform(1, 200, (*leading, *SHAPE))).astype(dtype)

    result = crop(image, box)

    expected = delta_crop(image, box)
    assert result.shape == (*leading, *box.shape)
    assert result.dtype == image.dtype
    np.testing.assert_array_equal(result, expected)


def test_matches_delta_on_random_boxes() -> None:
    rng = np.random.default_rng(1)
    image = rng.uniform(0, 1, (2, *SHAPE)).astype(np.float32)
    n_checked = 0
    for _ in range(300):
        ytl = int(rng.integers(-15, SHAPE[0] + 5))
        xtl = int(rng.integers(-15, SHAPE[1] + 5))
        box = CroppingBox(
            xtl=xtl,
            ytl=ytl,
            xbr=xtl + int(rng.integers(1, 40)),
            ybr=ytl + int(rng.integers(1, 40)),
        )
        if overlaps(box, SHAPE):
            np.testing.assert_array_equal(crop(image, box), delta_crop(image, box))
            n_checked += 1
        else:
            with pytest.raises(ValueError, match="does not overlap"):
                crop(image, box)
    assert n_checked > 200


def test_padding_is_zero_and_content_is_copied() -> None:
    image = np.ones(SHAPE, dtype=np.float32)
    box = CroppingBox(xtl=-2, ytl=-3, xbr=4, ybr=5)

    result = crop(image, box)

    assert np.all(result[:3, :] == 0)
    assert np.all(result[:, :2] == 0)
    assert np.all(result[3:, 2:] == 1)
    result[...] = 7
    assert np.all(image == 1)


@pytest.mark.parametrize(
    "box",
    [
        CroppingBox(xtl=5, ytl=5, xbr=5, ybr=10),  # zero width
        CroppingBox(xtl=5, ytl=10, xbr=8, ybr=4),  # negative height
        CroppingBox(xtl=2, ytl=2, xbr=-2, ybr=-2),  # counted from the end
    ],
)
def test_rejects_boxes_without_positive_size(box: CroppingBox) -> None:
    with pytest.raises(ValueError, match="positive size"):
        crop(np.zeros(SHAPE, dtype=np.float32), box)


@pytest.mark.parametrize(
    "box",
    [
        CroppingBox(xtl=SHAPE[1], ytl=0, xbr=SHAPE[1] + 5, ybr=5),
        CroppingBox(xtl=0, ytl=-10, xbr=5, ybr=0),
    ],
)
def test_rejects_boxes_outside_image(box: CroppingBox) -> None:
    with pytest.raises(ValueError, match="does not overlap"):
        crop(np.zeros(SHAPE, dtype=np.float32), box)


def test_rejects_1d_input() -> None:
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        crop(np.zeros(10, dtype=np.float32), CroppingBox(xtl=0, ytl=0, xbr=2, ybr=2))
