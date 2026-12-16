"""Shared fixtures: DeLTA's mother-machine test movie."""

import os

# Pick the backend DeLTA installs with the `jax-cpu` extra before it is imported.
os.environ.setdefault("KERAS_BACKEND", "jax")

from pathlib import Path

import pooch
import pytest
import xarray as xr
from delta import utils
from delta.imgops import CroppingBox
from delta.pipeline import Position

SDIST_URL = (
    "https://files.pythonhosted.org/packages/9f/7d/"
    "e785c3c0fe9c65782112f6b2d665129a4b0188c0802424497683dad75885/"
    "delta_microscopy-3.0.0.tar.gz"
)
SDIST_SHA256 = "68e17d7d87f8022d8cde5d4b6ff428b6c8249af4441ed3c2f81f63d83dd7cfd6"
MOVIE = "delta_microscopy-3.0.0/tests/data/movie_mothermachine_tif"
POSITIONS = (1, 2)
CHANNELS = (1, 2)
FRAMES = range(1, 11)


def _members() -> list[str]:
    tifs = [
        f"{MOVIE}/Position{p:02d}Channel{c:02d}Frames{t:06d}.tif"
        for p in POSITIONS
        for c in CHANNELS
        for t in FRAMES
    ]
    results = [f"{MOVIE}/expected_results/Position{p:06d}.nc" for p in POSITIONS]
    return tifs + results


@pytest.fixture(scope="session")
def movie_dir() -> Path:
    """
    Folder holding DeLTA 3.0.0's mother-machine test movie.

    The DeLTA sdist (76 MB) is downloaded on first use, checked against its
    PyPI SHA-256, and cached in the OS cache folder, or in the folder named by
    the ``DELTA_RT_DATA_DIR`` environment variable. Only the movie frames and
    the expected results are extracted.

    Returns
    -------
    Path
        Path to the ``movie_mothermachine_tif`` folder.
    """
    cache = os.environ.get("DELTA_RT_DATA_DIR") or pooch.os_cache("delta-realtime-demo")
    paths = pooch.retrieve(
        SDIST_URL,
        known_hash=f"sha256:{SDIST_SHA256}",
        fname="delta_microscopy-3.0.0.tar.gz",
        path=cache,
        processor=pooch.Untar(members=_members()),
        progressbar=False,
    )
    first = next(Path(p) for p in paths if p.endswith("Frames000001.tif"))
    return first.parent


@pytest.fixture(scope="session")
def movies(movie_dir: Path) -> dict[int, xr.DataArray]:
    """
    Frames of each position, read with DeLTA's own reader.

    Returns
    -------
    dict[int, xr.DataArray]
        Float32 stacks of dimensions ``(frame, channel, y, x)``: 10 frames, 2
        channels (phase contrast, fluorescence), 520 x 696 pixels.
    """
    reader = utils.XPReader(movie_dir / "Position{p}Channel{c}Frames{t}.tif")
    return {p: reader.images(position=p) for p in POSITIONS}


@pytest.fixture(scope="session")
def chamber_boxes(movie_dir: Path) -> dict[int, list[CroppingBox]]:
    """
    Chamber boxes that DeLTA's ROI model found, from its expected results.

    Returns
    -------
    dict[int, list[CroppingBox]]
        Chamber boxes of each position (18 for position 1, 19 for position 2,
        including a partial chamber on the left edge).
    """
    return {
        p: [
            roi.box
            for roi in Position.load_netcdf(
                movie_dir / f"expected_results/Position{p:06d}.nc"
            ).rois
        ]
        for p in POSITIONS
    }
