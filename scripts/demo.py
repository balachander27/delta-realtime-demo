"""
Live demo: per-frame preprocessing and segmentation in napari.

Simulates an acquisition by feeding a DeLTA movie to delta_rt one frame at a
time, in a background thread so the viewer stays responsive. Shows the raw
frame, the drift-corrected frame with the cell labels on top, and a text
overlay with the frame number, the measured drift and the per-frame latency.
A frame whose drift cannot be measured is skipped and reported as
"frame N skipped: <reason>"; the full reason goes to the log.

Usage::

    uv sync --extra demo
    uv run python scripts/demo.py
    uv run python scripts/demo.py --movie "/data/Pos{p}Chan{c}Frames{t}.png" --fps 2
    uv run python scripts/demo.py --blank-frame 20  # show a skipped frame
"""

import argparse
import logging
import os
import sys
from collections.abc import Iterator
from typing import Any

# DeLTA imports Keras, which reads its backend when first imported.
os.environ.setdefault("KERAS_BACKEND", "jax")

import napari
import numpy as np
import numpy.typing as npt
from delta.assets import download_demo_movie
from delta.utils import XPReader
from napari.qt.threading import WorkerBase, create_worker

from delta_rt.live import FrameUpdate, LivePipeline, build_pipeline, paced, read_frames
from delta_rt.preprocess import DriftCheck

LOGGER = logging.getLogger("delta_rt.demo")

GAP = 20
"""Pixels between the raw and the corrected panel."""

DRIFT_CHECK = DriftCheck(max_step=5)
"""Also reject drift that jumps by more than 5 px between accepted frames,
which catches estimates aliased by the chamber period (see the README)."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse command-line arguments.

    Parameters
    ----------
    argv : list[str] | None
        Arguments, or None for ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--movie",
        help=(
            "file-name pattern with {p}, {c} and {t}, e.g. "
            "'Pos{p}Chan{c}Frames{t}.png' (default: DeLTA's mother-machine demo "
            "movie, downloaded on first use)"
        ),
    )
    parser.add_argument("--position", type=int, default=1, help="position (default 1)")
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help=(
            "simulated acquisition rate (default 1). Frames are never dropped: "
            "if processing is slower, the overlay shows how far behind it is"
        ),
    )
    parser.add_argument(
        "--blank-frame",
        type=int,
        action="append",
        default=[],
        metavar="N",
        help="replace frame N with a blank frame to show a skip (repeatable)",
    )
    parser.add_argument(
        "--frames", type=int, default=None, help="number of frames (default: all)"
    )
    return parser.parse_args(argv)


def acquire(
    movie: str, args: argparse.Namespace, pipelines: list[LivePipeline]
) -> Iterator[str | FrameUpdate]:
    """
    Simulate the acquisition; runs in a worker thread.

    Parameters
    ----------
    movie : str
        File-name pattern of the movie.
    args : argparse.Namespace
        Command-line arguments.
    pipelines : list[LivePipeline]
        The pipeline is appended here once built, for the final report.

    Yields
    ------
    str | FrameUpdate
        Status messages, then one update per frame.
    """
    yield "Loading the models and analysing the first frame..."
    reader = XPReader(movie)
    pipeline = build_pipeline(reader, args.position, drift_check=DRIFT_CHECK)
    pipelines.append(pipeline)
    yield (
        f"{len(pipeline.preprocessor.roi_boxes)} chambers found; "
        f"acquiring at {args.fps:g} frame(s) per second..."
    )
    frames = read_frames(
        reader, args.position, blank=args.blank_frame, limit=args.frames
    )
    for (number, frame), lag in paced(frames, args.fps):
        yield pipeline.step(number, frame, lag_s=lag)


class LiveView:
    """
    napari layers and text overlay showing the latest frame.

    Parameters
    ----------
    viewer : napari.Viewer
        Viewer to draw in.
    """

    def __init__(self, viewer: napari.Viewer) -> None:
        self._viewer = viewer
        self._text = viewer.canvas.overlays.text
        self._text.visible = True
        self._text.position = "top_left"
        self._text.font_size = 14
        self._raw: Any = None
        self._corrected: Any = None
        self._labels: Any = None
        self._contrast_set = False

    def handle(self, item: str | FrameUpdate) -> None:
        """
        Show a status message or a frame update; runs in the GUI thread.

        Parameters
        ----------
        item : str | FrameUpdate
            Item yielded by :py:func:`acquire`.
        """
        if isinstance(item, str):
            self._text.text = item
            return
        if self._raw is None:
            self._add_layers(item.raw.shape)
        self._raw.data = item.raw
        if item.corrected is not None and item.labels is not None:
            self._corrected.data = item.corrected
            self._labels.data = item.labels
        if not self._contrast_set:
            self._set_contrast(item.raw)
        self._text.text = item.overlay_text()

    def finish(self) -> None:
        """Note the end of the movie in the overlay."""
        self._text.text += "\nend of movie"

    def _add_layers(self, shape: tuple[int, ...]) -> None:
        height, width = shape
        blank = np.zeros((height, width), dtype=np.float32)
        right = (0, width + GAP)
        self._raw = self._viewer.add_image(blank, name="raw frame", colormap="gray")
        self._corrected = self._viewer.add_image(
            blank, name="drift-corrected", colormap="gray", translate=right
        )
        self._labels = self._viewer.add_labels(
            np.zeros((height, width), dtype=np.uint32),
            name="cells",
            translate=right,
            opacity=0.45,
        )
        self._viewer.reset_view()

    def _set_contrast(self, image: npt.NDArray[Any]) -> None:
        low, high = (float(v) for v in np.percentile(image, [0.5, 99.5]))
        if high > low:  # not a blank frame
            for layer in (self._raw, self._corrected):
                layer.contrast_limits = (low, high)
            self._contrast_set = True


def main(argv: list[str] | None = None) -> int:
    """
    Open the viewer and run the simulated acquisition.

    Parameters
    ----------
    argv : list[str] | None
        Command-line arguments, or None for ``sys.argv[1:]``.

    Returns
    -------
    int
        Exit status.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    movie = args.movie or str(download_demo_movie("mothermachine"))
    viewer = napari.Viewer(title="delta-realtime-demo")
    view = LiveView(viewer)
    pipelines: list[LivePipeline] = []
    reported = False

    def report() -> None:
        nonlocal reported
        if pipelines and not reported:
            reported = True
            print("Per-frame latency:")
            print(pipelines[0].latencies.report())

    def finished() -> None:
        view.finish()
        report()

    worker = create_worker(acquire, movie, args, pipelines)
    worker.yielded.connect(view.handle)
    worker.finished.connect(finished)
    worker.errored.connect(lambda err: LOGGER.error("Acquisition stopped: %s", err))
    worker.start()
    napari.run()

    worker.quit()
    WorkerBase.await_workers(msecs=5000)
    report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
