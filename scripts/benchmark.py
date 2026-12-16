"""
Benchmark the per-frame latency of preprocessing and segmentation.

Runs the live pipeline headless (no napari, no pacing) on a DeLTA movie, one
frame at a time, and prints the mean and 95th percentile latency of each stage.

Usage::

    uv run python scripts/benchmark.py
    uv run python scripts/benchmark.py --movie "/data/Pos{p}Chan{c}Frames{t}.png"
"""

import argparse
import os
import platform
import sys
import time

# DeLTA imports Keras, which reads its backend when first imported.
os.environ.setdefault("KERAS_BACKEND", "jax")

from delta.assets import download_demo_movie
from delta.utils import XPReader

from delta_rt.live import build_pipeline, read_frames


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
        "--frames", type=int, default=None, help="number of frames (default: all)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """
    Run the benchmark and print the results.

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
    movie = args.movie or download_demo_movie("mothermachine")
    reader = XPReader(movie)

    start = time.perf_counter()
    pipeline = build_pipeline(reader, args.position)
    setup = time.perf_counter() - start

    processed = skipped = 0
    for number, frame in read_frames(reader, args.position, limit=args.frames):
        update = pipeline.step(number, frame)
        processed += 1
        skipped += update.skipped is not None

    height, width = pipeline.preprocessor.frame_shape
    print(f"movie       {movie}, position {args.position}")
    print(
        f"frames      {processed} ({skipped} skipped), {width}x{height} px, "
        f"{len(reader.channels)} channels, {len(pipeline.preprocessor.roi_boxes)} "
        "chambers"
    )
    print(
        f"machine     {platform.system()} {platform.machine()}, "
        f"{os.cpu_count()} CPUs, Keras backend {os.environ['KERAS_BACKEND']}"
    )
    print(f"setup       {setup:.1f} s (models, rotation, chambers, drift template)")
    print(pipeline.latencies.report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
