"""
Headless core of the live demo.

Everything the napari demo (``scripts/demo.py``) and the benchmark
(``scripts/benchmark.py``) do, without a GUI: read a movie one frame at a time,
pace frames like an acquisition, preprocess and segment each frame, store the
results in rolling buffers, build a whole-frame labels image for display, and
time each stage. A frame whose drift cannot be estimated is skipped, with a
one-line message for display and the full reason in the log.
"""

import logging
import math
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import numpy.typing as npt
from delta.config import Config
from delta.imgops import CroppingBox, Image
from delta.utils import XPReader

from delta_rt.buffers import FrameBuffers
from delta_rt.preprocess import DriftCheck, DriftMatchError, FramePreprocessor
from delta_rt.segment import (
    FrameSegmenter,
    SegmentedFrame,
    mothermachine_config,
    store_segmentation,
)

LOGGER = logging.getLogger(__name__)

STAGES = ("preprocess", "segment")
"""Stages timed by :py:class:`LivePipeline`."""

SHOW_LAG_FROM_S = 0.05
"""Smallest delay behind the acquisition schedule shown in the overlay, in
seconds; smaller delays are scheduling jitter."""


@dataclass(frozen=True, slots=True)
class LatencyStats:
    """Summary of a series of per-frame latencies."""

    count: int
    """Number of frames."""
    mean_ms: float
    """Mean latency in milliseconds."""
    p95_ms: float
    """95th percentile latency in milliseconds."""

    @classmethod
    def of(cls, seconds: Sequence[float]) -> Self:
        """
        Summarise latencies.

        Parameters
        ----------
        seconds : Sequence[float]
            Latencies in seconds.

        Returns
        -------
        LatencyStats
            Count, mean and 95th percentile.

        Raises
        ------
        ValueError
            If `seconds` is empty.
        """
        if not seconds:
            msg = "No latencies to summarise."
            raise ValueError(msg)
        ms = np.asarray(seconds, dtype=np.float64) * 1e3
        return cls(
            count=len(ms), mean_ms=float(ms.mean()), p95_ms=float(np.percentile(ms, 95))
        )

    def __str__(self) -> str:
        """
        Format as ``mean 7.0 ms, p95 7.3 ms (n=192)``.

        Returns
        -------
        str
            One-line summary.
        """
        return f"mean {self.mean_ms:.1f} ms, p95 {self.p95_ms:.1f} ms (n={self.count})"


class LatencyLog:
    """Per-frame latencies of each stage, in seconds."""

    def __init__(self) -> None:
        self._seconds: dict[str, list[float]] = {stage: [] for stage in STAGES}

    def add(self, stage: str, seconds: float) -> None:
        """
        Record the latency of one stage for one frame.

        Parameters
        ----------
        stage : str
            One of :py:data:`STAGES`.
        seconds : float
            Latency in seconds.

        Raises
        ------
        KeyError
            If `stage` is unknown.
        """
        if stage not in self._seconds:
            msg = f"Unknown stage {stage!r}; expected one of {STAGES}."
            raise KeyError(msg)
        self._seconds[stage].append(seconds)

    def seconds(self, stage: str) -> tuple[float, ...]:
        """
        Return the recorded latencies of a stage.

        Parameters
        ----------
        stage : str
            One of :py:data:`STAGES`.

        Returns
        -------
        tuple[float, ...]
            Latencies in seconds, in frame order.
        """
        return tuple(self._seconds[stage])

    def report(self) -> str:
        """
        Format mean and p95 latency of each stage.

        The first frame is reported on its own: it includes one-off costs such
        as compiling the model for the batch shape.

        Returns
        -------
        str
            One line per stage.
        """
        lines = []
        for stage in STAGES:
            samples = self._seconds[stage]
            if not samples:
                lines.append(f"{stage:<10}  no frames")
                continue
            line = f"{stage:<10}  first frame {samples[0] * 1e3:.0f} ms"
            if len(samples) > 1:
                line += f"; then {LatencyStats.of(samples[1:])}"
            lines.append(line)
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class FrameUpdate:
    """What the live display shows for one frame."""

    number: int
    """Frame number in the movie, as in its file names."""
    raw: npt.NDArray[Any]
    """Phase-contrast channel as acquired."""
    corrected: Image | None
    """Phase-contrast channel after rotation and drift correction, or None if
    the frame was skipped."""
    labels: npt.NDArray[np.uint32] | None
    """Whole-frame cell labels (see :py:func:`compose_labels`), or None if the
    frame was skipped."""
    drift: tuple[int, int] | None
    """Measured drift ``(x, y)`` in pixels, or None if skipped or disabled."""
    preprocess_ms: float
    """Preprocessing latency in milliseconds."""
    segment_ms: float | None
    """Segmentation latency in milliseconds, or None if skipped."""
    skipped: str | None = None
    """``"frame N skipped: <first reason>"`` if the frame was skipped."""
    lag_s: float = 0.0
    """How far processing is behind the acquisition schedule, in seconds."""

    @property
    def latency_ms(self) -> float:
        """Total per-frame latency in milliseconds."""
        return self.preprocess_ms + (self.segment_ms or 0.0)

    def overlay_text(self) -> str:
        """
        Format the text overlay.

        Returns
        -------
        str
            Frame number, drift and latency, or the skip message.
        """
        if self.skipped is not None:
            return self.skipped
        drift = (
            "off" if self.drift is None else f"x={self.drift[0]}, y={self.drift[1]} px"
        )
        lines = [
            f"frame {self.number}",
            f"drift {drift}",
            (
                f"latency {self.latency_ms:.0f} ms (preprocess "
                f"{self.preprocess_ms:.0f} ms + segment {self.segment_ms or 0.0:.0f} ms)"
            ),
        ]
        if self.lag_s >= SHOW_LAG_FROM_S:
            lines.append(f"{self.lag_s:.1f} s behind acquisition")
        return "\n".join(lines)


def compose_labels(
    frame_shape: tuple[int, int],
    boxes: Sequence[CroppingBox],
    segmented: SegmentedFrame,
) -> npt.NDArray[np.uint32]:
    """
    Paste each ROI's labels into one whole-frame labels image.

    Labels of ROI ``i`` are offset by ``i * stride`` so they stay distinct,
    where ``stride`` is 100, or more if a ROI has more labels. With a fixed
    offset, a cell keeps its colour while its number in the chamber is stable.

    Parameters
    ----------
    frame_shape : tuple[int, int]
        Shape ``(y, x)`` of the frame.
    boxes : Sequence[CroppingBox]
        ROI boxes, in frame coordinates. Parts outside the frame are dropped.
    segmented : SegmentedFrame
        Segmentation of each ROI.

    Returns
    -------
    np.ndarray
        Labels image of shape `frame_shape`, 0 for background.

    Raises
    ------
    ValueError
        If the number of boxes and ROIs differ.
    """
    if len(boxes) != len(segmented.rois):
        msg = f"Got {len(boxes)} boxes for {len(segmented.rois)} ROIs."
        raise ValueError(msg)
    largest = max((int(roi.labels.max()) for roi in segmented.rois), default=0)
    stride = max(100, largest + 1)
    height, width = frame_shape
    out = np.zeros(frame_shape, dtype=np.uint32)
    for i, (box, roi) in enumerate(zip(boxes, segmented.rois, strict=True)):
        y0, y1 = max(box.ytl, 0), min(box.ybr, height)
        x0, x1 = max(box.xtl, 0), min(box.xbr, width)
        if y0 >= y1 or x0 >= x1:
            continue
        labels = roi.labels[y0 - box.ytl : y1 - box.ytl, x0 - box.xtl : x1 - box.xtl]
        np.copyto(
            out[y0:y1, x0:x1], labels.astype(np.uint32) + i * stride, where=labels > 0
        )
    return out


class LivePipeline:
    """
    Preprocess, segment and buffer frames one at a time, and time each stage.

    Parameters
    ----------
    preprocessor : FramePreprocessor
        Configured from the movie's first frame.
    segmenter : FrameSegmenter
        Segmentation model.
    buffers : FrameBuffers | None
        Rolling buffers to fill; created from `preprocessor` if None.
    clock : Callable[[], float]
        Time source in seconds, for latencies.
    """

    def __init__(
        self,
        preprocessor: FramePreprocessor,
        segmenter: FrameSegmenter,
        *,
        buffers: FrameBuffers | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.preprocessor = preprocessor
        self.segmenter = segmenter
        self.buffers = (
            FrameBuffers.for_preprocessor(preprocessor) if buffers is None else buffers
        )
        self.latencies = LatencyLog()
        """Latencies of frames that were not skipped."""
        self._clock = clock

    def step(
        self,
        number: int,
        frame: npt.NDArray[Any],
        *,
        acquired: Collection[int] | None = None,
        lag_s: float = 0.0,
    ) -> FrameUpdate:
        """
        Process one frame.

        Parameters
        ----------
        number : int
            Frame number to display, as in the movie's file names.
        frame : np.ndarray
            Frame of shape ``(channels, y, x)``.
        acquired : Collection[int] | None
            Channels acquired in this frame (all by default).
        lag_s : float
            How far behind the acquisition schedule this frame is, in seconds.

        Returns
        -------
        FrameUpdate
            What to display. If the drift of the frame cannot be estimated,
            the frame is skipped: nothing is buffered, `FrameUpdate.skipped`
            holds ``"frame N skipped: <first reason>"`` and the full reason is
            logged as a warning.
        """
        start = self._clock()
        try:
            result = self.preprocessor.process(frame, acquired=acquired)
        except DriftMatchError as err:
            LOGGER.warning("Frame %d skipped: %s", number, err.reason)
            return FrameUpdate(
                number=number,
                raw=frame[0],
                corrected=None,
                labels=None,
                drift=None,
                preprocess_ms=(self._clock() - start) * 1e3,
                segment_ms=None,
                skipped=f"frame {number} skipped: {err.reasons[0]}",
                lag_s=lag_s,
            )
        preprocessed = self._clock()
        segmented = self.segmenter.segment(result)
        segmentation_done = self._clock()
        self.buffers.push(result)
        store_segmentation(self.buffers, segmented)

        self.latencies.add("preprocess", preprocessed - start)
        self.latencies.add("segment", segmentation_done - preprocessed)
        return FrameUpdate(
            number=number,
            raw=frame[0],
            corrected=result.corrected,
            labels=compose_labels(
                self.preprocessor.frame_shape, self.preprocessor.roi_boxes, segmented
            ),
            drift=None if result.drift is None else result.drift.shift,
            preprocess_ms=(preprocessed - start) * 1e3,
            segment_ms=(segmentation_done - preprocessed) * 1e3,
            lag_s=lag_s,
        )


def read_frames(
    reader: XPReader,
    position: int,
    *,
    blank: Collection[int] = (),
    limit: int | None = None,
) -> Iterator[tuple[int, npt.NDArray[np.float32]]]:
    """
    Read a movie one frame at a time, as files would arrive.

    Parameters
    ----------
    reader : XPReader
        DeLTA reader for the movie.
    position : int
        Position to read.
    blank : Collection[int]
        Frame numbers to replace with an all-zero frame, to show how a frame
        whose drift cannot be measured is skipped.
    limit : int | None
        Read at most this many frames.

    Yields
    ------
    number : int
        Frame number, as in the file names.
    frame : np.ndarray
        Float32 frame of shape ``(channels, y, x)`` with values in [0, 1].

    Raises
    ------
    ValueError
        If a frame number in `blank` is not in the movie.
    """
    unknown = sorted(set(blank) - set(reader.frames))
    if unknown:
        msg = f"Frames {unknown} are not in the movie ({reader.frames})."
        raise ValueError(msg)
    numbers = list(reader.frames)[:limit]
    for number in numbers:
        frame = reader.images(
            position=position, frames=range(number, number + 1)
        ).to_numpy()[0]
        if number in blank:
            frame = np.zeros_like(frame)
        yield number, np.asarray(frame, dtype=np.float32)


def paced[T](
    items: Iterable[T],
    fps: float,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[tuple[T, float]]:
    """
    Release items on an acquisition schedule, best effort, never dropping any.

    Item ``i`` is due ``i / fps`` seconds after the first. If it is early, wait
    until it is due; if processing fell behind, release it at once and report
    how late it is.

    Parameters
    ----------
    items : Iterable[T]
        Items to release, such as frames.
    fps : float
        Acquisition rate in frames per second.
    clock : Callable[[], float]
        Monotonic time source in seconds.
    sleep : Callable[[float], None]
        Function that waits for a number of seconds.

    Yields
    ------
    item : T
        Next item.
    lag : float
        Seconds behind schedule, 0 if on time.

    Raises
    ------
    ValueError
        If `fps` is not a positive finite number.
    """
    if not (math.isfinite(fps) and fps > 0):
        msg = f"fps must be a positive number, got {fps}."
        raise ValueError(msg)
    period = 1 / fps
    start: float | None = None
    for i, item in enumerate(items):
        now = clock()
        if start is None:
            start = now
        due = start + i * period
        if now < due:
            sleep(due - now)
            yield item, 0.0
        else:
            yield item, now - due


def build_pipeline(
    reader: XPReader,
    position: int,
    *,
    config: Config | None = None,
    drift_check: DriftCheck | None = None,
) -> LivePipeline:
    """
    Set up preprocessing and segmentation from a movie's first frame.

    Parameters
    ----------
    reader : XPReader
        DeLTA reader for the movie.
    position : int
        Position to process.
    config : Config | None
        DeLTA configuration with ``rois`` and ``seg`` models; defaults to
        :py:func:`delta_rt.segment.mothermachine_config` (downloads the models
        on first use).
    drift_check : DriftCheck | None
        Rules for rejecting drift estimates.

    Returns
    -------
    LivePipeline
        Pipeline ready for :py:meth:`LivePipeline.step`.
    """
    config = mothermachine_config() if config is None else config
    first = reader.images(
        position=position, frames=range(reader.frames[0], reader.frames[0] + 1)
    ).to_numpy()[0]
    preprocessor = FramePreprocessor.from_reference(
        first[0], config, n_channels=first.shape[0], drift_check=drift_check
    )
    return LivePipeline(preprocessor, FrameSegmenter.from_config(config))
