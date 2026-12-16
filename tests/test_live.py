"""Offline tests of the live demo's headless core, with a fake model."""

import logging
from collections.abc import Callable, Iterator
from itertools import starmap
from pathlib import Path

import cv2
import numpy as np
import pytest
from delta.config import ModelConfig
from delta.imgops import CroppingBox
from delta.utils import XPReader

from delta_rt.live import (
    FrameUpdate,
    LatencyLog,
    LatencyStats,
    LivePipeline,
    build_pipeline,
    compose_labels,
    paced,
    read_frames,
)
from delta_rt.preprocess import FramePreprocessor
from delta_rt.segment import FrameSegmenter, RoiSegmentation, SegmentedFrame

from ._support import FakeModel, make_config, shift_image, synthetic_texture

SHAPE = (120, 160)
PHASE = synthetic_texture(SHAPE, seed=20)
FLUO = synthetic_texture(SHAPE, seed=21)
CONFIG = make_config(correct_rotation=False)


def frame_of(dx: int = 0, dy: int = 0) -> np.ndarray:
    return np.stack([shift_image(PHASE, dx, dy), shift_image(FLUO, dx, dy)])


def ticking(*times: float) -> Callable[[], float]:
    """Clock returning the given times, one per call."""
    values = iter(times)
    return lambda: next(values)


def make_pipeline(clock: Callable[[], float] | None = None) -> LivePipeline:
    pre = FramePreprocessor.from_reference(PHASE, CONFIG, n_channels=2)
    segmenter = FrameSegmenter(FakeModel(), CONFIG.models["seg"])
    if clock is None:
        return LivePipeline(pre, segmenter)
    return LivePipeline(pre, segmenter, clock=clock)


@pytest.fixture
def movie(tmp_path: Path) -> XPReader:
    """Two-channel, 4-frame uint16 PNG movie drifting 1 px per frame along x."""
    for t in range(1, 5):
        for c, image in enumerate(frame_of(t - 1, 0), start=1):
            pixels = np.round(image * 65535).astype(np.uint16)
            cv2.imwrite(str(tmp_path / f"Pos01Chan{c:02d}Frames{t:03d}.png"), pixels)
    return XPReader(tmp_path / "Pos{p}Chan{c}Frames{t}.png")


def test_step_preprocesses_segments_and_buffers() -> None:
    pipeline = make_pipeline(clock=ticking(10.0, 10.007, 10.657))
    frame = frame_of(3, -2)

    update = pipeline.step(12, frame)

    assert update.number == 12
    assert update.skipped is None
    assert update.drift == (3, -2)
    np.testing.assert_array_equal(update.raw, frame[0])
    assert update.corrected is not None
    assert update.labels is not None
    assert update.labels.shape == SHAPE
    assert update.labels.max() > 0
    assert update.preprocess_ms == pytest.approx(7)
    assert update.segment_ms == pytest.approx(650)
    assert update.latency_ms == pytest.approx(657)
    assert pipeline.buffers[0].frame_index() == 0
    assert pipeline.buffers[0].labels().max() > 0
    assert pipeline.latencies.seconds("preprocess") == pytest.approx((0.007,))
    assert pipeline.latencies.seconds("segment") == pytest.approx((0.65,))
    assert update.overlay_text() == (
        "frame 12\n"
        "drift x=3, y=-2 px\n"
        "latency 657 ms (preprocess 7 ms + segment 650 ms)"
    )


def test_unreliable_drift_skips_frame_and_logs_full_reason(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pipeline = make_pipeline()
    pipeline.step(1, frame_of())

    with caplog.at_level(logging.WARNING, logger="delta_rt.live"):
        update = pipeline.step(2, np.zeros((2, *SHAPE), dtype=np.float32))

    assert update.skipped == "frame 2 skipped: low match score 0.000 (minimum 0.800)"
    assert update.overlay_text() == update.skipped
    assert update.corrected is None
    assert update.labels is None
    assert update.drift is None
    assert update.segment_ms is None
    (message,) = caplog.messages
    assert message.startswith(
        "Frame 2 skipped: low match score 0.000 (minimum 0.800); "
    )
    assert "is at the edge of the search range" in message
    (record,) = caplog.records  # builtin types: safe with any LogRecord factory
    assert isinstance(record.args, tuple)
    assert [type(arg) for arg in record.args] == [int, str]
    # Nothing was buffered or timed for the skipped frame; the next one works.
    assert pipeline.buffers[0].n_frames == 1
    assert len(pipeline.latencies.seconds("segment")) == 1
    next_update = pipeline.step(3, frame_of(1, 0))
    assert next_update.drift == (1, 0)
    assert pipeline.buffers[0].frame_index() == 2


def test_overlay_shows_lag_and_disabled_drift() -> None:
    update = FrameUpdate(
        number=5,
        raw=PHASE,
        corrected=PHASE,
        labels=None,
        drift=None,
        preprocess_ms=6.6,
        segment_ms=640.2,
        lag_s=1.25,
    )

    assert update.overlay_text() == (
        "frame 5\n"
        "drift off\n"
        "latency 647 ms (preprocess 7 ms + segment 640 ms)\n"
        "1.2 s behind acquisition"
    )
    on_time = FrameUpdate(5, PHASE, PHASE, None, None, 6.6, 640.2, lag_s=0.01)
    assert "behind" not in on_time.overlay_text()


def segmented_of(*labels: np.ndarray) -> SegmentedFrame:
    return SegmentedFrame(
        index=0,
        rois=tuple(
            RoiSegmentation(mask=(lab > 0).astype(np.uint8), labels=lab)
            for lab in labels
        ),
    )


def test_compose_labels_offsets_rois_and_clips_to_frame() -> None:
    a = np.array([[1, 0], [0, 2]], dtype=np.uint16)
    b = np.array([[0, 1], [1, 1]], dtype=np.uint16)
    boxes = [
        CroppingBox(xtl=0, ytl=0, xbr=2, ybr=2),
        CroppingBox(xtl=3, ytl=2, xbr=5, ybr=4),  # x=4 is outside a 4-wide frame
    ]

    out = compose_labels((4, 4), boxes, segmented_of(a, b))

    expected = np.zeros((4, 4), dtype=np.uint32)
    expected[0, 0], expected[1, 1] = 1, 2
    expected[3, 3] = 101  # the right column of b is cut off at the frame edge
    np.testing.assert_array_equal(out, expected)


def test_compose_labels_widens_stride_for_many_labels() -> None:
    many = np.arange(150, dtype=np.uint16).reshape(10, 15)
    other = np.ones((2, 2), dtype=np.uint16)
    boxes = [
        CroppingBox(xtl=0, ytl=0, xbr=15, ybr=10),
        CroppingBox(xtl=0, ytl=10, xbr=2, ybr=12),
        CroppingBox(xtl=50, ytl=50, xbr=52, ybr=52),  # entirely outside
    ]

    out = compose_labels((12, 15), boxes, segmented_of(many, other, other))

    assert out[10, 0] == 150 + 1  # stride 150 = largest label + 1
    assert out.max() == 151
    with pytest.raises(ValueError, match="Got 2 boxes for 3 ROIs"):
        compose_labels((12, 15), boxes[:2], segmented_of(many, other, other))


def test_latency_stats() -> None:
    stats = LatencyStats.of([0.001 * v for v in range(1, 101)])

    assert stats.count == 100
    assert stats.mean_ms == pytest.approx(50.5)
    assert stats.p95_ms == pytest.approx(95.05)
    assert str(stats) == "mean 50.5 ms, p95 95.0 ms (n=100)"
    with pytest.raises(ValueError, match="No latencies"):
        LatencyStats.of([])


def test_latency_log_reports_first_frame_apart() -> None:
    log = LatencyLog()
    assert log.report() == "preprocess  no frames\nsegment     no frames"

    log.add("preprocess", 0.010)
    log.add("segment", 2.0)
    assert log.report() == (
        "preprocess  first frame 10 ms\nsegment     first frame 2000 ms"
    )
    for _ in range(3):
        log.add("preprocess", 0.007)
        log.add("segment", 0.650)
    assert log.report() == (
        "preprocess  first frame 10 ms; then mean 7.0 ms, p95 7.0 ms (n=3)\n"
        "segment     first frame 2000 ms; then mean 650.0 ms, p95 650.0 ms (n=3)"
    )
    with pytest.raises(KeyError, match="Unknown stage 'track'"):
        log.add("track", 1.0)


def test_read_frames_one_at_a_time_with_blanks(movie: XPReader) -> None:
    frames = list(read_frames(movie, 1, blank={3}))

    assert [number for number, _ in frames] == [1, 2, 3, 4]
    for number, frame in frames:
        assert frame.shape == (2, *SHAPE)
        assert frame.dtype == np.float32
        assert (frame.max() == 0) == (number == 3)
    assert len(list(read_frames(movie, 1, limit=2))) == 2
    with pytest.raises(ValueError, match=r"Frames \[0, 9\] are not in the movie"):
        next(read_frames(movie, 1, blank={0, 9}))


def test_build_pipeline_from_movie(
    movie: XPReader, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ModelConfig, "model", lambda _self: FakeModel())

    pipeline = build_pipeline(movie, 1, config=CONFIG)
    updates = list(starmap(pipeline.step, read_frames(movie, 1, blank={3})))

    assert pipeline.preprocessor.roi_boxes == (
        CroppingBox(xtl=0, ytl=0, xbr=SHAPE[1], ybr=SHAPE[0]),
    )
    assert [u.drift for u in updates] == [(0, 0), (1, 0), None, (3, 0)]
    assert updates[2].skipped is not None
    assert updates[2].skipped.startswith("frame 3 skipped: low match score")


class FakeTime:
    """Clock and sleep that advance a fake time; work takes `work` seconds."""

    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def run_paced(work: float, n: int, fps: float) -> tuple[list[float], FakeTime]:
    fake = FakeTime()
    lags = []
    for _item, lag in paced(range(n), fps, clock=fake.clock, sleep=fake.sleep):
        lags.append(lag)
        fake.now += work  # processing the item
    return lags, fake


def test_paced_waits_when_ahead_of_schedule() -> None:
    lags, fake = run_paced(work=0.25, n=4, fps=2)

    assert lags == [0, 0, 0, 0]
    assert fake.sleeps == pytest.approx([0.25, 0.25, 0.25])


def test_paced_never_drops_items_when_behind() -> None:
    lags, fake = run_paced(work=0.65, n=4, fps=2)

    assert len(lags) == 4  # every item released
    assert lags == pytest.approx([0, 0.15, 0.30, 0.45])
    assert fake.sleeps == []


@pytest.mark.parametrize("fps", [0, -1, float("inf"), float("nan")])
def test_paced_rejects_invalid_rate(fps: float) -> None:
    items: Iterator[tuple[int, float]] = paced([1], fps)
    with pytest.raises(ValueError, match="fps must be a positive number"):
        next(items)
