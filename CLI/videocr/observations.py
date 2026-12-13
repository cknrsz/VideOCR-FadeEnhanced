"""Optional evidence collected alongside the existing OCR passes."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class FrameObservation:
    gate_passed: bool
    mae: float | None = None
    detection: list[dict[str, Any]] | None = None
    group: int | None = None
    grid: dict[str, Any] | None = None

    @property
    def state(self) -> str:
        if not self.gate_passed:
            return 'below_change_threshold'
        if self.detection is None:
            return 'detection_result_missing'
        return 'detected' if self.detection else 'first_pass_no_boxes'


@dataclass
class RecognitionObservation:
    start: int
    source: int
    members: tuple[int, ...]
    status: str = 'recognition_result_missing'
    boxes: list[Any] | None = None
    boxes_source: str = 'unavailable'
    words: list[dict[str, Any]] = field(default_factory=list)
    filtered_text: str = ''
    filtered_confidence: float | None = None
    review: dict[str, Any] | None = None


@dataclass
class ZoneObservations:
    # A missing entry for a display frame means that frame was not sampled.
    frames: dict[int, FrameObservation] = field(default_factory=dict)
    recognition: dict[int, RecognitionObservation] = field(default_factory=dict)


@dataclass
class PipelineObservations:
    zones: list[ZoneObservations]
    engine: str
    confidence_threshold: float
    display_origin: int = 0
    source_pts: dict[int, int | None] = field(default_factory=dict)
    time_base: str | None = None
    terminal_ms: float | None = None
    range_end_ms: float | None = None
    detection_images: int = 0
    recognition_images: int = 0
    pass_calls: int = 0

    def record_recognition(
        self, zone: int, index: int, raw: list[Any] | None, text: str,
        confidence: float, second_boxes: list[Any] | None, boxes_source: str = 'detector',
    ) -> None:
        event = self.zones[zone].recognition.get(index)
        if event is None or raw is None:
            return

        event.filtered_text = text
        event.filtered_confidence = confidence if text.strip() else None
        event.boxes = second_boxes
        event.boxes_source = boxes_source if second_boxes is not None else 'unavailable'
        for word in raw:
            box = word[0]
            if len(word) < 2:
                event.words.append(dict(box=box, text=None, confidence=None, passed=False, reason='no_recognition'))
                continue
            word_text, score = word[1]
            passed = score >= self.confidence_threshold
            reason = 'below_confidence_threshold' if not passed else ('empty_text' if not word_text.strip() else None)
            event.words.append(dict(box=box, text=word_text, confidence=score if self.engine == 'paddleocr' else None,
                                    passed=passed, reason=reason))

        if text.strip():
            event.status = 'recognized'
        elif any(w['reason'] == 'below_confidence_threshold' for w in event.words):
            event.status = 'low_confidence'
        elif self.engine == 'paddleocr' and second_boxes == []:
            event.status = 'second_pass_no_boxes'
        else:
            event.status = 'recognition_failed'
