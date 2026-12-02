"""OpenCV video reading, frame extraction, and VLM indexing pipeline (Stage 2)."""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Tuple

import cv2

from src.config import DEFAULT_FRAME_INTERVAL_SEC, DEFAULT_VIDEO_LOCATION, FRAMES_DIR
from src.models import FrameRecord
from src.vlm_analyzer import BaseVLMAnalyzer, VLMError


class VideoProcessingError(Exception):
    """Raised when a video file cannot be opened, validated, or decoded."""


@dataclass(frozen=True)
class VideoMetadata:
    video_path: Path
    filename: str
    fps: float
    frame_count: int
    duration_seconds: float
    width: int
    height: int


@dataclass(frozen=True)
class ExtractedFrame:
    frame_id: str
    frame_index: int
    offset_seconds: float
    timestamp: datetime
    image_path: Path
    video_filename: str


@dataclass
class VideoAnalysisSummary:
    video_filename: str
    metadata: VideoMetadata
    output_dir: Path
    total_frames: int
    frames_extracted: int
    frames_analyzed: int
    frames_stored: int
    vlm_provider: str
    vlm_model: str
    vlm_available: bool
    vlm_status: str
    is_mock: bool = False
    errors: List[str] = field(default_factory=list)
    stored_records: List[FrameRecord] = field(default_factory=list)


def _sanitize_stem(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return cleaned or "video"


class VideoProcessor:
    """Extracts frames at configurable intervals from video files using OpenCV."""

    def __init__(self, frames_dir: Path = FRAMES_DIR):
        self.frames_dir = Path(frames_dir)

    @staticmethod
    def _open_capture(video_path: Path) -> cv2.VideoCapture:
        path = Path(video_path)
        if not path.exists():
            raise VideoProcessingError(f"Video file not found: {path}")
        if not path.is_file():
            raise VideoProcessingError(f"Video path is not a file: {path}")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise VideoProcessingError(f"Unable to open video file (invalid or unsupported format): {path}")
        return cap

    @staticmethod
    def _read_metadata(cap: cv2.VideoCapture, path: Path) -> VideoMetadata:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if fps <= 0 or frame_count <= 0:
            raise VideoProcessingError(
                f"Invalid or corrupted video metadata for '{path.name}' "
                f"(fps={fps}, frame_count={frame_count})."
            )
        duration = frame_count / fps
        return VideoMetadata(
            video_path=path,
            filename=path.name,
            fps=fps,
            frame_count=frame_count,
            duration_seconds=duration,
            width=width,
            height=height,
        )

    def get_metadata(self, video_path: Path | str) -> VideoMetadata:
        """Validate a video file and return its FPS, frame count, duration, and resolution."""
        path = Path(video_path)
        cap = self._open_capture(path)
        try:
            meta = self._read_metadata(cap, path)
            ok, first_frame = cap.read()
            if not ok or first_frame is None:
                raise VideoProcessingError(f"Video '{path.name}' contains no readable frames.")
            return meta
        finally:
            cap.release()

    def extract_frames(
        self,
        video_path: Path | str,
        interval_seconds: float = DEFAULT_FRAME_INTERVAL_SEC,
        start_time: Optional[datetime] = None,
        output_dir: Optional[Path | str] = None,
    ) -> Tuple[VideoMetadata, List[ExtractedFrame], Path]:
        """Extract frames every `interval_seconds`, saving JPEGs under `output_dir`.

        Returns (metadata, extracted_frames, run_output_dir).
        """
        if interval_seconds <= 0:
            raise VideoProcessingError(f"Extraction interval must be positive, got {interval_seconds}.")

        path = Path(video_path)
        base_out = Path(output_dir) if output_dir is not None else self.frames_dir
        base_start = (start_time or datetime.now()).replace(microsecond=0)

        cap = self._open_capture(path)
        try:
            meta = self._read_metadata(cap, path)
            ok, first_frame = cap.read()
            if not ok or first_frame is None:
                raise VideoProcessingError(f"Video '{path.name}' is corrupted or has no readable frames.")

            safe_stem = _sanitize_stem(path.stem)
            run_id = uuid.uuid4().hex[:8]
            run_dir = base_out / f"{safe_stem}_{run_id}"
            run_dir.mkdir(parents=True, exist_ok=True)

            step_frames = max(1, int(round(interval_seconds * meta.fps)))
            target_indices = list(range(0, meta.frame_count, step_frames))

            extracted: List[ExtractedFrame] = []
            for idx in target_indices:
                if idx == 0:
                    frame = first_frame
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue

                offset_seconds = idx / meta.fps
                frame_ts = base_start + timedelta(seconds=offset_seconds)
                frame_id = f"VID-{safe_stem[:16]}-{run_id}-{idx:06d}"
                img_path = run_dir / f"{frame_id}.jpg"
                if not cv2.imwrite(str(img_path), frame):
                    raise VideoProcessingError(f"Failed to write extracted frame image to {img_path}")

                extracted.append(
                    ExtractedFrame(
                        frame_id=frame_id,
                        frame_index=idx,
                        offset_seconds=offset_seconds,
                        timestamp=frame_ts,
                        image_path=img_path,
                        video_filename=meta.filename,
                    )
                )

            if not extracted:
                raise VideoProcessingError(f"No frames could be extracted from '{path.name}'.")

            return meta, extracted, run_dir
        finally:
            cap.release()


def process_video(
    video_path: Path | str,
    indexer,
    analyzer: BaseVLMAnalyzer,
    interval_seconds: float = DEFAULT_FRAME_INTERVAL_SEC,
    start_time: Optional[datetime] = None,
    location: str = DEFAULT_VIDEO_LOCATION,
    output_dir: Optional[Path | str] = None,
    processor: Optional[VideoProcessor] = None,
) -> VideoAnalysisSummary:
    """Extract frames from a video, analyze them with a VLM, and store results in SQLite."""
    proc = processor or VideoProcessor(frames_dir=Path(output_dir) if output_dir else FRAMES_DIR)
    meta, extracted, run_dir = proc.extract_frames(
        video_path=video_path,
        interval_seconds=interval_seconds,
        start_time=start_time,
        output_dir=output_dir,
    )

    available, status_msg = analyzer.is_available()
    is_mock = analyzer.provider_name == "mock"
    errors: List[str] = []

    if not available:
        errors.append(status_msg)
        return VideoAnalysisSummary(
            video_filename=meta.filename,
            metadata=meta,
            output_dir=run_dir,
            total_frames=meta.frame_count,
            frames_extracted=len(extracted),
            frames_analyzed=0,
            frames_stored=0,
            vlm_provider=analyzer.provider_name,
            vlm_model=analyzer.model_name,
            vlm_available=False,
            vlm_status=status_msg,
            is_mock=is_mock,
            errors=errors,
        )

    records: List[FrameRecord] = []
    for ef in extracted:
        try:
            result = analyzer.analyze_image(ef.image_path)
            records.append(
                FrameRecord(
                    frame_id=ef.frame_id,
                    timestamp=ef.timestamp,
                    location=location,
                    description=result.description,
                    objects=tuple(result.objects),
                    telemetry_id=None,
                    source_type=result.source_type,
                    frame_path=str(ef.image_path),
                    video_file=ef.video_filename,
                )
            )
        except VLMError as exc:
            errors.append(f"{ef.frame_id}: {exc}")

    stored_count = 0
    if records:
        counts = indexer.load_records(telemetry=(), frames=records, events=())
        stored_count = counts["frames"]

    return VideoAnalysisSummary(
        video_filename=meta.filename,
        metadata=meta,
        output_dir=run_dir,
        total_frames=meta.frame_count,
        frames_extracted=len(extracted),
        frames_analyzed=len(records),
        frames_stored=stored_count,
        vlm_provider=analyzer.provider_name,
        vlm_model=analyzer.model_name,
        vlm_available=True,
        vlm_status=status_msg,
        is_mock=is_mock,
        errors=errors,
        stored_records=records,
    )
