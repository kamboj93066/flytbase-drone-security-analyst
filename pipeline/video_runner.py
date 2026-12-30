"""Real .mp4 video runner using OpenCV timestamp-seeking through Tier 1 -> Tier 2 -> Tier 3."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from pipeline.storage import SecurityStore, compute_frame_hash
from pipeline.tier1_vision import Detection, MotionGate, TelemetrySample, Tier1VisionPipeline, YOLODetector
from pipeline.tier2_vlm import GeminiVLMClient
from pipeline.tier3_agent import MissionBrief, Tier3AnalystAgent

DEFAULT_SAMPLE_CLIP = Path("data/clips/sample_patrol.mp4")
DEFAULT_THUMB_DIR = Path("data/thumbnails")

_ZONE_COORDS: dict[str, tuple[float, float, float]] = {
    "main_gate": (37.7749, -122.4194, 21.0),
    "north_perimeter": (37.7758, -122.4191, 28.0),
    "warehouse_east": (37.7752, -122.4180, 30.0),
    "loading_dock": (37.7744, -122.4183, 24.0),
    "parking_lot": (37.7743, -122.4198, 25.0),
}
VIDEO_ZONE_OPTIONS = list(_ZONE_COORDS.keys())


@dataclass(slots=True)
class VideoRunSummary:
    """Summary returned after processing an .mp4 clip through the 3-tier cascade."""

    video_path: str
    duration_s: float
    sample_fps: float
    frames_processed: int
    tier1_skipped: int
    tier1_clear: int
    tier2_escalations: int
    tier2_cache_hits: int
    alerts_created: int
    critical_alerts: int
    hitl_pending: int
    thumbnails_saved: int
    wall_time_s: float
    repeat_visitors: list[str]
    mission_brief: MissionBrief


def ensure_bundled_sample_clip(path: str | Path = DEFAULT_SAMPLE_CLIP) -> Path:
    """Create a realistic short synthetic drone patrol .mp4 if none exists yet."""
    out = Path(path)
    if out.exists() and out.stat().st_size > 10_000:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)

    width, height, fps, duration_s = 640, 360, 10, 12
    total_frames = fps * duration_s
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open OpenCV VideoWriter for {out}")

    for i in range(total_frames):
        t = i / fps
        # Aerial tarmac & perimeter base scene
        frame = np.full((height, width, 3), (48, 52, 56), dtype=np.uint8)
        # Roadway & gate stripes
        cv2.rectangle(frame, (0, 130), (width, 270), (62, 65, 70), -1)
        for x in range(0, width, 60):
            cv2.rectangle(frame, (x, 198), (x + 30, 204), (185, 190, 195), -1)
        # Grass verge & fence line
        cv2.rectangle(frame, (0, 0), (width, 130), (42, 64, 46), -1)
        cv2.line(frame, (0, 130), (width, 130), (130, 135, 140), 2)
        cv2.putText(
            frame,
            f"DRONE FEED | t={t:04.1f}s | 1080p->360p",
            (14, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 230, 235),
            1,
            cv2.LINE_AA,
        )

        # Segment 1 (1.5s - 5.0s): moving blue pickup truck across main_gate
        if 1.5 <= t <= 5.0:
            x = int(40 + (t - 1.5) / 3.5 * 430)
            cv2.rectangle(frame, (x, 152), (x + 125, 204), (195, 95, 25), -1)  # BGR blue truck
            cv2.rectangle(frame, (x + 68, 158), (x + 115, 198), (150, 75, 20), -1)  # cab
            cv2.rectangle(frame, (x + 8, 159), (x + 62, 197), (120, 62, 18), -1)  # bed
            cv2.circle(frame, (x + 25, 205), 11, (22, 22, 22), -1)
            cv2.circle(frame, (x + 98, 205), 11, (22, 22, 22), -1)
            cv2.putText(frame, "BLUE FORD F150", (x, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 255), 1)

        # Segment 2 (6.0s - 9.0s): drifting smoke plume over loading_dock
        if 6.0 <= t <= 9.0:
            drift = int((t - 6.0) * 35)
            for k in range(4):
                cx = 360 + drift + k * 24
                cy = 185 - k * 14
                radius = 28 + k * 9
                cv2.circle(frame, (cx, cy), radius, (150 + k * 10, 152 + k * 10, 155 + k * 10), -1)

        # Segment 3 (9.5s - 12.0s): person figure walking near gate
        if 9.5 <= t <= 12.0:
            px = int(190 + (t - 9.5) * 18)
            cv2.circle(frame, (px, 215), 8, (210, 185, 165), -1)
            cv2.rectangle(frame, (px - 8, 223), (px + 8, 258), (45, 55, 85), -1)

        writer.write(frame)

    writer.release()
    return out


def _hud_status_label(status: str, *, zero_yolo_anomaly: bool = False, needs_vlm: bool = False) -> tuple[str, tuple[int, int, int]]:
    """Map pipeline status to compact HUD label and BGR color."""
    if status == "alert":
        return "CRITICAL ALERT", (0, 0, 235)
    if zero_yolo_anomaly or status == "anomaly":
        return "ZERO-YOLO ANOMALY", (0, 140, 255)
    if needs_vlm or status in ("escalated", "uncertain"):
        return "VLM ESCALATED", (0, 200, 255)
    if status == "clear":
        return "YOLO", (60, 220, 80)
    return "SKIPPED", (180, 185, 195)


def render_annotated_frame(
    frame: np.ndarray,
    *,
    telemetry: TelemetrySample,
    detections: list[Detection],
    status_label: str,
    status_color: tuple[int, int, int],
) -> np.ndarray:
    """Render YOLO bounding boxes (green >=0.60, amber 0.30-0.60) and top telemetry HUD."""
    canvas = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        is_uncertain = det.uncertain or det.confidence < 0.60
        color = (0, 195, 255) if is_uncertain else (60, 220, 80)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        tag = f"{det.label} {det.confidence:.2f}"
        if det.track_id is not None:
            tag += f" #{det.track_id}"
        if det.dwell_seconds > 0:
            tag += f" {det.dwell_seconds:.0f}s"
        if is_uncertain:
            tag += " HITL"
        cv2.rectangle(canvas, (x1, max(0, y1 - 20)), (x1 + len(tag) * 7 + 8, y1), color, -1)
        cv2.putText(
            canvas,
            tag,
            (x1 + 4, max(13, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    # Compact top telemetry HUD bar
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (canvas.shape[1], 30), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)
    bat_str = f"{telemetry.battery_pct:.0f}%" if telemetry.battery_pct is not None else "—"
    hud_text = (
        f"{telemetry.timestamp[11:19]} | {telemetry.zone} | "
        f"{telemetry.altitude_m:.1f}m | BAT {bat_str} | {status_label}"
    )
    cv2.putText(canvas, hud_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_color, 1, cv2.LINE_AA)
    return canvas


def encode_frame_jpeg(
    frame: np.ndarray,
    *,
    max_width: int = 640,
    quality: int = 70,
) -> bytes:
    """Resize frame to max_width and encode as compact JPEG bytes."""
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        resized = cv2.resize(frame, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        resized = frame
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("Failed to JPEG-encode annotated preview frame.")
    return buf.tobytes()


def annotate_frame_thumbnail(
    frame: np.ndarray,
    *,
    telemetry: TelemetrySample,
    detections: list[Detection],
    status: str,
    motion_score: float,
    output_path: Path,
    zero_yolo_anomaly: bool = False,
    needs_vlm: bool = False,
) -> tuple[Path, bytes]:
    """Save annotated keyframe thumbnail and return (path, compact 640px JPEG preview bytes)."""
    del motion_score  # Reserved for compatibility; HUD stays compact per spec
    status_label, status_color = _hud_status_label(
        status,
        zero_yolo_anomaly=zero_yolo_anomaly,
        needs_vlm=needs_vlm,
    )
    canvas = render_annotated_frame(
        frame,
        telemetry=telemetry,
        detections=detections,
        status_label=status_label,
        status_color=status_color,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    preview_jpeg = encode_frame_jpeg(canvas, max_width=640, quality=70)
    return output_path, preview_jpeg


def stitch_temporal_strip(
    frames_with_labels: Sequence[tuple[np.ndarray, str]],
    *,
    tile_width: int = 320,
    tile_height: int = 180,
) -> np.ndarray:
    """Stitch 1-3 frames horizontally (T-prev | T-now | T-next) with timestamp labels."""
    tiles: list[np.ndarray] = []
    divider = np.full((tile_height, 3, 3), (38, 189, 248), dtype=np.uint8)
    for idx, (img, label) in enumerate(frames_with_labels):
        resized = cv2.resize(img, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
        overlay = resized.copy()
        cv2.rectangle(overlay, (0, 0), (tile_width, 24), (15, 20, 26), -1)
        cv2.addWeighted(overlay, 0.78, resized, 0.22, 0, resized)
        cv2.putText(
            resized,
            label,
            (8, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (235, 245, 255),
            1,
            cv2.LINE_AA,
        )
        if idx > 0:
            tiles.append(divider)
        tiles.append(resized)
    return cv2.hconcat(tiles) if len(tiles) > 1 else tiles[0]


def _format_tracker_context(
    *,
    strip_labels: Sequence[str],
    prev_zone: str | None,
    curr_zone: str,
    detections: Sequence[Detection],
) -> str:
    """Compact tracker summary passed alongside the temporal strip into Tier 2 VLM."""
    track_bits = [
        f"#{d.track_id if d.track_id is not None else '?'} {d.label} "
        f"dwell={d.dwell_seconds:.1f}s conf={d.confidence:.2f}"
        for d in detections
    ]
    tracks_str = ", ".join(track_bits) if track_bits else "none (0 YOLO detections)"
    prev_str = prev_zone or "start"
    return f"Strip=[{' | '.join(strip_labels)}] | PrevZone={prev_str} -> CurrZone={curr_zone} | Tracks=[{tracks_str}]"


def extract_padded_crop(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float],
    *,
    pad_ratio: float = 0.45,
    min_size: int = 224,
) -> np.ndarray:
    """Return a padded zoomed crop around a bounding box for fine-grained VLM inspection."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad_x = bw * pad_ratio
    pad_y = bh * pad_ratio
    cx1 = max(0, int(x1 - pad_x))
    cy1 = max(0, int(y1 - pad_y))
    cx2 = min(w, int(x2 + pad_x))
    cy2 = min(h, int(y2 + pad_y))
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return frame.copy()
    ch, cw = crop.shape[:2]
    if max(ch, cw) < min_size:
        scale = min_size / float(max(ch, cw))
        crop = cv2.resize(
            crop,
            (max(1, int(cw * scale)), max(1, int(ch * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
    return crop


def _maybe_detail_crop(
    frame: np.ndarray,
    detections: Sequence[Detection],
    *,
    small_area_ratio: float = 0.12,
) -> np.ndarray | None:
    """Build a padded zoomed crop when the primary tracked object occupies a small area."""
    if not detections:
        return None
    h, w = frame.shape[:2]
    frame_area = float(max(1, h * w))
    # Prioritize vehicle/cyclist/person detections with highest confidence
    primary = max(detections, key=lambda d: d.confidence)
    x1, y1, x2, y2 = primary.bbox
    bbox_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if (bbox_area / frame_area) <= small_area_ratio:
        return extract_padded_crop(frame, primary.bbox)
    return None


def _motion_fallback_description(frame: np.ndarray, motion_score: float, zone: str, ts: str) -> str:
    """Best-effort scene descriptor for offline mock VLM when running real OpenCV frames."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Detect blue-ish vehicle region or gray smoke region heuristically for offline mock demos
    blue_mask = cv2.inRange(hsv, (95, 80, 60), (130, 255, 255))
    blue_ratio = float(np.count_nonzero(blue_mask)) / float(blue_mask.size)
    gray_mask = cv2.inRange(hsv, (0, 0, 120), (180, 35, 220))
    gray_ratio = float(np.count_nonzero(gray_mask)) / float(gray_mask.size)

    if gray_ratio > 0.04 and motion_score >= 0.04:
        return f"Drifting gray smoke plume observed near {zone} at {ts}."
    if blue_ratio > 0.012:
        return f"Blue Ford F150 pickup truck entering {zone} at {ts}."
    return f"Active motion detected at {zone} (score={motion_score:.3f}) at {ts}."


def process_video_clip(
    video_path: str | Path,
    *,
    db_path: str | Path = "data/security_analyst.db",
    store: SecurityStore | None = None,
    thumb_dir: str | Path = DEFAULT_THUMB_DIR,
    zone: str = "main_gate",
    sample_fps: float | None = None,
    motion_threshold: float = 0.003,
    base_date: str = "2026-12-30",
    start_time_str: str = "08:15:00",
    use_yolo: bool = True,
    use_mock_vlm: bool | None = None,
    bypass_cache: bool = False,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> VideoRunSummary:
    """Process an .mp4 clip with OpenCV timestamp-seeking through Tier 1 -> Tier 2 -> Tier 3."""
    t_start = time.perf_counter()
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 10.0)
    frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    duration_s = (frame_count / fps) if (fps > 0 and frame_count > 0) else 0.0
    if sample_fps is None:
        # Default to 1.0 FPS for short clips (<30s) so moving bikes/vehicles stay close & sharp
        sample_fps = 1.0 if (0.0 < duration_s < 30.0) else 0.5
    sample_fps = max(0.1, float(sample_fps))
    step_ms = 1000.0 / sample_fps
    base_lat, base_lon, base_alt = _ZONE_COORDS.get(zone, _ZONE_COORDS["main_gate"])
    stream_motion_key = f"video:{path.name}"

    owns_store = store is None
    active_store = store or SecurityStore(db_path)

    # Graceful detector wrapper if YOLO weights are unavailable offline
    detector = (
        YOLODetector(conf_threshold=0.30, uncertain_max=0.60, imgsz=960)
        if use_yolo
        else YOLODetector(custom_detector=lambda _f: [])
    )
    if use_yolo:
        orig_detect = detector.detect

        def _safe_detect(img: np.ndarray) -> list[Detection]:
            try:
                return orig_detect(img)
            except Exception:
                return []

        detector.detect = _safe_detect  # type: ignore[method-assign]

    motion_gate = MotionGate(motion_threshold=motion_threshold, min_contour_area=300.0)
    tier1 = Tier1VisionPipeline(motion_gate=motion_gate, detector=detector, yolo_heartbeat_interval=5)
    tier2 = GeminiVLMClient(store=active_store, use_mock=use_mock_vlm, thinking_level="low")
    tier3 = Tier3AnalystAgent(active_store, thinking_level="medium")

    run_thumb_dir = Path(thumb_dir) / f"{path.stem}_{int(time.time())}"
    run_thumb_dir.mkdir(parents=True, exist_ok=True)
    anchor_dt = datetime.fromisoformat(f"{base_date}T{start_time_str}")

    tier1_skipped = 0
    tier1_clear = 0
    yolo_active = 0
    tier2_escalations = 0
    alerts_emitted = 0
    thumbnails_saved = 0
    frames_processed = 0
    prev_zone: str | None = None
    prev_item: tuple[np.ndarray, str] | None = None
    estimated_total = max(1, int(duration_s * sample_fps) + 1) if duration_s > 0 else 1

    def _emit(
        stage: str,
        frame_num: int,
        ts: str,
        zone: str,
        message: str,
        **extra: Any,
    ) -> None:
        if on_event is None:
            return
        on_event(
            {
                "stage": stage,
                "index": frame_num,
                "total": max(estimated_total, frame_num),
                "timestamp": ts,
                "zone": zone,
                "message": message,
                "counters": {
                    "skipped": tier1_skipped,
                    "yolo_active": yolo_active,
                    "vlm_calls": tier2_escalations,
                    "alerts": alerts_emitted,
                },
                **extra,
            }
        )

    # Pre-sample with a 1-frame lookahead buffer so Tier 2 receives T-prev | T-now | T-next
    def _read_next(seek_ms: float) -> tuple[np.ndarray, float] | None:
        if max_ms > 0 and seek_ms > max_ms:
            return None
        cap.set(cv2.CAP_PROP_POS_MSEC, seek_ms)
        ok, img = cap.read()
        if not ok or img is None:
            return None
        return img, seek_ms

    try:
        current_ms = 0.0
        max_ms = max(duration_s * 1000.0, 0.0)
        idx = 0
        curr_sample = _read_next(current_ms)
        next_sample = _read_next(current_ms + step_ms) if curr_sample is not None else None

        while curr_sample is not None:
            frame, curr_ms = curr_sample
            elapsed_s = curr_ms / 1000.0
            ts = (anchor_dt + timedelta(seconds=elapsed_s)).isoformat(timespec="seconds")
            telemetry = TelemetrySample(
                timestamp=ts,
                zone=zone,
                altitude_m=round(base_alt + 1.2 * math.sin(idx * 0.6), 2),
                gps_lat=round(base_lat + 0.00008 * math.sin(idx * 0.4), 6),
                gps_lon=round(base_lon + 0.00008 * math.cos(idx * 0.4), 6),
                battery_pct=round(max(20.0, 96.0 - idx * 0.4), 1),
                heading_deg=round((idx * 15.0) % 360.0, 1),
            )

            f_hash = compute_frame_hash(frame)
            t1 = tier1.process_frame(
                frame,
                telemetry,
                frame_hash=f_hash,
                motion_key=stream_motion_key,
            )
            frames_processed += 1

            # Save annotated thumbnail + compact JPEG preview for live UI streaming
            thumb_path = run_thumb_dir / f"frame_{idx:04d}_{int(curr_ms)}ms.jpg"
            _, preview_jpeg = annotate_frame_thumbnail(
                frame,
                telemetry=telemetry,
                detections=t1.detections,
                status=t1.tier1_status,
                motion_score=t1.motion_score,
                output_path=thumb_path,
                zero_yolo_anomaly=t1.zero_yolo_anomaly,
                needs_vlm=t1.needs_vlm,
            )
            thumbnails_saved += 1

            desc = _motion_fallback_description(frame, t1.motion_score, zone, ts) if tier2.mock_mode else f"Video frame at {elapsed_s:.1f}s ({zone})."
            frame_id = active_store.save_frame(
                frame_hash=t1.frame_hash,
                captured_at=ts,
                zone=zone,
                altitude_m=telemetry.altitude_m,
                gps_lat=telemetry.gps_lat,
                gps_lon=telemetry.gps_lon,
                motion_score=t1.motion_score,
                blur_score=t1.blur_score,
                image_path=str(thumb_path),
                description=desc,
                tier1_status=t1.tier1_status,
            )
            active_store.log_telemetry(
                frame_id=frame_id,
                timestamp=ts,
                zone=zone,
                altitude_m=telemetry.altitude_m,
                gps_lat=telemetry.gps_lat,
                gps_lon=telemetry.gps_lon,
                battery_pct=telemetry.battery_pct,
                heading_deg=telemetry.heading_deg,
            )

            if t1.tier1_status == "skipped":
                tier1_skipped += 1
                _emit(
                    "tier1_skip",
                    frames_processed,
                    ts,
                    zone,
                    f"[T1 SKIP] {ts[11:19]} | {zone:<13} | motion={t1.motion_score:.4f}",
                    motion_score=t1.motion_score,
                    frame_jpeg=preview_jpeg,
                )
            elif t1.tier1_status == "clear":
                tier1_clear += 1
                active_store.log_event(
                    frame_id=frame_id,
                    timestamp=ts,
                    zone=zone,
                    tier="tier1",
                    event_type="detection",
                    summary=f"Detected {', '.join(d.label for d in t1.detections)} at {zone}.",
                    objects=[d.to_dict() for d in t1.detections],
                    confidence=max((d.confidence for d in t1.detections), default=None),
                    metadata={"motion_score": t1.motion_score, "video_sec": round(elapsed_s, 2)},
                )

            if t1.detections:
                yolo_active += 1
                det_str = ", ".join(
                    f"{d.label}({d.confidence:.2f}"
                    f"{f', dwell={d.dwell_seconds:.0f}s' if d.dwell_seconds > 0 else ''}"
                    f"{', UNCERTAIN' if d.uncertain else ''})"
                    for d in t1.detections
                )
                _emit(
                    "tier1_yolo",
                    frames_processed,
                    ts,
                    zone,
                    f"[T1 YOLO] {ts[11:19]} | {zone:<13} | {det_str}",
                    objects=[d.label for d in t1.detections],
                    frame_jpeg=preview_jpeg,
                )

            # Tier 1 alerts with superseding handle for closed_vocab_anomaly
            tier1_anomaly_alert_id: int | None = None
            tier1_anomaly_meta: dict[str, Any] = {}
            for rule_alert in t1.triggered_alerts:
                ev_id = active_store.log_event(
                    frame_id=frame_id,
                    timestamp=rule_alert.timestamp,
                    zone=rule_alert.zone,
                    tier="tier1",
                    event_type=rule_alert.alert_type,
                    summary=rule_alert.description,
                    objects=[d.to_dict() for d in t1.detections],
                    confidence=rule_alert.metadata.get("confidence"),
                    metadata={**rule_alert.metadata, "rule_id": rule_alert.rule_id},
                )
                al_id = active_store.create_alert(
                    frame_id=frame_id,
                    event_id=ev_id,
                    timestamp=rule_alert.timestamp,
                    zone=rule_alert.zone,
                    severity=rule_alert.severity,
                    alert_type=rule_alert.alert_type,
                    title=rule_alert.title,
                    description=rule_alert.description,
                    hitl_required=rule_alert.hitl_required,
                    recommended_action=rule_alert.recommended_action,
                    rule_id=rule_alert.rule_id,
                    metadata=rule_alert.metadata,
                )
                alerts_emitted += 1
                if rule_alert.alert_type == "closed_vocab_anomaly":
                    tier1_anomaly_alert_id = al_id
                    tier1_anomaly_meta = {
                        "tier1_rule_id": rule_alert.rule_id,
                        "tier1_alert_type": rule_alert.alert_type,
                    }
                    _emit(
                        "tier1_anomaly",
                        frames_processed,
                        rule_alert.timestamp,
                        rule_alert.zone,
                        f"[T1 ANOM] {rule_alert.timestamp[11:19]} | {rule_alert.zone:<13} | "
                        f"0-YOLO motion={t1.motion_score:.3f} -> VLM fallback",
                        motion_score=t1.motion_score,
                        frame_jpeg=preview_jpeg,
                    )
                else:
                    _emit(
                        "tier1_alert",
                        frames_processed,
                        rule_alert.timestamp,
                        rule_alert.zone,
                        f"[T1 ALERT] {rule_alert.timestamp[11:19]} | {rule_alert.zone:<13} | "
                        f"{rule_alert.severity} {rule_alert.title}",
                        frame_jpeg=preview_jpeg,
                    )

            if t1.needs_vlm:
                tier2_escalations += 1

                # Build compact horizontal temporal strip: T-prev | T-now | T-next
                strip_items: list[tuple[np.ndarray, str]] = []
                if prev_item is not None:
                    strip_items.append((prev_item[0], f"T-prev {prev_item[1]}"))
                strip_items.append((frame, f"T-now {ts[11:19]}"))
                if next_sample is not None:
                    next_ts = (anchor_dt + timedelta(seconds=next_sample[1] / 1000.0)).isoformat(timespec="seconds")
                    strip_items.append((next_sample[0], f"T-next {next_ts[11:19]}"))

                temporal_strip = stitch_temporal_strip(strip_items)
                detail_crop = _maybe_detail_crop(frame, t1.detections)
                strip_labels = [lbl for _, lbl in strip_items]
                temporal_context = _format_tracker_context(
                    strip_labels=strip_labels,
                    prev_zone=prev_zone,
                    curr_zone=zone,
                    detections=t1.detections,
                )
                if detail_crop is not None:
                    temporal_context += " | DetailCrop=attached"

                def _forward_t2(sub_evt: dict[str, Any]) -> None:
                    _emit(
                        sub_evt.get("stage", "tier2_vlm"),
                        frames_processed,
                        ts,
                        zone,
                        sub_evt.get("message", ""),
                        frame_jpeg=preview_jpeg,
                        **{k: v for k, v in sub_evt.items() if k not in {"stage", "timestamp", "zone", "message"}},
                    )

                vlm_res = tier2.analyze_frame_with_meta(
                    frame=temporal_strip,
                    detail_crop=detail_crop,
                    frame_hash=t1.frame_hash,
                    frame_description=desc,
                    zone=zone,
                    timestamp=ts,
                    escalation_reasons=t1.escalation_reasons,
                    tier1_detections=t1.detections,
                    temporal_context=temporal_context,
                    bypass_cache=bypass_cache,
                    on_event=_forward_t2 if on_event is not None else None,
                )
                vlm_ms = vlm_res.latency_ms
                vlm_mode = (
                    "fallback"
                    if vlm_res.used_fallback
                    else ("cache" if vlm_res.cache_hit else ("mock" if vlm_res.is_mock else "live"))
                )
                analysis = vlm_res.analysis
                _emit(
                    "tier2_vlm",
                    frames_processed,
                    ts,
                    zone,
                    f"[T2 VLM ] {ts[11:19]} | {zone:<13} | "
                    f"mode={vlm_mode} strip={len(strip_items)}f thinking={tier2.thinking_level} {vlm_ms:.1f}ms | "
                    f"{analysis.anomaly_type or analysis.activity[:34]} (conf={analysis.confidence:.2f})",
                    vlm_mode=vlm_mode,
                    latency_ms=vlm_ms,
                    thinking_level=tier2.thinking_level,
                    strip_frames=len(strip_items),
                    motion_intent=analysis.motion_intent,
                    frame_jpeg=preview_jpeg,
                )
                vlm_ev_id = active_store.log_event(
                    frame_id=frame_id,
                    timestamp=ts,
                    zone=zone,
                    tier="tier2",
                    event_type=analysis.anomaly_type or "vlm_analysis",
                    summary=analysis.frame_summary,
                    objects=[o.model_dump() for o in analysis.objects],
                    confidence=analysis.confidence,
                    metadata={
                        "activity": analysis.activity,
                        "motion_intent": analysis.motion_intent,
                        "temporal_note": analysis.motion_intent,
                        "temporal_context": temporal_context,
                        "strip_frames": len(strip_items),
                        "escalation_reasons": t1.escalation_reasons,
                        "hitl_required": analysis.hitl_required,
                        "cache_hit": vlm_res.cache_hit,
                        "is_mock": vlm_res.is_mock,
                        "latency_ms": vlm_ms,
                        "thinking_level": tier2.thinking_level,
                        "video_sec": round(elapsed_s, 2),
                    },
                )
                for obj in analysis.objects:
                    ident = obj.entity_identity()
                    if ident is not None:
                        ek, dn = ident
                        active_store.record_entity(
                            timestamp=ts,
                            zone=zone,
                            entity_key=ek,
                            label=obj.label,
                            display_name=dn,
                            color=obj.color,
                            make=obj.make,
                            model=obj.model,
                            frame_id=frame_id,
                            confidence=obj.confidence,
                            attributes=obj.attributes,
                        )

                if tier1_anomaly_alert_id is not None:
                    confirmed_type = analysis.anomaly_type or "closed_vocab_anomaly"
                    severity = "HIGH" if confirmed_type in ("smoke", "fire") else "MEDIUM"
                    active_store.update_alert(
                        tier1_anomaly_alert_id,
                        severity=severity,
                        alert_type=confirmed_type,
                        title=f"{confirmed_type.replace('_', ' ').title()} at {zone}",
                        description=analysis.hitl_reason or analysis.frame_summary,
                        hitl_required=analysis.hitl_required or True,
                        recommended_action=analysis.recommended_action,
                        rule_id="TIER2_CONFIRMED_ANOMALY",
                        event_id=vlm_ev_id,
                        metadata={
                            **tier1_anomaly_meta,
                            "escalated_from": "tier1_closed_vocab_anomaly",
                            "confidence": analysis.confidence,
                            "escalation_reasons": t1.escalation_reasons,
                        },
                    )
                    _emit(
                        "tier3_merge",
                        frames_processed,
                        ts,
                        zone,
                        f"[T3 MRGE] {ts[11:19]} | {zone:<13} | "
                        f"superseded tier1_closed_vocab_anomaly -> {severity} {confirmed_type} (no dup)",
                    )
                elif analysis.hitl_required and not any(a.severity == "CRITICAL" for a in t1.triggered_alerts):
                    severity = "HIGH" if analysis.anomaly_type in ("smoke", "fire") else "MEDIUM"
                    active_store.create_alert(
                        frame_id=frame_id,
                        event_id=vlm_ev_id,
                        timestamp=ts,
                        zone=zone,
                        severity=severity,
                        alert_type=analysis.anomaly_type or "hitl_review",
                        title=(
                            f"{analysis.anomaly_type.replace('_', ' ').title()} at {zone}"
                            if analysis.anomaly_type
                            else f"HITL review at {zone}"
                        ),
                        description=analysis.hitl_reason or analysis.frame_summary,
                        hitl_required=True,
                        recommended_action=analysis.recommended_action,
                        rule_id="TIER2_VLM_HITL",
                        metadata={
                            "confidence": analysis.confidence,
                            "escalation_reasons": t1.escalation_reasons,
                        },
                    )
                    alerts_emitted += 1
                    _emit(
                        "tier1_alert",
                        frames_processed,
                        ts,
                        zone,
                        f"[T2 HITL ] {ts[11:19]} | {zone:<13} | {severity} queued for human review",
                    )

            # Advance rolling temporal buffer (T-prev, T-now, T-next)
            prev_item = (frame, ts[11:19])
            prev_zone = zone
            idx += 1
            curr_sample = next_sample
            next_sample = _read_next(curr_sample[1] + step_ms) if curr_sample is not None else None
    finally:
        cap.release()

    repeat_findings = tier3.sync_repeat_visitor_insights(event_date=base_date)
    for rf in repeat_findings:
        alerts_emitted += 1
        _emit(
            "tier3_repeat",
            frames_processed,
            rf.timestamps[-1] if rf.timestamps else f"{base_date}T23:59:00",
            rf.zones[-1] if rf.zones else "unknown",
            f"[T3 REPT] {rf.summary}",
        )
    brief = tier3.generate_mission_brief(event_date=base_date)
    stats = active_store.get_stats()
    wall_time_s = round(time.perf_counter() - t_start, 3)

    summary = VideoRunSummary(
        video_path=str(path),
        duration_s=round(duration_s, 2),
        sample_fps=sample_fps,
        frames_processed=frames_processed,
        tier1_skipped=tier1_skipped,
        tier1_clear=tier1_clear,
        tier2_escalations=tier2_escalations,
        tier2_cache_hits=tier2.cache_hits,
        alerts_created=stats["alerts"],
        critical_alerts=stats["critical_alerts"],
        hitl_pending=stats["hitl_pending"],
        thumbnails_saved=thumbnails_saved,
        wall_time_s=wall_time_s,
        repeat_visitors=[r.summary for r in repeat_findings],
        mission_brief=brief,
    )

    if owns_store:
        active_store.close()
    return summary
