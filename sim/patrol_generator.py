"""Fast-forward 24-hour simulated drone patrol generator and cascade runner.

Generates 1,440 ticks (1 per minute from 00:00 to 23:59) with injected ground-truth incidents:
1. Midnight loitering at main_gate (00:00-00:01, dwell > 15s -> CRITICAL alert)
2. Blurry low-confidence frame (02:15, YOLO conf 0.42 in 0.30-0.60 -> VLM + HITL)
3. Zero-YOLO smoke anomaly (04:30, high motion + 0 YOLO detections -> VLM fallback)
4. Repeat Blue Ford F150 sightings (08:15 & 14:30 at main_gate -> Tier 3 repeat visitor)
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from pipeline.storage import SecurityStore, compute_frame_hash
from pipeline.tier1_vision import Detection, MotionGate, TelemetrySample, Tier1VisionPipeline
from pipeline.tier2_vlm import GeminiVLMClient
from pipeline.tier3_agent import MissionBrief, Tier3AnalystAgent

PATROL_ZONES: list[tuple[str, float, float, float]] = [
    ("main_gate", 37.7749, -122.4194, 20.0),
    ("north_perimeter", 37.7758, -122.4191, 28.0),
    ("warehouse_east", 37.7752, -122.4180, 30.0),
    ("loading_dock", 37.7744, -122.4183, 24.0),
    ("parking_lot", 37.7743, -122.4198, 26.0),
]


@dataclass(slots=True)
class PatrolTick:
    """Single simulated minute tick of telemetry, frame descriptor, and Tier 1 inputs."""

    tick_index: int
    telemetry: TelemetrySample
    frame_hash: str
    frame_description: str
    motion_score: float
    blur_score: float
    detections: list[Detection] = field(default_factory=list)
    incident_tag: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tick_index": self.tick_index,
            "timestamp": self.telemetry.timestamp,
            "zone": self.telemetry.zone,
            "altitude_m": self.telemetry.altitude_m,
            "gps_lat": self.telemetry.gps_lat,
            "gps_lon": self.telemetry.gps_lon,
            "battery_pct": self.telemetry.battery_pct,
            "heading_deg": self.telemetry.heading_deg,
            "frame_hash": self.frame_hash,
            "frame_description": self.frame_description,
            "motion_score": self.motion_score,
            "blur_score": self.blur_score,
            "detections": [d.to_dict() for d in self.detections],
            "incident_tag": self.incident_tag,
        }


@dataclass(slots=True)
class SimulationSummary:
    """Aggregate metrics produced by running the 24-hour simulation through the 3-tier pipeline."""

    base_date: str
    total_ticks: int
    tier1_skipped: int
    tier1_clear: int
    tier2_escalations: int
    tier2_cache_hits: int
    alerts_created: int
    critical_alerts: int
    hitl_pending: int
    zero_yolo_anomalies: int
    repeat_visitors: list[str]
    mission_brief: MissionBrief


def generate_patrol_dataset(base_date: str = "2026-12-30") -> list[PatrolTick]:
    """Generate exactly 1,440 1-minute patrol ticks with injected ground-truth incidents."""
    start = datetime.fromisoformat(f"{base_date}T00:00:00")
    ticks: list[PatrolTick] = []

    for i in range(1440):
        dt = start + timedelta(minutes=i)
        ts = dt.isoformat()
        hhmm = dt.strftime("%H:%M")

        zone_idx = (i // 5) % len(PATROL_ZONES)
        zone, base_lat, base_lon, base_alt = PATROL_ZONES[zone_idx]

        # Smooth deterministic GPS jitter & battery drain across patrol cycles
        angle = (i % 60) * (2.0 * math.pi / 60.0)
        gps_lat = round(base_lat + 0.00012 * math.sin(angle), 6)
        gps_lon = round(base_lon + 0.00012 * math.cos(angle), 6)
        alt_m = round(base_alt + 1.5 * math.sin(i / 12.0), 2)
        heading_deg = round((i * 6.0) % 360.0, 1)
        battery_pct = round(100.0 - ((i % 45) * 1.4), 1)

        # Default quiet patrol frame
        motion_score = round(0.002 + (0.003 * abs(math.sin(i * 0.7))), 4)
        blur_score = round(160.0 + 25.0 * math.cos(i * 0.3), 1)
        detections: list[Detection] = []
        description = f"Quiet routine patrol over {zone} at {hhmm}."
        incident_tag: str | None = None

        # --- Injected Incident 1: Midnight loitering at main_gate (00:00 -> 00:01) ---
        if hhmm == "00:00":
            zone = "main_gate"
            gps_lat, gps_lon, alt_m = 37.7749, -122.4194, 19.5
            motion_score = 0.045
            blur_score = 152.0
            detections = [Detection(label="person", confidence=0.87, bbox=(120.0, 140.0, 180.0, 290.0))]
            description = "Person standing near closed main_gate at midnight."
            incident_tag = "loitering_start"
        elif hhmm == "00:01":
            zone = "main_gate"
            gps_lat, gps_lon, alt_m = 37.7749, -122.4194, 19.5
            motion_score = 0.032
            blur_score = 150.0
            detections = [Detection(label="person", confidence=0.89, bbox=(122.0, 141.0, 182.0, 291.0))]
            description = "Person loitering continuously at main_gate after midnight."
            incident_tag = "midnight_loitering"

        # --- Injected Incident 2: Blurry low-confidence frame at 02:15 ---
        elif hhmm == "02:15":
            zone = "north_perimeter"
            gps_lat, gps_lon, alt_m = 37.7758, -122.4191, 27.0
            motion_score = 0.038
            blur_score = 18.5
            detections = [Detection(label="person", confidence=0.42, bbox=(210.0, 160.0, 260.0, 280.0))]
            description = "Blurry low-confidence frame showing unclear figure near north_perimeter fence."
            incident_tag = "blurry_low_confidence"

        # --- Injected Incident 3: Zero-YOLO smoke anomaly at 04:30 ---
        elif hhmm == "04:30":
            zone = "loading_dock"
            gps_lat, gps_lon, alt_m = 37.7744, -122.4183, 25.0
            motion_score = 0.145
            blur_score = 142.0
            detections = []  # Closed-vocab YOLO misses smoke!
            description = "Large drifting gray smoke plume rising beside loading_dock bay."
            incident_tag = "smoke_anomaly"

        # --- Injected Incident 4a: Blue Ford F150 first entry at 08:15 ---
        elif hhmm == "08:15":
            zone = "main_gate"
            gps_lat, gps_lon, alt_m = 37.7749, -122.4194, 21.0
            motion_score = 0.068
            blur_score = 188.0
            detections = [Detection(label="truck", confidence=0.92, bbox=(90.0, 120.0, 310.0, 260.0))]
            description = "Blue Ford F150 pickup truck entering main_gate driveway."
            incident_tag = "repeat_vehicle_visit_1"

        # --- Injected Incident 4b: Blue Ford F150 second entry at 14:30 ---
        elif hhmm == "14:30":
            zone = "main_gate"
            gps_lat, gps_lon, alt_m = 37.7749, -122.4194, 21.2
            motion_score = 0.071
            blur_score = 192.0
            detections = [Detection(label="truck", confidence=0.94, bbox=(94.0, 118.0, 314.0, 258.0))]
            description = "Blue Ford F150 pickup truck entering main_gate for a second time."
            incident_tag = "repeat_vehicle_visit_2"

        # A couple of benign daytime motion events (clear, non-escalated) to exercise Tier 1 filtering
        elif hhmm in ("10:00", "16:20"):
            zone = "parking_lot"
            motion_score = 0.022
            blur_score = 175.0
            detections = [Detection(label="person", confidence=0.91, bbox=(300.0, 200.0, 340.0, 310.0))]
            description = f"Routine staff member walking across parking_lot at {hhmm}."

        telemetry = TelemetrySample(
            timestamp=ts,
            zone=zone,
            altitude_m=alt_m,
            gps_lat=gps_lat,
            gps_lon=gps_lon,
            battery_pct=battery_pct,
            heading_deg=heading_deg,
        )
        frame_hash = compute_frame_hash(f"{ts}|{zone}|{description}|{motion_score}")
        ticks.append(
            PatrolTick(
                tick_index=i,
                telemetry=telemetry,
                frame_hash=frame_hash,
                frame_description=description,
                motion_score=motion_score,
                blur_score=blur_score,
                detections=detections,
                incident_tag=incident_tag,
            )
        )

    return ticks


def run_simulation(
    *,
    db_path: str | Path = "data/security_analyst.db",
    store: SecurityStore | None = None,
    vlm_client: GeminiVLMClient | None = None,
    base_date: str = "2026-12-30",
    use_mock_vlm: bool | None = None,
    bypass_cache: bool = False,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> SimulationSummary:
    """Run the 24-hour patrol dataset through Tier 1 -> Tier 2 -> SQLite -> Tier 3."""
    owns_store = store is None
    active_store = store or SecurityStore(db_path)
    tier1 = Tier1VisionPipeline(motion_gate=MotionGate(motion_threshold=0.015))
    tier2 = vlm_client or GeminiVLMClient(store=active_store, use_mock=use_mock_vlm, thinking_level="low")
    tier3 = Tier3AnalystAgent(active_store, thinking_level="medium")

    ticks = generate_patrol_dataset(base_date=base_date)
    total_ticks = len(ticks)

    tier1_skipped = 0
    tier1_clear = 0
    yolo_active = 0
    tier2_escalations = 0
    alerts_emitted = 0
    zero_yolo_anomalies = 0

    def _emit(
        stage: str,
        idx: int,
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
                "index": idx,
                "total": total_ticks,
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

    for tick_num, tick in enumerate(ticks, start=1):
        t1 = tier1.process_frame(
            None,
            tick.telemetry,
            frame_hash=tick.frame_hash,
            precomputed_motion=tick.motion_score,
            precomputed_blur=tick.blur_score,
            precomputed_detections=tick.detections,
            frame_description=tick.frame_description,
        )

        frame_id = active_store.save_frame(
            frame_hash=t1.frame_hash,
            captured_at=tick.telemetry.timestamp,
            zone=tick.telemetry.zone,
            altitude_m=tick.telemetry.altitude_m,
            gps_lat=tick.telemetry.gps_lat,
            gps_lon=tick.telemetry.gps_lon,
            motion_score=t1.motion_score,
            blur_score=t1.blur_score,
            description=tick.frame_description,
            tier1_status=t1.tier1_status,
        )
        active_store.log_telemetry(
            frame_id=frame_id,
            timestamp=tick.telemetry.timestamp,
            zone=tick.telemetry.zone,
            altitude_m=tick.telemetry.altitude_m,
            gps_lat=tick.telemetry.gps_lat,
            gps_lon=tick.telemetry.gps_lon,
            battery_pct=tick.telemetry.battery_pct,
            heading_deg=tick.telemetry.heading_deg,
        )

        if t1.tier1_status == "skipped":
            tier1_skipped += 1
            _emit(
                "tier1_skip",
                tick_num,
                tick.telemetry.timestamp,
                tick.telemetry.zone,
                f"[T1 SKIP] {tick.telemetry.timestamp[11:16]} | {tick.telemetry.zone:<15} | motion={t1.motion_score:.4f}",
                motion_score=t1.motion_score,
            )
        elif t1.tier1_status == "clear":
            tier1_clear += 1
            active_store.log_event(
                frame_id=frame_id,
                timestamp=tick.telemetry.timestamp,
                zone=tick.telemetry.zone,
                tier="tier1",
                event_type="detection",
                summary=tick.frame_description,
                objects=[d.to_dict() for d in t1.detections],
                confidence=max((d.confidence for d in t1.detections), default=None),
                metadata={"motion_score": t1.motion_score, "incident_tag": tick.incident_tag},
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
                tick_num,
                tick.telemetry.timestamp,
                tick.telemetry.zone,
                f"[T1 YOLO] {tick.telemetry.timestamp[11:16]} | {tick.telemetry.zone:<15} | {det_str}",
                objects=[d.label for d in t1.detections],
            )

        if t1.zero_yolo_anomaly:
            zero_yolo_anomalies += 1

        # Log deterministic Tier 1 alerts and retain handle for Tier 2 superseding
        tier1_anomaly_alert_id: int | None = None
        tier1_anomaly_meta: dict[str, Any] = {}
        for rule_alert in t1.triggered_alerts:
            event_id = active_store.log_event(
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
            created_alert_id = active_store.create_alert(
                frame_id=frame_id,
                event_id=event_id,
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
                tier1_anomaly_alert_id = created_alert_id
                tier1_anomaly_meta = {
                    "tier1_rule_id": rule_alert.rule_id,
                    "tier1_alert_type": rule_alert.alert_type,
                }
                _emit(
                    "tier1_anomaly",
                    tick_num,
                    rule_alert.timestamp,
                    rule_alert.zone,
                    f"[T1 ANOM] {rule_alert.timestamp[11:16]} | {rule_alert.zone:<15} | 0-YOLO motion={t1.motion_score:.3f} -> VLM fallback",
                    motion_score=t1.motion_score,
                )
            else:
                _emit(
                    "tier1_alert",
                    tick_num,
                    rule_alert.timestamp,
                    rule_alert.zone,
                    f"[T1 ALERT] {rule_alert.timestamp[11:16]} | {rule_alert.zone:<15} | {rule_alert.severity} {rule_alert.title}",
                )

        # Tier 2 VLM escalation
        if t1.needs_vlm:
            tier2_escalations += 1

            def _forward_t2(sub_evt: dict[str, Any]) -> None:
                _emit(
                    sub_evt.get("stage", "tier2_vlm"),
                    tick_num,
                    tick.telemetry.timestamp,
                    tick.telemetry.zone,
                    sub_evt.get("message", ""),
                    **{k: v for k, v in sub_evt.items() if k not in {"stage", "timestamp", "zone", "message"}},
                )

            vlm_res = tier2.analyze_frame_with_meta(
                frame_hash=t1.frame_hash,
                frame_description=tick.frame_description,
                zone=tick.telemetry.zone,
                timestamp=tick.telemetry.timestamp,
                escalation_reasons=t1.escalation_reasons,
                tier1_detections=t1.detections,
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
                tick_num,
                tick.telemetry.timestamp,
                tick.telemetry.zone,
                f"[T2 VLM ] {tick.telemetry.timestamp[11:16]} | {tick.telemetry.zone:<15} | "
                f"mode={vlm_mode} thinking={tier2.thinking_level} {vlm_ms:.1f}ms | "
                f"{analysis.anomaly_type or analysis.activity[:42]} (conf={analysis.confidence:.2f})",
                vlm_mode=vlm_mode,
                latency_ms=vlm_ms,
                thinking_level=tier2.thinking_level,
            )
            vlm_event_id = active_store.log_event(
                frame_id=frame_id,
                timestamp=tick.telemetry.timestamp,
                zone=tick.telemetry.zone,
                tier="tier2",
                event_type=analysis.anomaly_type or "vlm_analysis",
                summary=analysis.frame_summary,
                objects=[obj.model_dump() for obj in analysis.objects],
                confidence=analysis.confidence,
                metadata={
                    "activity": analysis.activity,
                    "motion_intent": analysis.motion_intent,
                    "temporal_note": analysis.motion_intent,
                    "escalation_reasons": t1.escalation_reasons,
                    "hitl_required": analysis.hitl_required,
                    "cache_hit": vlm_res.cache_hit,
                    "is_mock": vlm_res.is_mock,
                    "latency_ms": vlm_ms,
                    "thinking_level": tier2.thinking_level,
                    "incident_tag": tick.incident_tag,
                },
            )

            # Record identifiable entities in daily history for repeat-visitor tracking
            for obj in analysis.objects:
                ident = obj.entity_identity()
                if ident is None:
                    continue
                entity_key, display_name = ident
                active_store.record_entity(
                    timestamp=tick.telemetry.timestamp,
                    zone=tick.telemetry.zone,
                    entity_key=entity_key,
                    label=obj.label,
                    display_name=display_name,
                    color=obj.color,
                    make=obj.make,
                    model=obj.model,
                    frame_id=frame_id,
                    confidence=obj.confidence,
                    attributes=obj.attributes,
                )

            # Deduplicate: supersede Tier 1 closed_vocab_anomaly alert in-place
            if tier1_anomaly_alert_id is not None:
                confirmed_type = analysis.anomaly_type or "closed_vocab_anomaly"
                severity = "HIGH" if confirmed_type in ("smoke", "fire") else "MEDIUM"
                active_store.update_alert(
                    tier1_anomaly_alert_id,
                    severity=severity,
                    alert_type=confirmed_type,
                    title=(
                        f"{confirmed_type.replace('_', ' ').title()} at {tick.telemetry.zone}"
                    ),
                    description=analysis.hitl_reason or analysis.frame_summary,
                    hitl_required=analysis.hitl_required or True,
                    recommended_action=analysis.recommended_action,
                    rule_id="TIER2_CONFIRMED_ANOMALY",
                    event_id=vlm_event_id,
                    metadata={
                        **tier1_anomaly_meta,
                        "escalated_from": "tier1_closed_vocab_anomaly",
                        "confidence": analysis.confidence,
                        "escalation_reasons": t1.escalation_reasons,
                    },
                )
                _emit(
                    "tier3_merge",
                    tick_num,
                    tick.telemetry.timestamp,
                    tick.telemetry.zone,
                    f"[T3 MRGE] {tick.telemetry.timestamp[11:16]} | {tick.telemetry.zone:<15} | "
                    f"superseded tier1_closed_vocab_anomaly -> {severity} {confirmed_type} (no dup)",
                )
            elif analysis.hitl_required and not any(a.severity == "CRITICAL" for a in t1.triggered_alerts):
                severity = "HIGH" if analysis.anomaly_type in ("smoke", "fire") else "MEDIUM"
                active_store.create_alert(
                    frame_id=frame_id,
                    event_id=vlm_event_id,
                    timestamp=tick.telemetry.timestamp,
                    zone=tick.telemetry.zone,
                    severity=severity,
                    alert_type=analysis.anomaly_type or "hitl_review",
                    title=(
                        f"{analysis.anomaly_type.replace('_', ' ').title()} at {tick.telemetry.zone}"
                        if analysis.anomaly_type
                        else f"HITL review at {tick.telemetry.zone}"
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
                    tick_num,
                    tick.telemetry.timestamp,
                    tick.telemetry.zone,
                    f"[T2 HITL ] {tick.telemetry.timestamp[11:16]} | {tick.telemetry.zone:<15} | "
                    f"{severity} queued for human review",
                )

    # Tier 3 cross-frame reasoning
    repeat_findings = tier3.sync_repeat_visitor_insights(event_date=base_date)
    for rf in repeat_findings:
        alerts_emitted += 1
        _emit(
            "tier3_repeat",
            total_ticks,
            rf.timestamps[-1] if rf.timestamps else f"{base_date}T23:59:00",
            rf.zones[-1] if rf.zones else "unknown",
            f"[T3 REPT] {rf.summary}",
        )
    brief = tier3.generate_mission_brief(event_date=base_date)
    stats = active_store.get_stats()

    summary = SimulationSummary(
        base_date=base_date,
        total_ticks=len(ticks),
        tier1_skipped=tier1_skipped,
        tier1_clear=tier1_clear,
        tier2_escalations=tier2_escalations,
        tier2_cache_hits=tier2.cache_hits,
        alerts_created=stats["alerts"],
        critical_alerts=stats["critical_alerts"],
        hitl_pending=stats["hitl_pending"],
        zero_yolo_anomalies=zero_yolo_anomalies,
        repeat_visitors=[r.summary for r in repeat_findings],
        mission_brief=brief,
    )

    if owns_store:
        active_store.close()
    return summary


def export_dataset_json(path: str | Path = "data/patrol_24h.json", base_date: str = "2026-12-30") -> Path:
    """Export the 1,440 simulated patrol ticks to JSON for inspection or UI playback."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ticks = generate_patrol_dataset(base_date=base_date)
    out.write_text(json.dumps([t.to_dict() for t in ticks], indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    result = run_simulation(use_mock_vlm=True)
    print(f"Processed {result.total_ticks} ticks ({result.base_date})")
    print(f"Tier 1 skipped: {result.tier1_skipped} | Tier 2 escalations: {result.tier2_escalations}")
    print(f"Alerts: {result.alerts_created} (CRITICAL={result.critical_alerts}, HITL pending={result.hitl_pending})")
    print(f"Zero-YOLO anomalies: {result.zero_yolo_anomalies}")
    print(f"Mission Brief: {result.mission_brief.one_sentence_summary}")
    for rv in result.repeat_visitors:
        print(f"Repeat Visitor: {rv}")
