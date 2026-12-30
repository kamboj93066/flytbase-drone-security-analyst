"""Comprehensive pytest suite for the 3-tier Drone Security Analyst pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.storage import SecurityStore, compute_frame_hash
from pipeline.tier1_vision import (
    Detection,
    DeterministicRuleEngine,
    MotionGate,
    SimpleIoUTracker,
    TelemetrySample,
    Tier1VisionPipeline,
    YOLODetector,
)
from pipeline.tier2_vlm import DetectedObject, GeminiVLMClient, VLMAnalysis
from pipeline.tier3_agent import Tier3AnalystAgent
from pipeline.video_runner import (
    ensure_bundled_sample_clip,
    extract_padded_crop,
    process_video_clip,
    stitch_temporal_strip,
)
from sim.benchmark import run_all_benchmarks
from sim.patrol_generator import generate_patrol_dataset, run_simulation


# ---------------------------------------------------------------------------
# Storage + FTS5 + Caching Tests
# ---------------------------------------------------------------------------
def test_storage_logging_fts5_and_hitl() -> None:
    with SecurityStore(":memory:") as store:
        f_hash = compute_frame_hash(b"frame-bytes-001")
        frame_id = store.save_frame(
            frame_hash=f_hash,
            captured_at="2026-12-30T04:30:00",
            zone="loading_dock",
            altitude_m=24.0,
            gps_lat=37.7744,
            gps_lon=-122.4183,
            motion_score=0.12,
            blur_score=140.0,
            description="Gray smoke plume at loading_dock",
            tier1_status="anomaly",
        )
        # Re-saving same hash updates rather than duplicating
        frame_id_dup = store.save_frame(
            frame_hash=f_hash,
            captured_at="2026-12-30T04:30:00",
            zone="loading_dock",
            altitude_m=24.0,
            gps_lat=37.7744,
            gps_lon=-122.4183,
            motion_score=0.14,
            blur_score=140.0,
            tier1_status="anomaly",
        )
        assert frame_id == frame_id_dup

        store.log_telemetry(
            frame_id=frame_id,
            timestamp="2026-12-30T04:30:00",
            zone="loading_dock",
            altitude_m=24.0,
            gps_lat=37.7744,
            gps_lon=-122.4183,
            battery_pct=82.5,
            heading_deg=90.0,
        )

        event_id = store.log_event(
            frame_id=frame_id,
            timestamp="2026-12-30T04:30:00",
            zone="loading_dock",
            tier="tier2",
            event_type="smoke",
            summary="Visible gray smoke plume rising near loading dock bay.",
            objects=[{"label": "smoke", "color": "gray"}],
            confidence=0.84,
        )

        # FTS5 query finds the event by summary & objects, and survives punctuation
        hits = store.search_events("smoke loading-dock?")
        assert len(hits) == 1
        assert hits[0]["id"] == event_id
        assert store.search_events("nonexistent_token_xyz") == []
        assert store.search_events("!!!") == []

        alert_id = store.create_alert(
            frame_id=frame_id,
            event_id=event_id,
            timestamp="2026-12-30T04:30:00",
            zone="loading_dock",
            severity="HIGH",
            alert_type="smoke",
            title="Smoke anomaly",
            description="Check bay 2",
            hitl_required=True,
        )
        assert store.get_stats()["hitl_pending"] == 1
        store.resolve_hitl_alert(alert_id, "approved")
        assert store.get_stats()["hitl_pending"] == 0
        assert store.get_alerts(hitl_status="approved")[0]["id"] == alert_id


def test_vlm_cache_persistence() -> None:
    with SecurityStore(":memory:") as store:
        assert store.get_cached_vlm("abc123") is None
        payload = {
            "objects": [],
            "activity": "clear",
            "anomaly_type": None,
            "confidence": 0.9,
            "hitl_required": False,
            "hitl_reason": None,
            "frame_summary": "All clear.",
            "recommended_action": None,
        }
        store.set_cached_vlm("abc123", "mock-offline", payload, is_mock=True)
        cached = store.get_cached_vlm("abc123")
        assert cached is not None
        assert cached["is_mock"] is True
        assert cached["response"]["frame_summary"] == "All clear."


# ---------------------------------------------------------------------------
# Tier 1 Vision Tests (MotionGate, YOLODetector, IoU Tracker, Rules, Anomaly)
# ---------------------------------------------------------------------------
def test_motion_gate_detects_change_and_blur() -> None:
    gate = MotionGate(motion_threshold=0.015, blur_threshold=40.0)
    static = np.zeros((120, 160, 3), dtype=np.uint8)
    s0, m0, _ = gate.evaluate(static, zone="z1")
    assert s0 == 0.0 and not m0

    # Same frame -> no motion
    s1, m1, _ = gate.evaluate(static.copy(), zone="z1")
    assert s1 == 0.0 and not m1

    # Large white rectangle -> strong motion
    moved = static.copy()
    moved[20:100, 40:140] = 255
    s2, m2, blur_sharp = gate.evaluate(moved, zone="z1")
    assert m2 and s2 > 0.1

    # Blurred uniform image has much lower Laplacian variance than checkerboard
    checker = np.indices((120, 160)).sum(axis=0) % 2 * 255
    checker = checker.astype(np.uint8)
    assert gate.compute_blur_score(checker) > blur_sharp or gate.compute_blur_score(checker) > 100.0
    assert gate.compute_blur_score(static) == 0.0


def test_yolo_confidence_threshold_and_uncertainty_band() -> None:
    detector = YOLODetector(conf_threshold=0.30, uncertain_max=0.60)
    raw = [
        Detection(label="person", confidence=0.18, bbox=(0, 0, 10, 10)),  # dropped (<0.30)
        Detection(label="person", confidence=0.30, bbox=(0, 0, 10, 10)),  # uncertain
        Detection(label="car", confidence=0.55, bbox=(10, 10, 50, 50)),   # uncertain
        Detection(label="truck", confidence=0.82, bbox=(20, 20, 90, 90)), # confident
    ]
    out = detector.apply_thresholds(raw)
    assert len(out) == 3
    assert out[0].uncertain is True
    assert out[1].uncertain is True
    assert out[2].uncertain is False


def test_iou_tracker_dwell_and_midnight_loitering_rule() -> None:
    tracker = SimpleIoUTracker(iou_threshold=0.30)
    rules = DeterministicRuleEngine(loiter_zone="main_gate", loiter_dwell_threshold_s=15.0)

    t0 = TelemetrySample("2026-12-30T00:01:00", "main_gate", 20.0, 37.77, -122.41)
    d0 = tracker.update([Detection("person", 0.9, (100, 100, 160, 220))], "main_gate", t0.timestamp)
    assert d0[0].dwell_seconds == 0.0
    assert rules.evaluate(telemetry=t0, detections=d0) == []

    # +10s dwell -> still <= 15s, no alert
    t1 = TelemetrySample("2026-12-30T00:01:10", "main_gate", 20.0, 37.77, -122.41)
    d1 = tracker.update([Detection("person", 0.9, (102, 100, 162, 220))], "main_gate", t1.timestamp)
    assert d1[0].track_id == d0[0].track_id
    assert d1[0].dwell_seconds == pytest.approx(10.0)
    assert rules.evaluate(telemetry=t1, detections=d1) == []

    # +25s dwell -> >15s at main_gate during 00:00-05:00 -> CRITICAL alert
    t2 = TelemetrySample("2026-12-30T00:01:25", "main_gate", 20.0, 37.77, -122.41)
    d2 = tracker.update([Detection("person", 0.9, (101, 101, 161, 221))], "main_gate", t2.timestamp)
    assert d2[0].track_id == d0[0].track_id
    assert d2[0].dwell_seconds == pytest.approx(25.0)
    alerts = rules.evaluate(telemetry=t2, detections=d2)
    assert len(alerts) == 1
    assert alerts[0].severity == "CRITICAL"
    assert alerts[0].hitl_required is True

    # Same dwell during daytime (10:00) -> no CRITICAL alert
    t_day = TelemetrySample("2026-12-30T10:00:30", "main_gate", 20.0, 37.77, -122.41)
    d_day = [Detection("person", 0.9, (101, 101, 161, 221), track_id=9, dwell_seconds=60.0)]
    assert rules.evaluate(telemetry=t_day, detections=d_day) == []


def test_zero_yolo_anomaly_triggers_vlm_fallback() -> None:
    pipe = Tier1VisionPipeline(detector=YOLODetector(custom_detector=lambda _frame: []))
    tel = TelemetrySample("2026-12-30T04:30:00", "loading_dock", 24.0, 37.77, -122.41)
    res = pipe.process_frame(
        None,
        tel,
        precomputed_motion=0.14,
        precomputed_blur=140.0,
        precomputed_detections=[],
        frame_description="Large smoke plume",
    )
    assert res.zero_yolo_anomaly is True
    assert res.needs_vlm is True
    assert "zero_yolo_anomaly" in res.escalation_reasons
    assert res.tier1_status == "anomaly"
    assert any(a.alert_type == "closed_vocab_anomaly" for a in res.triggered_alerts)


# ---------------------------------------------------------------------------
# Tier 2 Gemini VLM Client Tests (Mock, Caching, Backoff, Real API Shape)
# ---------------------------------------------------------------------------
def test_tier2_mock_mode_and_sqlite_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with SecurityStore(":memory:") as store:
        client = GeminiVLMClient(store=store)
        assert client.mock_mode is True

        r1 = client.analyze_frame_with_meta(
            frame_hash="hash-f150-001",
            frame_description="Blue Ford F150 entering main_gate",
            zone="main_gate",
            timestamp="2026-12-30T08:15:00",
        )
        assert r1.cache_hit is False
        assert r1.is_mock is True
        assert isinstance(r1.analysis, VLMAnalysis)
        assert r1.analysis.objects[0].color == "blue"
        assert r1.analysis.objects[0].make == "Ford"
        assert r1.analysis.objects[0].model == "F150"

        # Second call with same hash hits SQLite cache
        r2 = client.analyze_frame_with_meta(
            frame_hash="hash-f150-001",
            frame_description="Different text ignored due to cache hit",
            zone="main_gate",
            timestamp="2026-12-30T08:15:00",
        )
        assert r2.cache_hit is True
        assert r2.attempts == 0
        assert r2.analysis.objects[0].model == "F150"
        assert client.cache_hits == 1
        assert client.cache_misses == 1


def test_tier2_rate_limit_backoff_and_structured_parse() -> None:
    calls = {"n": 0}
    sleeps: list[float] = []
    t2_logs: list[dict] = []

    valid_json = json.dumps(
        {
            "objects": [
                {
                    "label": "vehicle",
                    "color": "blue",
                    "make": "Ford",
                    "model": "F150",
                    "confidence": 0.95,
                }
            ],
            "activity": "Vehicle entering gate",
            "anomaly_type": None,
            "confidence": 0.95,
            "hitl_required": False,
            "hitl_reason": None,
            "frame_summary": "Blue Ford F150 entered the main gate.",
            "recommended_action": "Log entry.",
        }
    )

    class FakeModels:
        def generate_content(self, **kwargs):
            calls["n"] += 1
            assert kwargs["model"] == "gemini-3.5-flash-lite"
            cfg = kwargs["config"]
            assert cfg.response_mime_type == "application/json"
            assert isinstance(cfg.response_schema, dict)
            dumped_schema = json.dumps(cfg.response_schema)
            assert "additionalProperties" not in dumped_schema
            assert "$defs" not in dumped_schema
            assert cfg.thinking_config.thinking_level.value.lower() == "low"
            if calls["n"] < 3:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: rate limit exceeded")
            return SimpleNamespace(text=valid_json, parsed=None)

    fake_genai = SimpleNamespace(models=FakeModels())
    with SecurityStore(":memory:") as store:
        client = GeminiVLMClient(
            store=store,
            use_mock=False,
            genai_client=fake_genai,
            max_retries=2,
            base_delay_s=1.0,
            sleep_fn=sleeps.append,
        )
        res = client.analyze_frame_with_meta(
            frame_hash="live-test-hash",
            frame_description="Blue Ford F150",
            zone="main_gate",
            timestamp="2026-12-30T08:15:00",
            on_event=t2_logs.append,
        )
        assert res.is_mock is False
        assert res.used_fallback is False
        assert res.attempts == 3
        assert sleeps == [1.0, 2.0]
        assert res.analysis.objects[0].make == "Ford"
        assert store.get_cached_vlm("live-test-hash") is not None
        stages = [e["stage"] for e in t2_logs]
        assert "tier2_start" in stages
        assert stages.count("tier2_retry") == 2
        assert "tier2_done" in stages


def test_tier2_daily_quota_fails_fast_with_hitl_fallback() -> None:
    calls = {"n": 0}
    sleeps: list[float] = []
    t2_logs: list[dict] = []

    class FakeDailyQuotaModels:
        def generate_content(self, **kwargs):
            calls["n"] += 1
            raise RuntimeError(
                "429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel exceeded; retryDelay: 3600s"
            )

    fake_genai = SimpleNamespace(models=FakeDailyQuotaModels())
    with SecurityStore(":memory:") as store:
        client = GeminiVLMClient(
            store=store,
            use_mock=False,
            genai_client=fake_genai,
            max_retries=2,
            sleep_fn=sleeps.append,
        )
        res = client.analyze_frame_with_meta(
            frame_hash="daily-quota-hash",
            frame_description="Vehicle at gate",
            zone="main_gate",
            timestamp="2026-12-30T09:00:00",
            tier1_detections=[Detection(label="truck", confidence=0.81, bbox=(0, 0, 50, 50))],
            on_event=t2_logs.append,
        )
        assert calls["n"] == 1
        assert sleeps == []  # Fail fast on daily quota!
        assert res.used_fallback is True
        assert res.fallback_reason == "daily_quota_429"
        assert res.analysis.hitl_required is True
        assert "daily_quota_429" in res.analysis.frame_summary
        assert res.analysis.objects[0].label == "truck"
        # Do not cache error fallbacks
        assert store.get_cached_vlm("daily-quota-hash") is None
        stages = [e["stage"] for e in t2_logs]
        assert "tier2_start" in stages
        assert "tier2_fallback" in stages
        assert "tier2_retry" not in stages


# ---------------------------------------------------------------------------
# End-to-End 24-Hour Simulation & Tier 3 Reasoning Tests
# ---------------------------------------------------------------------------
def test_patrol_dataset_has_1440_ticks_and_ground_truth() -> None:
    ticks = generate_patrol_dataset("2026-12-30")
    assert len(ticks) == 1440
    tags = {t.incident_tag for t in ticks if t.incident_tag}
    assert {
        "loitering_start",
        "midnight_loitering",
        "blurry_low_confidence",
        "smoke_anomaly",
        "repeat_vehicle_visit_1",
        "repeat_vehicle_visit_2",
    }.issubset(tags)


def test_end_to_end_24h_simulation_and_tier3_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with SecurityStore(":memory:") as store:
        summary = run_simulation(store=store, base_date="2026-12-30", use_mock_vlm=True)

        # 1. Exact 24h coverage & cascade efficiency
        assert summary.total_ticks == 1440
        assert summary.tier1_skipped > 1400
        assert summary.tier2_escalations <= 10

        # 2. Ground-truth midnight loitering CRITICAL alert
        critical = store.get_alerts(severity="CRITICAL")
        assert len(critical) == 1
        assert critical[0]["zone"] == "main_gate"
        assert "00:01" in critical[0]["timestamp"]
        assert critical[0]["alert_type"] == "loitering"
        assert critical[0]["hitl_required"] is True

        # 3. Ground-truth blurry low-confidence HITL routing (02:15)
        hitl_alerts = store.get_alerts(hitl_only=True)
        assert any("02:15" in a["timestamp"] for a in hitl_alerts)

        # 4. Ground-truth zero-YOLO smoke anomaly fallback (04:30) — deduplicated to 1 merged alert!
        assert summary.zero_yolo_anomalies == 1
        smoke_events = store.search_events("smoke")
        assert len(smoke_events) >= 1
        assert any("04:30" in e["timestamp"] and e["tier"] == "tier2" for e in smoke_events)
        smoke_alerts = [a for a in store.get_alerts() if "04:30" in a["timestamp"]]
        assert len(smoke_alerts) == 1
        assert smoke_alerts[0]["severity"] == "HIGH"
        assert smoke_alerts[0]["alert_type"] == "smoke"
        assert smoke_alerts[0]["hitl_required"] is True
        assert smoke_alerts[0]["metadata"]["escalated_from"] == "tier1_closed_vocab_anomaly"
        assert summary.alerts_created == 4
        assert summary.hitl_pending == 3

        # 5. Repeat-visitor detection (Blue Ford F150 at 08:15 & 14:30)
        tier3 = Tier3AnalystAgent(store)
        repeats = tier3.detect_repeat_visitors(event_date="2026-12-30")
        assert len(repeats) == 1
        assert repeats[0].visit_count == 2
        assert "Blue Ford F150" in repeats[0].summary
        assert "twice" in repeats[0].summary
        assert any("08:15" in ts for ts in repeats[0].timestamps)
        assert any("14:30" in ts for ts in repeats[0].timestamps)

        # Syncing twice must stay idempotent
        tier3.sync_repeat_visitor_insights(event_date="2026-12-30")
        rv_events = store.get_events(tier="tier3", event_type="repeat_visitor")
        assert len(rv_events) == 1

        # 6. 1-sentence content-aware mission brief (no robotic frame/alert counts)
        brief = summary.mission_brief
        assert brief.one_sentence_summary.endswith(".")
        assert brief.one_sentence_summary.count(".") == 1
        assert "frames yielded" not in brief.one_sentence_summary.lower()
        assert "loitered" in brief.one_sentence_summary.lower()
        assert "smoke" in brief.one_sentence_summary.lower()
        assert "Blue Ford F150" in brief.one_sentence_summary
        assert "08:15" in brief.one_sentence_summary and "14:30" in brief.one_sentence_summary
        assert len(brief.recommended_actions) >= 3

        # 7. FTS5-grounded follow-up QA
        qa_truck = tier3.answer_question("Did the Blue Ford F150 visit twice today?")
        assert qa_truck["grounded"] is True
        assert "Blue Ford F150" in qa_truck["answer"]
        assert "08:15" in qa_truck["answer"] and "14:30" in qa_truck["answer"]

        qa_smoke = tier3.answer_question("Was there any smoke anomaly?")
        assert qa_smoke["grounded"] is True
        assert "04:30" in qa_smoke["answer"]

        qa_loiter = tier3.answer_question("Tell me about loitering at main_gate")
        assert qa_loiter["grounded"] is True
        assert "00:01" in qa_loiter["answer"]

        qa_miss = tier3.answer_question("Did a submarine land on the helipad?")
        assert qa_miss["grounded"] is False


def test_tier3_uses_medium_thinking_level_when_llm_enabled() -> None:
    captured: dict = {}

    class FakeModels:
        def generate_content(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "summary": "A blue pickup truck passed the main gate with no security incidents.",
                        "recommendations": ["Continue routine monitoring."],
                    }
                )
            )

    fake_client = SimpleNamespace(models=FakeModels())
    with SecurityStore(":memory:") as store:
        store.log_event(
            timestamp="2026-12-30T08:15:00",
            zone="main_gate",
            tier="tier2",
            event_type="vlm_analysis",
            summary="Blue Ford F150 entering main_gate.",
            objects=[{"label": "vehicle", "color": "blue", "make": "Ford", "model": "F150"}],
            metadata={"motion_intent": "Entering perimeter"},
        )
        agent = Tier3AnalystAgent(store, use_llm=True, genai_client=fake_client)
        brief = agent.generate_mission_brief("2026-12-30")
        assert captured["model"] == "gemini-3.5-flash-lite"
        cfg = captured["config"]
        assert cfg.thinking_config.thinking_level.value.lower() == "medium"
        assert cfg.response_mime_type == "application/json"
        assert "additionalProperties" not in json.dumps(cfg.response_schema)
        assert "Do not write generic templates" in captured["contents"]
        assert "Blue Ford F150" in captured["contents"]
        assert "Entering perimeter" in captured["contents"]
        assert brief.summary_source == "live_gemini"
        assert "blue pickup truck" in brief.one_sentence_summary
        assert brief.recommended_actions == ["Continue routine monitoring."]


def test_hitl_auto_resolution_and_alert_deduplication() -> None:
    # 1. Confident benign Tier 2 response clears hitl_required even if raw JSON requested it
    benign_json = json.dumps(
        {
            "objects": [{"label": "bicycle", "color": "red", "confidence": 0.88}],
            "activity": "Cyclist passing main gate on public lane",
            "anomaly_type": None,
            "confidence": 0.88,
            "hitl_required": True,
            "hitl_reason": "Originally uncertain in Tier 1",
            "frame_summary": "A red bicycle rode past the main gate.",
            "recommended_action": "No action needed.",
        }
    )

    class BenignModels:
        def generate_content(self, **_kwargs):
            return SimpleNamespace(text=benign_json, parsed=None)

    with SecurityStore(":memory:") as store:
        client = GeminiVLMClient(
            store=store,
            use_mock=False,
            genai_client=SimpleNamespace(models=BenignModels()),
        )
        res = client.analyze_frame_with_meta(
            frame_hash="resolve-uncertain-hash",
            frame_description="Uncertain bike detection",
            zone="main_gate",
            timestamp="2026-12-30T11:00:00",
            escalation_reasons=["uncertain_detection"],
        )
        assert res.analysis.confidence >= 0.65
        assert res.analysis.hitl_required is False
        assert res.analysis.hitl_reason is None

        # 2. Alert deduplication within 60s on same (zone, alert_type)
        a1 = store.create_alert(
            timestamp="2026-12-30T04:30:00",
            zone="loading_dock",
            severity="HIGH",
            alert_type="smoke",
            title="Smoke detected",
            description="Initial plume",
            hitl_required=True,
        )
        a2 = store.create_alert(
            timestamp="2026-12-30T04:30:45",
            zone="loading_dock",
            severity="HIGH",
            alert_type="smoke",
            title="Smoke persists",
            description="Plume expanding",
            hitl_required=True,
        )
        assert a1 == a2
        alerts = store.get_alerts()
        assert len(alerts) == 1
        assert alerts[0]["timestamp"] == "2026-12-30T04:30:45"
        assert alerts[0]["metadata"]["occurrence_count"] == 2

        # >60s later creates a new alert row
        a3 = store.create_alert(
            timestamp="2026-12-30T04:33:00",
            zone="loading_dock",
            severity="HIGH",
            alert_type="smoke",
            title="Smoke returned",
            description="Second episode",
            hitl_required=True,
        )
        assert a3 != a1
        assert len(store.get_alerts()) == 2


def test_repeat_visitor_cooldown_clusters_maneuvering() -> None:
    with SecurityStore(":memory:") as store:
        # Maneuvering car spotted 3 times within 20s -> 1 visit session (NOT a repeat visitor)
        for ts in ("2026-12-30T10:00:00", "2026-12-30T10:00:10", "2026-12-30T10:00:20"):
            store.record_entity(
                timestamp=ts,
                zone="parking_lot",
                entity_key="silver_honda_civic",
                label="vehicle",
                display_name="Silver Honda Civic",
                color="silver",
                make="Honda",
                model="Civic",
                confidence=0.9,
            )

        # Blue Ford F150 separated by >6 hours -> 2 distinct visit sessions
        for ts in ("2026-12-30T08:15:00", "2026-12-30T14:30:00"):
            store.record_entity(
                timestamp=ts,
                zone="main_gate",
                entity_key="blue_ford_f150",
                label="vehicle",
                display_name="Blue Ford F150",
                color="blue",
                make="Ford",
                model="F150",
                confidence=0.93,
            )

        # Default cooldown = 600s (10 minutes)
        repeats = store.get_repeat_entities(event_date="2026-12-30", min_visits=2)
        assert len(repeats) == 1
        assert repeats[0]["entity_key"] == "blue_ford_f150"
        assert repeats[0]["visit_count"] == 2
        assert len(repeats[0]["sessions"]) == 2

        # With min_visits=1, the maneuvering car shows 1 session with 3 sightings
        all_sessions = store.get_repeat_entities(event_date="2026-12-30", min_visits=1)
        civic = next(r for r in all_sessions if r["entity_key"] == "silver_honda_civic")
        assert civic["visit_count"] == 1
        assert civic["sessions"][0]["sighting_count"] == 3
        assert civic["sessions"][0]["first_seen"] == "2026-12-30T10:00:00"
        assert civic["sessions"][0]["last_seen"] == "2026-12-30T10:00:20"

    # Also verify SimpleIoUTracker retains a vehicle track across 2 missed frames and lower IoU (~0.20)
    tracker = SimpleIoUTracker()
    d0 = tracker.update([Detection("car", 0.9, (100, 100, 200, 180))], "parking_lot", "2026-12-30T10:00:00")
    tracker.update([], "parking_lot", "2026-12-30T10:00:01")  # missed 1
    tracker.update([], "parking_lot", "2026-12-30T10:00:02")  # missed 2
    # Shifted box with IoU > 0.15 and < 0.30
    d3 = tracker.update([Detection("car", 0.9, (165, 100, 265, 180))], "parking_lot", "2026-12-30T10:00:03")
    assert d3[0].track_id == d0[0].track_id


def test_motion_gate_contour_trigger_and_yolo_heartbeat() -> None:
    # Default tuned for aerial footage
    gate = MotionGate()
    assert gate.motion_threshold == pytest.approx(0.003)
    assert gate.min_contour_area == pytest.approx(300.0)
    assert YOLODetector().imgsz == 960

    # Small 24x24 moving car (576px > 300px) in a 640x360 frame (~0.0025 ratio < 0.003!)
    base = np.zeros((360, 640, 3), dtype=np.uint8)
    s0, m0, _ = gate.evaluate(base, zone="aerial")
    assert s0 == 0.0 and not m0

    with_car = base.copy()
    with_car[100:124, 200:224] = 255
    s1, m1, _ = gate.evaluate(with_car, zone="aerial")
    assert s1 < 0.003
    assert m1 is True  # Caught by >300px contour area rule!

    # YOLO heartbeat fires on frame 0 and frame 5 even on identical static frames
    yolo_calls = []

    def fake_detect(_f):
        yolo_calls.append(len(yolo_calls))
        return []

    pipe = Tier1VisionPipeline(
        detector=YOLODetector(custom_detector=fake_detect),
        yolo_heartbeat_interval=5,
    )
    for i in range(6):
        tel = TelemetrySample(f"2026-12-30T08:15:0{i}", "main_gate", 25.0, 37.77, -122.41)
        pipe.process_frame(base.copy(), tel, motion_key="video:static.mp4")
    assert len(yolo_calls) == 2  # frame 0 (bootstrap/heartbeat) + frame 5 (heartbeat)


def test_503_504_retries_then_falls_back_to_gemini_38_flash() -> None:
    t2_models_called: list[str] = []
    t2_sleeps: list[float] = []

    valid_t2_json = json.dumps(
        {
            "objects": [{"label": "car", "color": "white", "confidence": 0.89}],
            "activity": "Small car moving along perimeter",
            "anomaly_type": None,
            "confidence": 0.89,
            "hitl_required": False,
            "hitl_reason": None,
            "frame_summary": "A white car moved along the perimeter road.",
            "recommended_action": "Continue monitoring.",
        }
    )

    class Flaky503Models:
        def generate_content(self, **kwargs):
            m = kwargs["model"]
            t2_models_called.append(m)
            if m == "gemini-3.5-flash-lite":
                raise RuntimeError("503 UNAVAILABLE: model experiencing high demand")
            return SimpleNamespace(text=valid_t2_json, parsed=None)

    with SecurityStore(":memory:") as store:
        t2 = GeminiVLMClient(
            store=store,
            use_mock=False,
            genai_client=SimpleNamespace(models=Flaky503Models()),
            sleep_fn=t2_sleeps.append,
        )
        res = t2.analyze_frame_with_meta(
            frame_hash="hash-503-fallback",
            frame_description="White car",
            zone="main_gate",
            timestamp="2026-12-30T09:00:00",
        )
        assert t2_models_called == [
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash-lite",
            "gemini-3.8-flash",
        ]
        assert t2_sleeps == [2.0]
        assert res.used_fallback is False
        assert res.model_name == "gemini-3.8-flash"

    # Tier 3 handles 504 DEADLINE_EXCEEDED identically
    t3_models_called: list[str] = []
    t3_sleeps: list[float] = []

    class Flaky504Models:
        def generate_content(self, **kwargs):
            m = kwargs["model"]
            t3_models_called.append(m)
            if m == "gemini-3.5-flash-lite":
                raise RuntimeError("504 DEADLINE_EXCEEDED")
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "summary": "A white car drove past the main gate with no security threat.",
                        "recommendations": ["Continue patrol."],
                    }
                )
            )

    with SecurityStore(":memory:") as store:
        t3 = Tier3AnalystAgent(
            store,
            use_llm=True,
            genai_client=SimpleNamespace(models=Flaky504Models()),
            sleep_fn=t3_sleeps.append,
        )
        brief = t3.generate_mission_brief("2026-12-30")
        assert t3_models_called == [
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash-lite",
            "gemini-3.8-flash",
        ]
        assert t3_sleeps == [2.0]
        assert brief.summary_source == "live_gemini"
        assert "white car" in brief.one_sentence_summary


def test_frame0_bootstrap_and_cyclist_classes() -> None:
    yolo_calls = {"n": 0}

    def fake_detect(_frame):
        yolo_calls["n"] += 1
        return [
            Detection(label="bicycle", confidence=0.78, bbox=(50, 60, 110, 120)),
            Detection(label="motorcycle", confidence=0.45, bbox=(180, 60, 240, 120)),
            Detection(label="potted plant", confidence=0.95, bbox=(10, 10, 30, 30)),
        ]

    pipe = Tier1VisionPipeline(detector=YOLODetector(custom_detector=fake_detect))
    frame0 = np.full((360, 640, 3), 80, dtype=np.uint8)
    tel = TelemetrySample("2026-12-30T08:15:00", "main_gate", 21.0, 37.77, -122.41)

    res = pipe.process_frame(frame0, tel, motion_key="video:clip.mp4")
    # Frame 0 MUST invoke YOLO (bootstrap scan — never skipped just because prev_frame is None)
    assert yolo_calls["n"] == 1
    labels = [d.label for d in res.detections]
    assert "bicycle" in labels
    assert "motorcycle" in labels
    assert "potted plant" not in labels
    assert res.zero_yolo_anomaly is False
    assert res.needs_vlm is True
    assert res.tier1_status in ("uncertain", "escalated")
    assert all(d.track_id is not None for d in res.detections)

    # Small bbox gets padded zoomed crop
    crop = extract_padded_crop(frame0, (50, 60, 110, 120), pad_ratio=0.45, min_size=224)
    assert max(crop.shape[:2]) >= 224


def test_temporal_strip_stitching() -> None:
    f1 = np.zeros((120, 160, 3), dtype=np.uint8)
    f2 = np.full((120, 160, 3), 120, dtype=np.uint8)
    f3 = np.full((120, 160, 3), 240, dtype=np.uint8)
    strip = stitch_temporal_strip(
        [(f1, "T-prev 00:00:00"), (f2, "T-now 00:00:02"), (f3, "T-next 00:00:04")],
        tile_width=320,
        tile_height=180,
    )
    assert strip.shape == (180, 320 * 3 + 6, 3)


def test_video_runner_and_ab_benchmarks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    clip = ensure_bundled_sample_clip(tmp_path / "sample.mp4")
    assert clip.exists()

    video_events: list[dict] = []
    with SecurityStore(":memory:") as store:
        summary = process_video_clip(
            clip,
            store=store,
            thumb_dir=tmp_path / "thumbs",
            sample_fps=0.5,
            use_yolo=False,
            use_mock_vlm=True,
            on_event=video_events.append,
        )
        assert summary.frames_processed >= 5
        assert summary.thumbnails_saved == summary.frames_processed
        assert len(video_events) > 0
        assert all({"stage", "index", "total", "message", "counters"}.issubset(e.keys()) for e in video_events)
        jpeg_events = [e for e in video_events if e.get("frame_jpeg")]
        assert len(jpeg_events) > 0
        assert all(isinstance(e["frame_jpeg"], bytes) and e["frame_jpeg"].startswith(b"\xff\xd8") for e in jpeg_events)
        frames = store.get_frames(limit=100)
        assert any(f["image_path"] and Path(f["image_path"]).exists() for f in frames)
        t2_events = store.get_events(tier="tier2", limit=50)
        if t2_events:
            assert any(e["metadata"].get("temporal_context", "").startswith("Strip=[") for e in t2_events)
            assert any(e["metadata"].get("motion_intent") for e in t2_events)

    sim_events: list[dict] = []
    with SecurityStore(":memory:") as sim_store:
        run_simulation(store=sim_store, use_mock_vlm=True, on_event=sim_events.append)
    stages = {e["stage"] for e in sim_events}
    assert {
        "tier1_skip",
        "tier1_yolo",
        "tier1_alert",
        "tier1_anomaly",
        "tier2_vlm",
        "tier3_merge",
        "tier3_repeat",
    }.issubset(stages)
    vlm_evts = [e for e in sim_events if e["stage"] == "tier2_vlm"]
    assert all(e["thinking_level"] == "low" and e["vlm_mode"] in {"mock", "cache", "live"} for e in vlm_evts)

    bench_path = tmp_path / "benchmark_results.json"
    results = run_all_benchmarks(output_path=bench_path)
    assert bench_path.exists()
    assert results["benchmark_a"]["savings"]["vlm_call_reduction_pct"] > 99.0
    assert results["benchmark_b"]["stateless_score"] == "2/4"
    assert results["benchmark_b"]["stateful_score"] == "4/4"

