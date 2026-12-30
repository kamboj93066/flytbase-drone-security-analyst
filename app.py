"""FlytBase-style dark command-center Streamlit dashboard for the Drone Security Analyst Agent."""

from __future__ import annotations

import html
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from pipeline.storage import SecurityStore
from pipeline.tier2_vlm import DEFAULT_GEMINI_MODEL
from pipeline.tier3_agent import Tier3AnalystAgent
from pipeline.video_runner import (
    DEFAULT_SAMPLE_CLIP,
    VIDEO_ZONE_OPTIONS,
    ensure_bundled_sample_clip,
    process_video_clip,
)
from sim.benchmark import DEFAULT_BENCHMARK_PATH, run_all_benchmarks
from sim.patrol_generator import run_simulation

load_dotenv()

SIM_DB_PATH = Path("data/security_analyst.db")
VIDEO_DB_PATH = Path("data/video_analyst.db")
CLIPS_DIR = Path("data/clips")

MODE_SIM = "24-Hour Simulated Patrol (Fast-Forward)"
MODE_BUNDLED = "Bundled Drone/Security Clips (1-Click Demo)"
MODE_UPLOAD = "Upload Custom Video (.mp4)"

MODE_CAPTIONS = {
    MODE_SIM: "Fast-forwards 1,440 ticks with 4 injected security incidents.",
    MODE_BUNDLED: "Runs a ready-to-play clip in data/clips/ through YOLO + VLM.",
    MODE_UPLOAD: "Analyzes your own .mp4/.mov/.avi drone clip frame-by-frame.",
}

SEVERITY_COLORS = {
    "CRITICAL": "#ef4444",
    "HIGH": "#f97316",
    "MEDIUM": "#eab308",
    "LOW": "#3b82f6",
    "INFO": "#64748b",
}

SAMPLE_QUESTIONS = [
    "What objects were in the video?",
    "Show all truck events",
    "Was there any smoke anomaly?",
    "Tell me about loitering at main_gate",
]


def _init_page() -> None:
    st.set_page_config(
        page_title="Drone Security Analyst · Command Center",
        page_icon="🛸",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }
        .kpi-card {
            background: #141B2D;
            border: 1px solid #23304A;
            border-top: 2px solid #38BDF8;
            border-radius: 10px;
            padding: 12px 15px;
            min-height: 92px;
        }
        .kpi-label {
            color: #94A3B8;
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 4px;
        }
        .kpi-value {
            color: #F1F5F9;
            font-size: 1.65rem;
            font-weight: 700;
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
        }
        .kpi-sub {
            color: #38BDF8;
            font-size: 0.76rem;
            margin-top: 4px;
        }
        .kpi-sub-alert { color: #F87171; }
        .kpi-sub-amber { color: #FBBF24; }
        .kpi-sub-ok { color: #4ADE80; }
        .mission-banner {
            background: linear-gradient(135deg, #111827 0%, #141B2D 100%);
            border: 1px solid #23304A;
            border-left: 4px solid #38BDF8;
            border-radius: 10px;
            padding: 14px 18px;
            color: #E2E8F0;
            margin: 12px 0 14px 0;
        }
        .mission-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            flex-wrap: wrap;
            margin-bottom: 6px;
        }
        .mission-title {
            color: #38BDF8;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }
        .mission-text {
            margin: 0;
            font-size: 0.98rem;
            line-height: 1.48;
            color: #F1F5F9;
        }
        .badge {
            display: inline-block;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.70rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-right: 6px;
            letter-spacing: 0.04em;
            vertical-align: middle;
        }
        .badge-critical { background: #DC2626; }
        .badge-high { background: #EA580C; }
        .badge-hitl { background: #D97706; }
        .badge-ok { background: #16A34A; }
        .badge-lineage {
            background: #1E293B;
            color: #CBD5E1;
            border: 1px solid #334155;
        }
        .status-pill {
            display: inline-block;
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }
        .status-live {
            background: #064E3B;
            color: #6EE7B7;
            border: 1px solid #10B981;
        }
        .status-mock {
            background: #1E293B;
            color: #FDE68A;
            border: 1px solid #F59E0B;
        }
        .term-box {
            background: #070B14;
            border: 1px solid #1E293B;
            border-radius: 8px;
            padding: 10px 12px;
            overflow-y: auto;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.76rem;
            line-height: 1.5;
            color: #CBD5E1;
            white-space: pre-wrap;
            word-break: break-word;
        }
        .hud-strip {
            background: #070B14;
            border: 1px solid #23304A;
            border-left: 3px solid #38BDF8;
            border-radius: 6px;
            padding: 6px 12px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.78rem;
            color: #38BDF8;
            margin-bottom: 8px;
        }
        .qa-card {
            background: #141B2D;
            border: 1px solid #23304A;
            border-radius: 10px;
            padding: 12px 15px;
            margin-bottom: 10px;
        }
        .qa-user {
            border-left: 3px solid #38BDF8;
        }
        .qa-agent {
            border-left: 3px solid #4ADE80;
        }
        .empty-state {
            background: #141B2D;
            border: 1px dashed #334155;
            border-radius: 12px;
            padding: 28px 24px;
            text-align: center;
            color: #94A3B8;
            margin-top: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _line_color(line: str) -> str:
    """Color-code pipeline trace lines by tier/severity tag."""
    if "[T1 SKIP]" in line:
        return "#64748B"
    if "[T1 YOLO]" in line:
        return "#38BDF8"
    if "[T2 DONE]" in line:
        return "#4ADE80"
    if "[T2 FALLBACK]" in line or "[T2 RETRY]" in line:
        return "#FBBF24"
    if "[ALERT]" in line or "[T1 ALERT]" in line or "[T1 ANOM]" in line or "[T2 HITL" in line:
        return "#F87171"
    if "[T2 START]" in line or "[T2 VLM" in line:
        return "#93C5FD"
    if "[T3 " in line:
        return "#C084FC"
    return "#CBD5E1"


def _render_terminal_html(
    lines: list[str],
    *,
    height_px: int = 340,
    newest_first: bool = True,
) -> str:
    """Render a single clean scrollable monospace terminal div (no double scrollbars)."""
    ordered = list(reversed(lines)) if newest_first else lines
    if not ordered:
        body = '<div style="color:#64748B;">(waiting for pipeline events...)</div>'
    else:
        rows = [
            f'<div style="color:{_line_color(line)}; margin:1px 0;">{html.escape(line)}</div>'
            for line in ordered
        ]
        body = "".join(rows)
    return f'<div class="term-box" style="height:{height_px}px;">{body}</div>'


def _kpi_card(label: str, value: str, sub: str, sub_cls: str = "") -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-sub {sub_cls}">{html.escape(sub)}</div>'
        f'</div>'
    )


def _reset_db_file(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.exists():
            p.unlink()


def _format_objects(objects: list[Any]) -> str:
    if not objects:
        return "—"
    labels: list[str] = []
    for obj in objects:
        if isinstance(obj, dict):
            parts = [obj.get("color"), obj.get("make"), obj.get("model"), obj.get("label")]
            txt = " ".join(str(p) for p in parts if p).strip()
            if obj.get("display_name"):
                txt = str(obj["display_name"])
            if txt:
                labels.append(txt)
        else:
            labels.append(str(obj))
    return ", ".join(labels) if labels else "—"


def _discover_bundled_clips() -> list[Path]:
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    clips = sorted(
        p for p in CLIPS_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".avi"}
    )
    if not clips:
        clips = [ensure_bundled_sample_clip(DEFAULT_SAMPLE_CLIP)]
    return clips


def _create_live_console(*, unit_label: str = "Tick", video_mode: bool = False):
    """Create a live st.status console with optional 2-col video monitor + single-scroll terminal."""
    status_label = "Analyzing Drone Feed..." if video_mode else "Running Drone Analyst Pipeline..."
    status_box = st.status(status_label, expanded=True)
    frame_slot = None
    hud_slot = None

    with status_box:
        if video_mode:
            col_feed, col_log = st.columns([3, 2])
            with col_feed:
                frame_slot = st.empty()
                frame_slot.caption("Waiting for first sampled frame...")
            with col_log:
                progress_bar = st.progress(0.0, text=f"Initializing {unit_label.lower()} stream...")
                c_cols = st.columns(4)
                m_skip = c_cols[0].empty()
                m_yolo = c_cols[1].empty()
                m_vlm = c_cols[2].empty()
                m_alert = c_cols[3].empty()
                log_box = st.empty()
        else:
            hud_slot = st.empty()
            progress_bar = st.progress(0.0, text=f"Initializing {unit_label.lower()} stream...")
            c_cols = st.columns(4)
            m_skip = c_cols[0].empty()
            m_yolo = c_cols[1].empty()
            m_vlm = c_cols[2].empty()
            m_alert = c_cols[3].empty()
            log_box = st.empty()

    recent_lines: list[str] = []
    full_lines: list[str] = []
    last_jpeg: bytes | None = None
    skip_since_flush = 0
    throttle_every = 40 if unit_label == "Tick" else 1
    max_visible = 45

    def _render(evt: dict[str, Any]) -> None:
        idx = int(evt.get("index", 0))
        total = max(1, int(evt.get("total", 1)))
        frac = min(1.0, idx / total)
        progress_bar.progress(frac, text=f"{unit_label} {idx} / {total}")
        cnt = evt.get("counters") or {}
        m_skip.metric("Skipped", f"{cnt.get('skipped', 0):,}")
        m_yolo.metric("YOLO", f"{cnt.get('yolo_active', 0):,}")
        m_vlm.metric("VLM", f"{cnt.get('vlm_calls', 0):,}")
        m_alert.metric("Alerts", f"{cnt.get('alerts', 0):,}")

        if frame_slot is not None and last_jpeg is not None:
            frame_slot.image(
                last_jpeg,
                caption=f"Frame {idx}/{total} · {evt.get('timestamp', '')[11:19]} · {evt.get('zone', '')}",
                width="stretch",
            )
        elif hud_slot is not None:
            stage_label = str(evt.get("stage", "")).upper()
            ts_str = str(evt.get("timestamp", ""))[11:19] or "--:--:--"
            zone_str = str(evt.get("zone", "—"))
            hud_slot.markdown(
                f'<div class="hud-strip">TELEMETRY HUD | {html.escape(ts_str)} | '
                f'{html.escape(zone_str)} | {html.escape(stage_label)}</div>',
                unsafe_allow_html=True,
            )

        log_box.markdown(
            _render_terminal_html(recent_lines[-max_visible:], height_px=340, newest_first=True),
            unsafe_allow_html=True,
        )

    def on_event(evt: dict[str, Any]) -> None:
        nonlocal skip_since_flush, last_jpeg
        if evt.get("frame_jpeg"):
            last_jpeg = evt["frame_jpeg"]
        line = evt.get("message", "")
        if line:
            recent_lines.append(line)
            if len(recent_lines) > 200:
                del recent_lines[: len(recent_lines) - 200]
            if evt.get("stage") != "tier1_skip" or skip_since_flush == 0:
                full_lines.append(line)

        if evt.get("stage") == "tier1_skip":
            skip_since_flush += 1
            if skip_since_flush >= throttle_every or evt.get("index") == evt.get("total"):
                skip_since_flush = 0
                _render(evt)
        else:
            skip_since_flush = 0
            _render(evt)

    def finish(summary_label: str) -> tuple[list[str], bytes | None]:
        status_box.update(label=summary_label, state="complete", expanded=False)
        return full_lines, last_jpeg

    return on_event, finish


def _ensure_sim_run(
    bypass_cache: bool,
    force_run: bool,
    *,
    show_live_console: bool = False,
) -> dict[str, Any]:
    if force_run or not SIM_DB_PATH.exists():
        _reset_db_file(SIM_DB_PATH)
        on_event = None
        finish_fn = None
        if show_live_console:
            on_event, finish_fn = _create_live_console(unit_label="Tick", video_mode=False)
        with SecurityStore(SIM_DB_PATH) as store:
            summary = run_simulation(
                store=store,
                bypass_cache=bypass_cache,
                on_event=on_event,
            )
        if finish_fn is not None:
            trace, _ = finish_fn(
                f"Completed 24h Patrol · {summary.total_ticks:,} ticks · "
                f"{summary.tier2_escalations} VLM call(s) · {summary.alerts_created} alert(s)"
            )
            st.session_state["pipeline_trace"] = trace
            st.session_state["last_frame_jpeg"] = None
        return {
            "mode_label": MODE_SIM,
            "db_path": str(SIM_DB_PATH),
            "frames_processed": summary.total_ticks,
            "tier1_skipped": summary.tier1_skipped,
            "vlm_calls": summary.tier2_escalations,
            "cache_hits": summary.tier2_cache_hits,
            "has_thumbnails": False,
        }
    with SecurityStore(SIM_DB_PATH) as store:
        frames = store.get_frames(limit=2000)
        skipped = sum(1 for f in frames if f["tier1_status"] == "skipped")
        vlm_events = store.get_events(tier="tier2", limit=500)
        cache_hits = sum(1 for e in vlm_events if e.get("metadata", {}).get("cache_hit"))
    return {
        "mode_label": MODE_SIM,
        "db_path": str(SIM_DB_PATH),
        "frames_processed": len(frames),
        "tier1_skipped": skipped,
        "vlm_calls": len(vlm_events),
        "cache_hits": cache_hits,
        "has_thumbnails": False,
    }


def _run_video_mode(
    video_path: Path,
    *,
    mode_label: str,
    zone: str,
    sample_fps: float,
    motion_threshold: float,
    bypass_cache: bool,
) -> dict[str, Any]:
    _reset_db_file(VIDEO_DB_PATH)
    on_event, finish_fn = _create_live_console(unit_label="Frame", video_mode=True)
    with SecurityStore(VIDEO_DB_PATH) as store:
        summary = process_video_clip(
            video_path,
            store=store,
            zone=zone,
            sample_fps=sample_fps,
            motion_threshold=motion_threshold,
            use_yolo=True,
            bypass_cache=bypass_cache,
            on_event=on_event,
        )
    trace, last_jpeg = finish_fn(
        f"Completed Video Run · {summary.frames_processed} frame(s) · "
        f"{summary.tier2_escalations} VLM call(s) · {summary.alerts_created} alert(s)"
    )
    st.session_state["pipeline_trace"] = trace
    st.session_state["last_frame_jpeg"] = last_jpeg
    return {
        "mode_label": mode_label,
        "db_path": str(VIDEO_DB_PATH),
        "frames_processed": summary.frames_processed,
        "tier1_skipped": summary.tier1_skipped,
        "vlm_calls": summary.tier2_escalations,
        "cache_hits": summary.tier2_cache_hits,
        "has_thumbnails": summary.thumbnails_saved > 0,
        "duration_s": summary.duration_s,
        "wall_time_s": summary.wall_time_s,
    }


def main() -> None:
    _init_page()

    api_key_set = bool(os.getenv("GEMINI_API_KEY"))
    active_model = os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL

    # ------------------------------------------------------------------
    # Clean, Uncluttered Sidebar
    # ------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### 🛸 Drone Security Analyst")
        if api_key_set:
            st.markdown(
                f'<span class="status-pill status-live">● LIVE · {html.escape(active_model)}</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="status-pill status-mock">● OFFLINE MOCK · Deterministic</span>',
                unsafe_allow_html=True,
            )
        st.divider()

        mode = st.radio(
            "Mission Source",
            options=[MODE_SIM, MODE_BUNDLED, MODE_UPLOAD],
            index=0,
        )
        st.caption(MODE_CAPTIONS[mode])

        selected_clip: Path | None = None
        if mode == MODE_BUNDLED:
            clips = _discover_bundled_clips()
            if len(clips) == 1:
                selected_clip = clips[0]
                st.caption(f"Clip: `{selected_clip.name}`")
            else:
                clip_name = st.selectbox("Select Clip", [c.name for c in clips])
                selected_clip = next(c for c in clips if c.name == clip_name)

        uploaded_file = None
        if mode == MODE_UPLOAD:
            uploaded_file = st.file_uploader("Choose video file", type=["mp4", "mov", "avi"])

        is_video_mode = mode != MODE_SIM
        with st.expander("Advanced Pipeline Controls", expanded=False):
            video_zone = st.selectbox(
                "Video Patrol Zone",
                options=VIDEO_ZONE_OPTIONS,
                index=0,
                disabled=not is_video_mode,
                help="Consistent zone assigned to the entire continuous video clip.",
            )
            sample_fps = st.slider(
                "Sample FPS (Video Modes)",
                min_value=0.25,
                max_value=2.0,
                value=1.0,
                step=0.25,
                disabled=not is_video_mode,
                help="1.0 FPS recommended for short clips (<30s).",
            )
            motion_threshold = st.slider(
                "Motion Sensitivity (Threshold)",
                min_value=0.001,
                max_value=0.030,
                value=0.003,
                step=0.001,
                format="%.3f",
                disabled=not is_video_mode,
                help="Lower values catch small distant cars in wide aerial drone shots.",
            )
            bypass_cache = st.toggle(
                "Force Fresh VLM (Bypass Cache)",
                value=False,
                help="Skip SQLite vlm_cache lookup and re-run Tier 2 analysis.",
            )
            use_live_tier3 = st.toggle(
                "Live Gemini Mission Brief (Tier 3)",
                value=api_key_set,
                disabled=not api_key_set,
                help="Enabled automatically when GEMINI_API_KEY is set. Uses gemini-3.5-flash-lite with thinking_level='medium'.",
            )
            st.caption("Thinking levels · Tier 2: `low` · Tier 3: `medium`")

        run_clicked = st.button("Run / Refresh Analysis", type="primary", width="stretch")

    # ------------------------------------------------------------------
    # Auto-load 24h patrol on first visit or run selected mode
    # ------------------------------------------------------------------
    state_key = "active_run_meta"
    prev_mode = st.session_state.get("active_mode")

    if mode == MODE_SIM:
        if run_clicked or prev_mode != mode or state_key not in st.session_state:
            st.session_state[state_key] = _ensure_sim_run(
                bypass_cache=bypass_cache,
                force_run=run_clicked or (bypass_cache and prev_mode == mode),
                show_live_console=run_clicked or (bypass_cache and prev_mode == mode) or not SIM_DB_PATH.exists(),
            )
            st.session_state["active_mode"] = mode
    elif mode == MODE_BUNDLED:
        assert selected_clip is not None
        prev_clip = st.session_state.get("active_clip_name")
        if run_clicked or prev_mode != mode or prev_clip != selected_clip.name or state_key not in st.session_state:
            st.session_state[state_key] = _run_video_mode(
                selected_clip,
                mode_label=f"Bundled Clip: {selected_clip.name}",
                zone=video_zone,
                sample_fps=sample_fps,
                motion_threshold=motion_threshold,
                bypass_cache=bypass_cache,
            )
            st.session_state["active_mode"] = mode
            st.session_state["active_clip_name"] = selected_clip.name
    else:
        if uploaded_file is None:
            st.title("Drone Security Analyst Command Center")
            st.markdown(
                """
                <div class="empty-state">
                    <h3 style="color:#E2E8F0; margin-bottom:8px;">No Custom Video Uploaded Yet</h3>
                    <p style="margin:0;">Upload an <code>.mp4</code>, <code>.mov</code>, or <code>.avi</code> clip
                    in the sidebar and click <strong>Run / Refresh Analysis</strong>.<br>
                    Or switch to <strong>24-Hour Simulated Patrol</strong> or <strong>Bundled Drone/Security Clips</strong> for an instant demo.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return
        if run_clicked or prev_mode != mode:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix or ".mp4") as tmp:
                tmp.write(uploaded_file.getbuffer())
                tmp_path = Path(tmp.name)
            try:
                st.session_state[state_key] = _run_video_mode(
                    tmp_path,
                    mode_label=f"Uploaded: {uploaded_file.name}",
                    zone=video_zone,
                    sample_fps=sample_fps,
                    motion_threshold=motion_threshold,
                    bypass_cache=bypass_cache,
                )
                st.session_state["active_mode"] = mode
            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)

    run_meta = st.session_state[state_key]
    db_path = Path(run_meta["db_path"])

    store = SecurityStore(db_path)
    try:
        tier3 = Tier3AnalystAgent(
            store,
            thinking_level="medium",
            use_llm=use_live_tier3 and api_key_set,
        )
        stats = store.get_stats()
        alerts = store.get_alerts(limit=500)
        events = store.get_events(limit=1000)
        telemetry_rows = store.get_telemetry(limit=2000)
        frames = store.get_frames(limit=2000)
        frame_by_id = {f["id"]: f for f in frames}
        event_date = frames[0]["captured_at"][:10] if frames else None
        brief_cache_key = (
            str(db_path),
            len(events),
            len(alerts),
            stats["hitl_pending"],
            bool(use_live_tier3 and api_key_set),
        )
        if st.session_state.get("cached_brief_key") == brief_cache_key and "cached_brief" in st.session_state:
            brief = st.session_state["cached_brief"]
        else:
            brief = tier3.generate_mission_brief(event_date=event_date)
            st.session_state["cached_brief_key"] = brief_cache_key
            st.session_state["cached_brief"] = brief

        # --------------------------------------------------------------
        # Header & Bordered Top KPI Bar
        # --------------------------------------------------------------
        st.title("Drone Security Analyst Command Center")
        meta_parts = [f"Source: **{run_meta['mode_label']}**"]
        if run_meta.get("duration_s"):
            meta_parts.append(f"Duration: **{run_meta['duration_s']}s**")
        if run_meta.get("wall_time_s"):
            meta_parts.append(f"Latency: **{run_meta['wall_time_s']}s**")
        st.caption(" · ".join(meta_parts))

        frames_n = max(1, int(run_meta["frames_processed"]))
        skipped_n = int(run_meta["tier1_skipped"])
        skipped_pct = (skipped_n / frames_n) * 100.0
        vlm_calls = int(run_meta["vlm_calls"])
        cache_hits = int(run_meta["cache_hits"])

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.markdown(
            _kpi_card("Frames / Ticks", f"{run_meta['frames_processed']:,}", "Ingested into SQLite"),
            unsafe_allow_html=True,
        )
        k2.markdown(
            _kpi_card("Tier-1 Skipped", f"{skipped_pct:.1f}%", f"{skipped_n:,} filtered by motion gate", "kpi-sub-ok"),
            unsafe_allow_html=True,
        )
        k3.markdown(
            _kpi_card("VLM Calls", f"{vlm_calls}", f"{cache_hits} SQLite cache hit(s)"),
            unsafe_allow_html=True,
        )
        k4.markdown(
            _kpi_card(
                "Active Alerts",
                f"{stats['alerts']}",
                f"{stats['critical_alerts']} CRITICAL" if stats["critical_alerts"] else "No critical alerts",
                "kpi-sub-alert" if stats["critical_alerts"] else "kpi-sub-ok",
            ),
            unsafe_allow_html=True,
        )
        k5.markdown(
            _kpi_card(
                "HITL Pending",
                f"{stats['hitl_pending']}",
                "Awaiting human review" if stats["hitl_pending"] else "Queue clear",
                "kpi-sub-amber" if stats["hitl_pending"] else "kpi-sub-ok",
            ),
            unsafe_allow_html=True,
        )

        # --------------------------------------------------------------
        # AI Mission Brief Banner with Status & Source Pills
        # --------------------------------------------------------------
        high_count = sum(1 for a in alerts if a["severity"] == "HIGH")
        source_pill = (
            '<span class="badge" style="background:#0284C7;">✨ Live Gemini</span>'
            if brief.summary_source == "live_gemini"
            else '<span class="badge" style="background:#475569;">Offline Fallback</span>'
        )
        pills = [source_pill]
        if stats["critical_alerts"]:
            pills.append(f'<span class="badge badge-critical">{stats["critical_alerts"]} CRITICAL</span>')
        if high_count:
            pills.append(f'<span class="badge badge-high">{high_count} HIGH</span>')
        if stats["hitl_pending"]:
            pills.append(f'<span class="badge badge-hitl">{stats["hitl_pending"]} HITL</span>')
        if len(pills) == 1:
            pills.append('<span class="badge badge-ok">OK · ALL CLEAR</span>')

        error_caption = (
            f'<div style="color:#FBBF24; font-size:0.74rem; margin-top:6px;">'
            f'Fallback reason: {html.escape(brief.summary_error)}</div>'
            if brief.summary_source != "live_gemini" and brief.summary_error
            else ""
        )

        st.markdown(
            f"""
            <div class="mission-banner">
                <div class="mission-head">
                    <span class="mission-title">AI Mission Brief · Tier 3 Cross-Frame Synthesis</span>
                    <span>{''.join(pills)}</span>
                </div>
                <p class="mission-text">{html.escape(brief.one_sentence_summary)}</p>
                {error_caption}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if brief.recommended_actions:
            with st.expander("Prioritized Recommended Actions", expanded=False):
                for action in brief.recommended_actions:
                    st.markdown(f"- {action}")

        # Persisted Last Mission Feed & Trace (single scrollable div, no double scrollbars)
        persisted_trace = st.session_state.get("pipeline_trace")
        persisted_frame = st.session_state.get("last_frame_jpeg")
        if persisted_trace or persisted_frame:
            trace_count = len(persisted_trace) if persisted_trace else 0
            with st.expander(f"Last Mission Feed & Trace ({trace_count} events)", expanded=False):
                if persisted_frame:
                    c_last_img, c_last_log = st.columns([3, 2])
                    with c_last_img:
                        st.image(persisted_frame, caption="Final Annotated Frame", width="stretch")
                    with c_last_log:
                        st.markdown(
                            _render_terminal_html(persisted_trace or [], height_px=340, newest_first=True),
                            unsafe_allow_html=True,
                        )
                else:
                    st.markdown(
                        _render_terminal_html(persisted_trace or [], height_px=340, newest_first=True),
                        unsafe_allow_html=True,
                    )

        # --------------------------------------------------------------
        # 5 Tabs
        # --------------------------------------------------------------
        tab_alerts, tab_logs, tab_search, tab_chat, tab_bench = st.tabs(
            [
                "Alerts & HITL Queue",
                "Event Logs & Telemetry HUD",
                "Frame-by-Frame Index Search",
                "Follow-up Q&A Chat",
                "Scale & A/B Benchmarks",
            ]
        )

        # --- Tab 1: Alerts & HITL Queue ---
        with tab_alerts:
            c_sev, c_hitl = st.columns([2.5, 1])
            sev_filter = c_sev.multiselect(
                "Filter by Severity",
                options=["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"],
                default=["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"],
            )
            only_pending = c_hitl.checkbox("Pending HITL Only", value=False)

            filtered_alerts = [
                a
                for a in alerts
                if a["severity"] in sev_filter
                and (not only_pending or (a["hitl_required"] and a["hitl_status"] == "pending"))
            ]

            if not filtered_alerts:
                st.success("No alerts match the current filter.")
            else:
                with st.container(height=460):
                    for alert in filtered_alerts:
                        sev = alert["severity"]
                        sev_color = SEVERITY_COLORS.get(sev, "#64748b")
                        meta = alert.get("metadata") or {}
                        escalated_from = meta.get("escalated_from")

                        lineage_html = (
                            f'<span class="badge badge-lineage">LINEAGE: {html.escape(str(escalated_from))}</span>'
                            if escalated_from
                            else ""
                        )
                        hitl_badge_color = {
                            "pending": "#D97706",
                            "approved": "#16A34A",
                            "dismissed": "#64748B",
                            "not_required": "#334155",
                        }.get(alert["hitl_status"], "#334155")

                        with st.container(border=True):
                            top_l, top_r = st.columns([3.6, 1.4])
                            with top_l:
                                st.markdown(
                                    f'<span class="badge" style="background:{sev_color};">{sev}</span>'
                                    f'<span class="badge" style="background:{hitl_badge_color};">'
                                    f'HITL: {alert["hitl_status"].upper()}</span>'
                                    f'{lineage_html}'
                                    f'<strong>{html.escape(alert["title"])}</strong>',
                                    unsafe_allow_html=True,
                                )
                                st.write(
                                    f"**{alert['timestamp']}** · Zone: `{alert['zone']}` · "
                                    f"Rule: `{alert.get('rule_id') or '—'}`"
                                )
                                st.write(alert["description"])
                                if alert.get("recommended_action"):
                                    st.caption(f"Recommended action: {alert['recommended_action']}")

                            with top_r:
                                if alert["hitl_required"]:
                                    if st.button(
                                        "Approve",
                                        key=f"approve_{alert['id']}",
                                        type="primary",
                                        disabled=alert["hitl_status"] == "approved",
                                        width="stretch",
                                    ):
                                        store.resolve_hitl_alert(alert["id"], "approved")
                                        st.rerun()
                                    if st.button(
                                        "Dismiss",
                                        key=f"dismiss_{alert['id']}",
                                        disabled=alert["hitl_status"] == "dismissed",
                                        width="stretch",
                                    ):
                                        store.resolve_hitl_alert(alert["id"], "dismissed")
                                        st.rerun()
                                else:
                                    st.caption("No HITL action required.")

        # --- Tab 2: Event Logs & Telemetry HUD ---
        with tab_logs:
            if brief.repeat_visitors:
                for rv in brief.repeat_visitors:
                    st.warning(f"🔁 **Repeat Visitor Detected:** {rv.summary}")

            zones = sorted({e["zone"] for e in events})
            tiers = sorted({e["tier"] for e in events})
            f1, f2, f3 = st.columns(3)
            sel_zone = f1.selectbox("Zone", ["All"] + zones)
            sel_tier = f2.selectbox("Tier", ["All"] + tiers)
            sel_type = f3.text_input("Event Type Contains", "")

            tel_by_frame = {t["frame_id"]: t for t in telemetry_rows if t.get("frame_id") is not None}
            log_rows = []
            for ev in events:
                if sel_zone != "All" and ev["zone"] != sel_zone:
                    continue
                if sel_tier != "All" and ev["tier"] != sel_tier:
                    continue
                if sel_type.strip() and sel_type.strip().lower() not in ev["event_type"].lower():
                    continue
                tel = tel_by_frame.get(ev.get("frame_id"), {})
                meta = ev.get("metadata") or {}
                temporal_note = meta.get("motion_intent") or meta.get("temporal_note") or "—"
                log_rows.append(
                    {
                        "Timestamp": ev["timestamp"],
                        "Zone": ev["zone"],
                        "Alt (m)": tel.get("altitude_m"),
                        "Battery (%)": tel.get("battery_pct"),
                        "Tier": ev["tier"].upper(),
                        "Type": ev["event_type"],
                        "Objects": _format_objects(ev.get("objects", [])),
                        "Conf": round(ev["confidence"], 2) if ev.get("confidence") is not None else None,
                        "Motion Intent / Temporal": temporal_note,
                        "Summary": ev["summary"],
                    }
                )

            if log_rows:
                st.dataframe(pd.DataFrame(log_rows), width="stretch", height=380, hide_index=True)
            else:
                st.info("No events match the selected filters.")

            if telemetry_rows:
                st.subheader("Telemetry HUD — Altitude & Motion Profile")
                tel_df = pd.DataFrame(telemetry_rows)
                motion_map = {f["id"]: f["motion_score"] for f in frames}
                tel_df["motion_score"] = tel_df["frame_id"].map(motion_map).fillna(0.0)
                chart_df = tel_df[["timestamp", "altitude_m", "motion_score"]].copy()
                if len(chart_df) > 200:
                    step = max(1, len(chart_df) // 200)
                    chart_df = chart_df.iloc[::step]
                chart_df = chart_df.set_index("timestamp")
                ch1, ch2 = st.columns(2)
                with ch1:
                    st.caption("Drone Altitude (m)")
                    st.line_chart(chart_df[["altitude_m"]])
                with ch2:
                    st.caption("Tier-1 Motion Score")
                    st.area_chart(chart_df[["motion_score"]])

        # --- Tab 3: Frame-by-Frame Index Search (FTS5) ---
        with tab_search:
            sc1, sc2, sc3 = st.columns([2.2, 1, 1.3])
            query = sc1.text_input(
                "FTS5 Index Search",
                placeholder='e.g. "blue truck", "Ford F150", "smoke", "loitering"',
            )
            zone_opts = ["All"] + sorted({f["zone"] for f in frames})
            search_zone = sc2.selectbox("Search Zone", zone_opts)
            hour_range = sc3.slider("Time Window (Hour)", 0, 23, (0, 23))

            matched = store.search_events(query.strip(), limit=50) if query.strip() else events[:60]
            results = []
            for ev in matched:
                if search_zone != "All" and ev["zone"] != search_zone:
                    continue
                try:
                    hr = int(ev["timestamp"][11:13])
                except (ValueError, IndexError):
                    hr = 0
                if not (hour_range[0] <= hr <= hour_range[1]):
                    continue
                results.append(ev)

            st.caption(f"Showing **{len(results)}** indexed frame/event match(es).")
            if not results:
                st.info("No matching frames found in the FTS5 index.")
            else:
                index_rows = [
                    {
                        "Timestamp": ev["timestamp"],
                        "Zone": ev["zone"],
                        "Tier": ev["tier"].upper(),
                        "Type": ev["event_type"],
                        "Objects": _format_objects(ev.get("objects", [])),
                        "Temporal / Intent": (ev.get("metadata") or {}).get("motion_intent") or "—",
                        "Summary": ev["summary"],
                    }
                    for ev in results
                ]
                st.dataframe(pd.DataFrame(index_rows), width="stretch", height=380, hide_index=True)

                thumb_items = [
                    (ev, frame_by_id.get(ev.get("frame_id"), {}))
                    for ev in results
                    if (frame_by_id.get(ev.get("frame_id"), {}).get("image_path")
                        and Path(frame_by_id[ev["frame_id"]]["image_path"]).exists())
                ]
                if thumb_items:
                    st.markdown("#### Annotated Keyframe Previews")
                    cols = st.columns(3)
                    for i, (ev, fr) in enumerate(thumb_items[:12]):
                        with cols[i % 3]:
                            st.image(
                                fr["image_path"],
                                caption=f"{ev['timestamp'][11:19]} · {ev['zone']} · {ev['event_type']}",
                                width="stretch",
                            )

        # --- Tab 4: Follow-up Q&A Chat (no st.chat_input clipping!) ---
        with tab_chat:
            chat_key = f"chat_history_{run_meta['db_path']}"
            if chat_key not in st.session_state:
                st.session_state[chat_key] = []

            st.write("Ask follow-up questions grounded in SQLite FTS5 logs and Tier 3 cross-frame reasoning:")
            sq_cols = st.columns(len(SAMPLE_QUESTIONS))
            queued_prompt = None
            for col, q_text in zip(sq_cols, SAMPLE_QUESTIONS):
                if col.button(q_text, key=f"sq_{q_text}", width="stretch"):
                    queued_prompt = q_text

            with st.form(key="qa_form", clear_on_submit=True):
                q_col, b_col = st.columns([5, 1])
                typed_prompt = q_col.text_input(
                    "Question",
                    placeholder="Ask about vehicles, cyclists, smoke anomalies, loitering, or alerts...",
                    label_visibility="collapsed",
                )
                ask_submitted = b_col.form_submit_button("Ask", type="primary", width="stretch")

            prompt_to_run = queued_prompt or (typed_prompt.strip() if ask_submitted and typed_prompt.strip() else None)
            if prompt_to_run:
                st.session_state[chat_key].append({"role": "user", "content": prompt_to_run})
                qa = tier3.answer_question(prompt_to_run)
                st.session_state[chat_key].append(
                    {
                        "role": "assistant",
                        "content": qa["answer"],
                        "citations": qa.get("citations", []),
                        "fts_query": qa.get("fts_query", ""),
                        "grounded": qa.get("grounded", False),
                    }
                )
                st.rerun()

            if not st.session_state[chat_key]:
                st.info("No Q&A messages yet. Click a sample question above or type a question and press **Ask**.")
            else:
                for msg in reversed(st.session_state[chat_key]):
                    role_cls = "qa-user" if msg["role"] == "user" else "qa-agent"
                    role_label = "OPERATOR" if msg["role"] == "user" else "TIER 3 ANALYST"
                    meta_line = ""
                    if msg.get("fts_query"):
                        meta_line = (
                            f'<div style="color:#64748B; font-size:0.75rem; margin-top:6px;">'
                            f'FTS5: <code>{html.escape(str(msg["fts_query"]))}</code> · '
                            f'Grounded: <code>{msg.get("grounded", True)}</code></div>'
                        )
                    st.markdown(
                        f'<div class="qa-card {role_cls}">'
                        f'<div style="color:#94A3B8; font-size:0.70rem; font-weight:700; letter-spacing:0.06em; margin-bottom:4px;">{role_label}</div>'
                        f'<div style="color:#F1F5F9; line-height:1.48;">{html.escape(msg["content"])}</div>'
                        f'{meta_line}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    if msg.get("citations"):
                        with st.expander(f"Citations ({len(msg['citations'])})"):
                            for c in msg["citations"]:
                                st.markdown(f"- **{c['timestamp']}** @ `{c['zone']}` (`{c['event_type']}`): {c['summary']}")

        # --- Tab 5: Scale & A/B Benchmarks ---
        with tab_bench:
            bh1, bh2 = st.columns([3.5, 1])
            bh1.subheader("Reproducible A/B Benchmarks")
            if bh2.button("Re-run Benchmarks", width="stretch"):
                with st.spinner("Running Benchmark A & Benchmark B..."):
                    run_all_benchmarks(DEFAULT_BENCHMARK_PATH)
                st.rerun()

            if not DEFAULT_BENCHMARK_PATH.exists():
                run_all_benchmarks(DEFAULT_BENCHMARK_PATH)

            bench = json.loads(DEFAULT_BENCHMARK_PATH.read_text(encoding="utf-8"))
            ba = bench["benchmark_a"]
            bb = bench["benchmark_b"]
            st.caption(
                f"Generated: `{bench['generated_at']}` · Dataset: **{ba['dataset']}** · "
                f"Tier 2 thinking=`{ba['assumptions']['tier2_thinking_level']}` · "
                f"Tier 3 thinking=`{ba['assumptions']['tier3_thinking_level']}`"
            )

            bm1, bm2, bm3, bm4 = st.columns(4)
            bm1.markdown(_kpi_card("VLM Call Reduction", f"{ba['savings']['vlm_call_reduction_pct']:.2f}%", "Tier-1 filtered", "kpi-sub-ok"), unsafe_allow_html=True)
            bm2.markdown(_kpi_card("Cost Savings", f"{ba['savings']['cost_savings_pct']:.2f}%", "Token bill drop", "kpi-sub-ok"), unsafe_allow_html=True)
            bm3.markdown(_kpi_card("API Speedup", f"{ba['savings']['speedup_factor_api']}×", "Projected round-trips"), unsafe_allow_html=True)
            bm4.markdown(_kpi_card("100-Drone Monthly Saved", f"${ba['savings']['fleet_monthly_usd_saved']:,.2f}", "30-day fleet scale", "kpi-sub-ok"), unsafe_allow_html=True)

            st.markdown("#### Benchmark A — Cost & Latency (Naive Per-Frame VLM vs. Cascaded ML+VLM)")
            comp_df = pd.DataFrame(
                [
                    {
                        "Pipeline": "Naive Per-Frame VLM",
                        "Frames": ba["naive_per_frame_vlm"]["frames_processed"],
                        "VLM Calls": ba["naive_per_frame_vlm"]["vlm_calls"],
                        "Est. Daily Cost ($)": ba["naive_per_frame_vlm"]["est_daily_cost_usd"],
                        "100-Drone Monthly ($)": ba["naive_per_frame_vlm"]["est_100_drone_monthly_usd"],
                        "Projected API Latency (s)": ba["naive_per_frame_vlm"]["projected_api_latency_s"],
                        "GT Recall (%)": ba["naive_per_frame_vlm"]["ground_truth_recall_pct"],
                    },
                    {
                        "Pipeline": "Cascaded ML+VLM (Ours)",
                        "Frames": ba["cascaded_ml_vlm"]["frames_processed"],
                        "VLM Calls": ba["cascaded_ml_vlm"]["vlm_calls"],
                        "Est. Daily Cost ($)": ba["cascaded_ml_vlm"]["est_daily_cost_usd"],
                        "100-Drone Monthly ($)": ba["cascaded_ml_vlm"]["est_100_drone_monthly_usd"],
                        "Projected API Latency (s)": ba["cascaded_ml_vlm"]["projected_api_latency_s"],
                        "GT Recall (%)": ba["cascaded_ml_vlm"]["ground_truth_recall_pct"],
                    },
                ]
            )
            st.dataframe(comp_df, width="stretch", height=130, hide_index=True)

            bc1, bc2 = st.columns(2)
            with bc1:
                st.caption("VLM Calls per 24h Patrol")
                st.bar_chart(comp_df.set_index("Pipeline")[["VLM Calls"]])
            with bc2:
                st.caption("100-Drone Fleet Monthly Cost ($ USD)")
                st.bar_chart(comp_df.set_index("Pipeline")[["100-Drone Monthly ($)"]])

            st.markdown("#### Benchmark B — Reasoning (Stateless Single-Frame vs. Stateful Cross-Frame Memory)")
            st.write(
                f"Stateless recall: **{bb['stateless_score']} ({bb['stateless_recall_pct']}%)** → "
                f"Stateful Cross-Frame recall: **{bb['stateful_score']} ({bb['stateful_recall_pct']}%)**"
            )
            b_rows = [
                {
                    "Ground-Truth Capability": c["capability"],
                    "Stateless Single-Frame": "✅ Detected" if c["stateless_detected"] else "❌ Missed",
                    "Stateful Cross-Frame": "✅ Detected" if c["stateful_detected"] else "❌ Missed",
                    "Why It Matters": c["why"],
                }
                for c in bb["capabilities"]
            ]
            st.dataframe(pd.DataFrame(b_rows), width="stretch", height=220, hide_index=True)
    finally:
        store.close()


if __name__ == "__main__":
    main()
