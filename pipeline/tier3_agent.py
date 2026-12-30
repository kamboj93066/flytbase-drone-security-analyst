"""Tier 3 cross-frame reasoning agent grounded in SQLite + FTS5 logs."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, Field

from pipeline.storage import SecurityStore

DEFAULT_TIER3_MODEL = "gemini-3.5-flash-lite"
FALLBACK_TIER3_MODEL = "gemini-3.8-flash"
DEFAULT_TIER3_THINKING_LEVEL = "medium"
DEFAULT_TIER3_TIMEOUT_MS = 15_000


def _is_daily_quota_error(exc: Exception) -> bool:
    low = str(exc).lower()
    if "perday" in low or "per_day" in low or "daily quota" in low or "requests per day" in low:
        return True
    match = re.search(r"retrydelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)\s*s", low)
    if match:
        try:
            if float(match.group(1)) > 60.0:
                return True
        except ValueError:
            pass
    return False


def _is_unavailable_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code in (503, 504):
        return True
    low = str(exc).lower()
    return any(
        tok in low
        for tok in ("503", "504", "unavailable", "deadline_exceeded", "high demand", "overloaded")
    )


class _MissionBriefPayload(BaseModel):
    """Structured Tier-3 mission brief response payload."""

    summary: str = Field(
        description="ONE natural, descriptive sentence summarizing what actually happened in the video/patrol."
    )
    recommendations: list[str] = Field(
        default_factory=list,
        description="Up to 4 concise, prioritized operational recommendations.",
    )


def _sanitized_brief_schema() -> dict[str, Any]:
    raw = _MissionBriefPayload.model_json_schema()

    def _strip(node: Any) -> Any:
        if isinstance(node, list):
            return [_strip(x) for x in node]
        if not isinstance(node, dict):
            return node
        return {
            k: _strip(v)
            for k, v in node.items()
            if k not in {"additionalProperties", "$defs", "title", "default"}
        }

    return _strip(raw)

_STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "did",
    "do",
    "does",
    "what",
    "when",
    "where",
    "who",
    "which",
    "how",
    "many",
    "any",
    "there",
    "about",
    "tell",
    "me",
    "show",
    "find",
    "list",
    "in",
    "on",
    "at",
    "of",
    "to",
    "for",
    "with",
    "by",
    "from",
    "today",
    "night",
    "happened",
    "happen",
    "seen",
    "see",
}

_SYNONYM_MAP: dict[str, list[str]] = {
    "truck": ["truck", "f150", "ford", "vehicle"],
    "pickup": ["truck", "f150", "ford", "vehicle"],
    "car": ["car", "vehicle", "ford", "f150"],
    "repeat": ["repeat", "twice", "entered", "vehicle"],
    "twice": ["repeat", "twice", "f150"],
    "smoke": ["smoke", "plume", "anomaly", "fire"],
    "fire": ["fire", "smoke", "anomaly"],
    "loiter": ["loitering", "loiter", "person", "gate"],
    "loitering": ["loitering", "loiter", "person", "gate"],
    "blur": ["blur", "blurry", "hitl", "low"],
    "blurry": ["blur", "blurry", "hitl", "uncertain"],
    "review": ["hitl", "review", "blurry", "anomaly"],
}


def _count_word(n: int) -> str:
    return {1: "once", 2: "twice"}.get(n, f"{n} times")


def _extract_search_terms(question: str) -> str:
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9_]+", question or "")]
    expanded: list[str] = []
    for tok in tokens:
        if tok in _STOPWORDS:
            continue
        expanded.append(tok)
        for syn in _SYNONYM_MAP.get(tok, []):
            if syn not in expanded:
                expanded.append(syn)
    return " ".join(expanded)


@dataclass(slots=True)
class RepeatVisitorFinding:
    """Cross-frame finding representing an entity observed multiple times in one day."""

    entity_key: str
    display_name: str
    label: str
    visit_count: int
    event_date: str
    zones: list[str]
    timestamps: list[str]
    summary: str


@dataclass(slots=True)
class MissionBrief:
    """Executive summary and action plan synthesized by Tier 3."""

    event_date: str | None
    total_frames: int
    total_events: int
    total_alerts: int
    critical_alerts: int
    hitl_pending: int
    repeat_visitors: list[RepeatVisitorFinding] = field(default_factory=list)
    one_sentence_summary: str = ""
    recommended_actions: list[str] = field(default_factory=list)
    summary_source: str = "offline_fallback"  # "live_gemini" | "offline_fallback"
    summary_error: str | None = None


class Tier3AnalystAgent:
    """Synthesizes repeat-visitor patterns, mission briefs, actions, and FTS5-grounded QA."""

    def __init__(
        self,
        store: SecurityStore,
        *,
        api_key: str | None = None,
        model_name: str | None = None,
        thinking_level: str = DEFAULT_TIER3_THINKING_LEVEL,
        use_llm: bool | None = None,
        genai_client: Any = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.store = store
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        self.model_name = model_name or os.getenv("GEMINI_MODEL") or DEFAULT_TIER3_MODEL
        self.thinking_level = thinking_level
        self._client = genai_client
        self._sleep = sleep_fn
        # Default to live Gemini whenever an API key or injected client is present
        if use_llm is None:
            self.use_llm = bool(self.api_key) or self._client is not None
        else:
            self.use_llm = use_llm

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai
            from google.genai import types

            http_opts = types.HttpOptions(timeout=DEFAULT_TIER3_TIMEOUT_MS)
            self._client = (
                genai.Client(api_key=self.api_key, http_options=http_opts)
                if self.api_key
                else genai.Client(http_options=http_opts)
            )
        return self._client

    def _llm_synthesize_brief(self, prompt: str) -> tuple[_MissionBriefPayload | None, str | None]:
        """Call gemini-3.5-flash-lite with 15s timeout and 503/504 retry + gemini-3.8-flash fallback."""
        if not self.use_llm or (not self.api_key and self._client is None):
            return None, "GEMINI_API_KEY unset"

        from google.genai import types

        client = self._get_client()
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_sanitized_brief_schema(),
            thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level),
        )

        # Sequence: primary -> (on 503/504) sleep 2s + retry primary -> (on 503/504) fallback model
        attempts_plan: list[tuple[str, float]] = [
            (self.model_name, 0.0),
            (self.model_name, 2.0),
        ]
        if self.model_name != FALLBACK_TIER3_MODEL:
            attempts_plan.append((FALLBACK_TIER3_MODEL, 0.0))

        last_reason = "unknown error"
        for idx, (model, delay_s) in enumerate(attempts_plan):
            if delay_s > 0.0:
                self._sleep(delay_s)
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=config,
                )
                raw_text = (getattr(response, "text", None) or "").strip()
                if not raw_text:
                    last_reason = f"Empty response text from {model}"
                    print(f"[T3 BRIEF FALLBACK] {last_reason}", flush=True)
                    return None, last_reason
                try:
                    return _MissionBriefPayload.model_validate_json(raw_text), None
                except Exception:
                    return _MissionBriefPayload(summary=raw_text, recommendations=[]), None
            except Exception as exc:
                last_reason = f"{type(exc).__name__}: {exc}"
                if _is_daily_quota_error(exc):
                    print(f"[T3 BRIEF FALLBACK] Daily quota exhausted: {last_reason}", flush=True)
                    return None, last_reason
                if _is_unavailable_error(exc) and idx < len(attempts_plan) - 1:
                    next_model = attempts_plan[idx + 1][0]
                    print(f"[T3 BRIEF RETRY] {last_reason} -> next={next_model}", flush=True)
                    continue
                print(f"[T3 BRIEF FALLBACK] {last_reason}", flush=True)
                return None, last_reason

        return None, last_reason

    def detect_repeat_visitors(
        self,
        event_date: str | None = None,
        min_visits: int = 2,
        visit_cooldown_seconds: int = 600,
    ) -> list[RepeatVisitorFinding]:
        rows = self.store.get_repeat_entities(
            event_date=event_date,
            min_visits=min_visits,
            visit_cooldown_seconds=visit_cooldown_seconds,
        )
        findings: list[RepeatVisitorFinding] = []
        for row in rows:
            times = [ts[11:16] if len(ts) >= 16 else ts for ts in row["timestamps"]]
            visits_detail = ", ".join(
                f"{t} at {z}" for t, z in zip(times, row["zones"])
            )
            freq = _count_word(row["visit_count"])
            summary = f"{row['display_name']} entered {freq} today ({visits_detail})."
            findings.append(
                RepeatVisitorFinding(
                    entity_key=row["entity_key"],
                    display_name=row["display_name"],
                    label=row["label"],
                    visit_count=row["visit_count"],
                    event_date=row["event_date"],
                    zones=row["zones"],
                    timestamps=row["timestamps"],
                    summary=summary,
                )
            )
        return findings

    def sync_repeat_visitor_insights(
        self,
        event_date: str | None = None,
        min_visits: int = 2,
        visit_cooldown_seconds: int = 600,
    ) -> list[RepeatVisitorFinding]:
        """Detect repeat visitors and persist deduplicated Tier 3 events & alerts."""
        findings = self.detect_repeat_visitors(
            event_date=event_date,
            min_visits=min_visits,
            visit_cooldown_seconds=visit_cooldown_seconds,
        )
        existing_events = self.store.get_events(
            tier="tier3",
            event_type="repeat_visitor",
            date_prefix=event_date,
            limit=500,
        )
        existing_keys = {
            (e["timestamp"][:10], e["metadata"].get("entity_key"))
            for e in existing_events
        }

        for finding in findings:
            key = (finding.event_date, finding.entity_key)
            if key in existing_keys:
                continue
            latest_ts = finding.timestamps[-1] if finding.timestamps else f"{finding.event_date}T23:59:00"
            latest_zone = finding.zones[-1] if finding.zones else "unknown"
            event_id = self.store.log_event(
                timestamp=latest_ts,
                zone=latest_zone,
                tier="tier3",
                event_type="repeat_visitor",
                summary=finding.summary,
                objects=[{"label": finding.label, "display_name": finding.display_name}],
                confidence=0.92,
                metadata={
                    "entity_key": finding.entity_key,
                    "visit_count": finding.visit_count,
                    "timestamps": finding.timestamps,
                    "zones": finding.zones,
                },
            )
            self.store.create_alert(
                timestamp=latest_ts,
                zone=latest_zone,
                severity="MEDIUM",
                alert_type="repeat_visitor",
                title=f"Repeat visitor: {finding.display_name}",
                description=finding.summary,
                hitl_required=False,
                recommended_action=(
                    f"Confirm whether {finding.display_name} is authorized for repeat access."
                ),
                rule_id="TIER3_REPEAT_VISITOR",
                event_id=event_id,
                metadata={"entity_key": finding.entity_key, "visit_count": finding.visit_count},
            )
            existing_keys.add(key)

        return findings

    def generate_mission_brief(self, event_date: str | None = None) -> MissionBrief:
        stats = self.store.get_stats()
        alerts = self.store.get_alerts(date_prefix=event_date, limit=500)
        events = self.store.get_events(date_prefix=event_date, limit=1000)
        repeats = self.detect_repeat_visitors(event_date=event_date)

        critical_alerts = [a for a in alerts if a["severity"] == "CRITICAL"]
        anomaly_alerts = [
            a
            for a in alerts
            if a["alert_type"] in ("closed_vocab_anomaly", "smoke_anomaly", "smoke", "fire")
            or a.get("metadata", {}).get("escalated_from") == "tier1_closed_vocab_anomaly"
        ]
        hitl_pending = [a for a in alerts if a["hitl_required"] and a["hitl_status"] == "pending"]

        # Build a content-aware 1-sentence offline summary from actual events & incidents
        # (never robotic frame/alert counts or generic templates like 'hitl review occurred')
        highlights: list[str] = []
        seen_entities: list[str] = []
        for ev in events:
            for obj in ev.get("objects") or []:
                if isinstance(obj, dict):
                    parts = [obj.get("color"), obj.get("make"), obj.get("model"), obj.get("label")]
                    desc = " ".join(str(p) for p in parts if p).strip()
                    if desc and desc not in seen_entities:
                        seen_entities.append(desc)

        for a in alerts:
            hhmm = a["timestamp"][11:16] if len(a["timestamp"]) >= 16 else a["timestamp"]
            zone_label = a["zone"].replace("_", " ")
            atype = a["alert_type"]
            if atype == "loitering":
                highlights.append(f"a person loitered at the {zone_label} at {hhmm}")
            elif atype in ("smoke", "fire"):
                highlights.append(f"{atype} was detected at the {zone_label} at {hhmm}")
            elif atype == "low_confidence_visual":
                highlights.append(f"a blurry figure appeared at the {zone_label} at {hhmm} needing review")
            elif atype == "repeat_visitor":
                continue
            elif atype in ("vlm_fallback", "hitl_review"):
                # Describe the actual logged scene objects instead of generic 'hitl review occurred'
                if seen_entities:
                    highlights.append(
                        f"{', '.join(seen_entities[:3])} appeared near the {zone_label} at {hhmm} awaiting confirmation"
                    )
                else:
                    highlights.append(f"unclassified motion at the {zone_label} at {hhmm} needed analyst review")
            else:
                highlights.append(f"{a['title'].lower()} occurred at {hhmm}")

        for r in repeats:
            times = [ts[11:16] if len(ts) >= 16 else ts for ts in r.timestamps]
            freq = _count_word(r.visit_count)
            when_str = " and ".join(times)
            highlights.append(f"a {r.display_name} entered {freq} at {when_str}")

        if not highlights:
            if seen_entities:
                zones_str = ", ".join(sorted({e["zone"].replace("_", " ") for e in events})[:3])
                summary = (
                    f"The patrol observed {', '.join(seen_entities[:4])} near {zones_str} "
                    "with no security incidents detected."
                )
            elif events:
                first_sum = events[0]["summary"].rstrip(".")
                summary = f"{first_sum}, with no confirmed security threats."
            else:
                scope = f"Over {event_date}" if event_date else "During this patrol"
                summary = f"{scope}, all monitored zones remained clear with no notable objects or security incidents."
        else:
            scope = f"Over the patrol on {event_date}" if event_date else "During this patrol"
            if len(highlights) == 1:
                body = highlights[0]
            elif len(highlights) == 2:
                body = f"{highlights[0]} and {highlights[1]}"
            else:
                body = ", ".join(highlights[:-1]) + f", and {highlights[-1]}"
            summary = f"{scope}, {body}."

        actions: list[str] = []
        for a in critical_alerts:
            if a.get("recommended_action"):
                actions.append(f"[CRITICAL] {a['zone']}: {a['recommended_action']}")
        for a in anomaly_alerts:
            if a.get("recommended_action"):
                actions.append(f"[HIGH] {a['zone']}: {a['recommended_action']}")
        for r in repeats:
            actions.append(
                f"[MEDIUM] Verify authorization for repeat visitor {r.display_name} ({_count_word(r.visit_count)})."
            )
        if hitl_pending:
            actions.append(
                f"[HITL] Review {len(hitl_pending)} pending frame(s) queued for human verification."
            )
        if not actions:
            actions.append("[INFO] Continue scheduled autonomous patrol cadence.")

        deduped_actions = list(dict.fromkeys(actions))
        summary_source = "offline_fallback"
        summary_error: str | None = None

        if self.use_llm:
            event_lines = []
            for ev in events[:30]:
                meta = ev.get("metadata") or {}
                obj_bits = []
                for o in ev.get("objects") or []:
                    if isinstance(o, dict):
                        txt = " ".join(
                            str(p) for p in (o.get("color"), o.get("make"), o.get("model"), o.get("label")) if p
                        ).strip()
                        if txt:
                            obj_bits.append(txt)
                obj_str = f" | objects: {', '.join(obj_bits)}" if obj_bits else ""
                intent = meta.get("motion_intent") or meta.get("temporal_note") or ""
                intent_part = f" | temporal_note: {intent}" if intent else ""
                event_lines.append(
                    f"- {ev['timestamp']} @ {ev['zone']} ({ev['event_type']}): {ev['summary']}{obj_str}{intent_part}"
                )
            alert_lines = [
                f"- [{a['severity']}] {a['timestamp']} @ {a['zone']} ({a['alert_type']}): {a['description']}"
                for a in alerts[:15]
            ]
            prompt = (
                "Write ONE natural, descriptive sentence summarizing what actually happened in this video/patrol "
                "(the people/vehicles seen, their movement/actions, and whether any security threat occurred). "
                "Do not write generic templates like 'hitl review occurred'.\n\n"
                f"Logged scene events:\n{chr(10).join(event_lines) or '- none'}\n\n"
                f"Alerts:\n{chr(10).join(alert_lines) or '- none'}\n\n"
                f"Repeat visitors:\n{chr(10).join(f'- {r.summary}' for r in repeats) or '- none'}\n\n"
                "Return JSON matching the schema with 'summary' (one sentence) and 'recommendations' (up to 4 short actions)."
            )
            payload, err = self._llm_synthesize_brief(prompt)
            if payload is not None and payload.summary.strip():
                summary = " ".join(payload.summary.strip().splitlines())
                if not summary.endswith("."):
                    summary += "."
                if payload.recommendations:
                    deduped_actions = [r.strip() for r in payload.recommendations if r.strip()][:4]
                summary_source = "live_gemini"
            else:
                summary_error = err

        return MissionBrief(
            event_date=event_date,
            total_frames=stats["frames"],
            total_events=len(events),
            total_alerts=len(alerts),
            critical_alerts=len(critical_alerts),
            hitl_pending=len(hitl_pending),
            repeat_visitors=repeats,
            one_sentence_summary=summary,
            recommended_actions=deduped_actions,
            summary_source=summary_source,
            summary_error=summary_error,
        )

    def answer_question(self, question: str, limit: int = 10) -> dict[str, Any]:
        """Answer operator follow-up questions strictly grounded in SQLite FTS5 results."""
        fts_terms = _extract_search_terms(question)
        matches = self.store.search_events(fts_terms or question, limit=limit)
        q_low = (question or "").lower()

        # Enrich with relevant alerts & repeat-visitor findings
        matched_event_ids = {m["id"] for m in matches}
        all_alerts = self.store.get_alerts(limit=200)
        relevant_alerts = [
            a
            for a in all_alerts
            if a.get("event_id") in matched_event_ids
            or (
                any(
                    kw in q_low
                    for kw in ("critical", "alert", "hitl", "review")
                )
                and (
                    ("critical" in q_low and a["severity"] == "CRITICAL")
                    or (("hitl" in q_low or "review" in q_low) and a["hitl_required"])
                )
            )
        ]

        # Handle broad inventory queries like "What objects were in the video?"
        if any(p in q_low for p in ("what objects", "list objects", "all objects", "objects were")):
            all_events = self.store.get_events(limit=500)
            obj_labels: list[str] = []
            for ev in all_events:
                for obj in ev.get("objects") or []:
                    if isinstance(obj, dict):
                        parts = [obj.get("color"), obj.get("make"), obj.get("model"), obj.get("label")]
                        desc = " ".join(str(p) for p in parts if p).strip()
                        if desc and desc not in obj_labels:
                            obj_labels.append(desc)
            if obj_labels:
                return {
                    "question": question,
                    "answer": f"Observed objects across logged frames: {', '.join(obj_labels)}.",
                    "citations": [
                        {
                            "id": ev["id"],
                            "timestamp": ev["timestamp"],
                            "zone": ev["zone"],
                            "tier": ev["tier"],
                            "event_type": ev["event_type"],
                            "summary": ev["summary"],
                        }
                        for ev in all_events
                        if ev.get("objects")
                    ][:limit],
                    "alerts": relevant_alerts[:limit],
                    "repeat_visitors": [r.summary for r in self.detect_repeat_visitors()],
                    "fts_query": "object_inventory_scan",
                    "thinking_level": self.thinking_level,
                    "grounded": True,
                }

        repeats = []
        if any(k in q_low for k in ("repeat", "twice", "ford", "f150", "blue", "truck", "visitor")):
            repeats = self.detect_repeat_visitors()

        if not matches and not relevant_alerts and not repeats:
            return {
                "question": question,
                "answer": "No matching records were found in the SQLite event logs for that question.",
                "citations": [],
                "alerts": [],
                "repeat_visitors": [],
                "fts_query": fts_terms,
                "grounded": False,
            }

        lines: list[str] = []
        if repeats and any(k in q_low for k in ("repeat", "twice", "visitor", "f150", "ford")):
            for r in repeats:
                lines.append(r.summary)
        if relevant_alerts and any(k in q_low for k in ("critical", "alert", "hitl", "review")):
            for a in relevant_alerts[:5]:
                lines.append(
                    f"[{a['severity']}] {a['timestamp']} @ {a['zone']}: {a['title']} "
                    f"(HITL={a['hitl_status']})."
                )
        for m in matches[:5]:
            line = f"{m['timestamp']} @ {m['zone']} ({m['event_type']}): {m['summary']}"
            if line not in lines:
                lines.append(line)

        return {
            "question": question,
            "answer": " ".join(lines),
            "citations": [
                {
                    "id": m["id"],
                    "timestamp": m["timestamp"],
                    "zone": m["zone"],
                    "tier": m["tier"],
                    "event_type": m["event_type"],
                    "summary": m["summary"],
                }
                for m in matches[:limit]
            ],
            "alerts": relevant_alerts[:limit],
            "repeat_visitors": [r.summary for r in repeats],
            "fts_query": fts_terms,
            "thinking_level": self.thinking_level,
            "grounded": True,
        }
