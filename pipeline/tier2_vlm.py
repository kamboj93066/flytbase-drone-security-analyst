"""Tier 2 VLM client using google-genai models.generate_content with Pydantic JSON output,
hard 15s timeout, fail-fast daily-quota handling, graceful Tier-1 fallback, SQLite caching,
and deterministic offline mock mode.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from pydantic import BaseModel, Field

from pipeline.storage import SecurityStore, compute_frame_hash

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_TIMEOUT_MS = 15_000
_CONFIRMED_HAZARD_TYPES = frozenset(
    {"smoke", "fire", "intrusion", "loitering", "weapon", "breach"}
)


def _apply_hitl_policy(analysis: VLMAnalysis, *, used_fallback: bool = False) -> VLMAnalysis:
    """Keep hitl_required=True only for low-conf/blur, confirmed hazards, or VLM fallback."""
    if used_fallback or analysis.anomaly_type == "vlm_fallback":
        analysis.hitl_required = True
        return analysis

    anomaly = (analysis.anomaly_type or "").lower()
    text_blob = f"{analysis.activity} {analysis.frame_summary} {analysis.hitl_reason or ''}".lower()
    is_low_conf_or_blur = (
        analysis.confidence < 0.65
        or anomaly in {"low_confidence_visual", "unclassified"}
        or "blur" in text_blob
    )
    is_confirmed_hazard = anomaly in _CONFIRMED_HAZARD_TYPES

    if is_low_conf_or_blur or is_confirmed_hazard:
        analysis.hitl_required = True
        if not analysis.hitl_reason:
            analysis.hitl_reason = (
                f"Confirmed {anomaly} hazard requires verification"
                if is_confirmed_hazard
                else "Low visual confidence / blur requires human review"
            )
    else:
        # Tier 2 confidently resolved an uncertain Tier 1 detection with no threat
        analysis.hitl_required = False
        analysis.hitl_reason = None
    return analysis


class DetectedObject(BaseModel):
    """Structured object attributes extracted by the VLM."""

    label: str = Field(description="Object class, e.g. person, vehicle, truck, smoke, debris.")
    color: str | None = Field(default=None, description="Dominant color if visible.")
    make: str | None = Field(default=None, description="Vehicle make if applicable, e.g. Ford.")
    model: str | None = Field(default=None, description="Vehicle model if applicable, e.g. F150.")
    plate_or_id: str | None = Field(default=None, description="Visible plate, badge, or ID.")
    attributes: dict[str, str] = Field(
        default_factory=dict,
        description="Additional visual attributes (e.g. clothing, direction, size).",
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score in [0.0, 1.0].")

    def entity_identity(self) -> tuple[str, str] | None:
        """Build a normalized (entity_key, display_name) for repeat-visitor tracking."""
        if self.make and self.model:
            color = (self.color or "").strip().lower()
            key_parts = [p for p in (color, self.make.lower(), self.model.lower()) if p]
            name_parts = [p for p in (self.color.title() if self.color else "", self.make, self.model) if p]
            if self.plate_or_id:
                key_parts.append(self.plate_or_id.lower())
                name_parts.append(f"({self.plate_or_id})")
            return "_".join(re.sub(r"[^a-z0-9]+", "_", p).strip("_") for p in key_parts), " ".join(name_parts)
        if self.plate_or_id:
            clean_plate = re.sub(r"[^a-z0-9]+", "_", self.plate_or_id.lower()).strip("_")
            return f"{self.label.lower()}_{clean_plate}", f"{self.label.title()} {self.plate_or_id}"
        return None


class VLMAnalysis(BaseModel):
    """Structured JSON output schema returned by Tier 2 VLM analysis."""

    objects: list[DetectedObject] = Field(
        default_factory=list,
        description="All security-relevant objects or anomalies observed in the frame.",
    )
    activity: str = Field(description="Concise description of the observed activity or event.")
    anomaly_type: str | None = Field(
        default=None,
        description="Non-standard anomaly label if present (e.g. smoke, fire, loitering, blur_hazard).",
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Overall analysis confidence [0.0, 1.0].")
    hitl_required: bool = Field(
        description="True when a human security analyst should review this frame."
    )
    hitl_reason: str | None = Field(
        default=None,
        description="Short reason why human review is requested, if hitl_required is True.",
    )
    frame_summary: str = Field(description="One-sentence factual summary of the drone frame.")
    motion_intent: str | None = Field(
        default=None,
        description=(
            "Cross-frame motion direction, entry/exit, or loitering intent inferred from the "
            "temporal frame strip and Tier-1 tracker summary."
        ),
    )
    recommended_action: str | None = Field(
        default=None,
        description="Concrete operational recommendation for security staff.",
    )


@dataclass(slots=True)
class VLMCallResult:
    """Result metadata returned alongside the parsed VLMAnalysis."""

    analysis: VLMAnalysis
    frame_hash: str
    cache_hit: bool
    is_mock: bool
    model_name: str
    attempts: int
    used_fallback: bool = False
    fallback_reason: str | None = None
    latency_ms: float = 0.0


def _is_daily_quota_error(exc: Exception) -> bool:
    """Return True when a 429 error reflects a daily quota cap or retryDelay > 60s."""
    msg = str(exc)
    low = msg.lower()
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


def _is_retryable_error(exc: Exception) -> bool:
    """Detect transient 429/503/rate-limit errors (excluding daily quota caps)."""
    if _is_daily_quota_error(exc):
        return False
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code in (429, 500, 502, 503, 504):
        return True
    msg = str(exc).lower()
    retry_tokens = (
        "429",
        "rate limit",
        "rate_limit",
        "resource_exhausted",
        "too many requests",
        "temporarily unavailable",
        "503",
        "overloaded",
    )
    return any(tok in msg for tok in retry_tokens)


def _is_unavailable_error(exc: Exception) -> bool:
    """Detect transient 503 UNAVAILABLE / 504 DEADLINE_EXCEEDED high-demand errors."""
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code in (503, 504):
        return True
    low = str(exc).lower()
    return any(
        tok in low
        for tok in ("503", "504", "unavailable", "deadline_exceeded", "high demand", "overloaded")
    )


def _short_error_reason(exc: Exception) -> str:
    """Summarize an API exception into a compact single-line error code/reason."""
    low = str(exc).lower()
    if _is_daily_quota_error(exc):
        return "daily_quota_429"
    if "504" in low or "deadline_exceeded" in low:
        return "deadline_504"
    if "timeout" in low or "timed out" in low or "deadline" in low:
        return "timeout_15s"
    if "429" in low or "resource_exhausted" in low or "rate limit" in low:
        return "rate_limit_429"
    if "503" in low or "unavailable" in low or "high demand" in low:
        return "service_503"
    compact = " ".join(str(exc).split())
    return f"{type(exc).__name__}: {compact[:72]}" if compact else type(exc).__name__


def _encode_image_jpeg_bytes(frame: np.ndarray, quality: int = 85) -> tuple[bytes, str]:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("Failed to JPEG-encode frame for VLM submission.")
    return buf.tobytes(), "image/jpeg"


_UNSUPPORTED_SCHEMA_KEYS = {"additionalProperties", "$defs", "title", "default"}


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively sanitize a Pydantic JSON schema for Gemini generate_content response_schema."""
    defs = schema.get("$defs", {}) if isinstance(schema, dict) else {}

    def _walk(node: Any) -> Any:
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if not isinstance(node, dict):
            return node

        # Inline local $ref definitions from $defs
        if "$ref" in node and isinstance(node["$ref"], str):
            ref_name = node["$ref"].rsplit("/", 1)[-1]
            if ref_name in defs:
                return _walk(defs[ref_name])

        # Simplify Pydantic Optional: anyOf: [{...}, {"type": "null"}] -> {... , "nullable": True}
        if "anyOf" in node and isinstance(node["anyOf"], list):
            non_null = [b for b in node["anyOf"] if not (isinstance(b, dict) and b.get("type") == "null")]
            has_null = len(non_null) < len(node["anyOf"])
            if len(non_null) == 1 and isinstance(non_null[0], dict):
                merged = _walk(non_null[0])
                if has_null:
                    merged["nullable"] = True
                for k, v in node.items():
                    if k in ("anyOf",) or k in _UNSUPPORTED_SCHEMA_KEYS:
                        continue
                    merged.setdefault(k, _walk(v))
                return merged

        cleaned: dict[str, Any] = {}
        for k, v in node.items():
            if k in _UNSUPPORTED_SCHEMA_KEYS:
                continue
            if k == "properties" and isinstance(v, dict):
                cleaned_props: dict[str, Any] = {}
                for prop_name, prop_schema in v.items():
                    walked = _walk(prop_schema)
                    # Skip free-form empty object properties (e.g. dict[str, str] after stripping additionalProperties)
                    if isinstance(walked, dict) and walked.get("type") == "object" and not walked.get("properties"):
                        continue
                    cleaned_props[prop_name] = walked
                cleaned[k] = cleaned_props
            else:
                cleaned[k] = _walk(v)

        # Keep required list consistent if any property was dropped
        if "required" in cleaned and "properties" in cleaned:
            cleaned["required"] = [r for r in cleaned["required"] if r in cleaned["properties"]]
        return cleaned

    return _walk(schema)


_SYSTEM_PROMPT = (
    "You are an expert aerial drone security analyst reviewing an escalated frame. "
    "When a horizontal multi-frame temporal strip (T-prev | T-now | T-next) is attached, "
    "compare frames left-to-right alongside the Tier-1 tracker summary to infer motion direction, "
    "entry/exit behavior, smoke/plume expansion, or loitering intent in the motion_intent field. "
    "Extract all security-relevant objects with color, make, and model where visible, "
    "describe the observed activity, flag non-COCO hazards (e.g., smoke, fire, debris), "
    "and set hitl_required=true whenever confidence is low (<0.65), imagery is blurry, "
    "or a critical/anomalous event requires human verification. "
    "Respond strictly matching the requested JSON schema."
)


class GeminiVLMClient:
    """Tier 2 Gemini VLM client using models.generate_content with 15s timeout & fail-fast fallback."""

    def __init__(
        self,
        *,
        store: SecurityStore | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
        use_mock: bool | None = None,
        thinking_level: str = "low",
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        max_retries: int = 2,
        base_delay_s: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        genai_client: Any = None,
    ) -> None:
        self.store = store
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        self.model_name = model_name or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        self.thinking_level = thinking_level
        self.timeout_ms = int(timeout_ms)
        self.max_retries = int(max_retries)
        self.base_delay_s = float(base_delay_s)
        self._sleep = sleep_fn
        self._client = genai_client

        if use_mock is None:
            self.mock_mode = not bool(self.api_key) and self._client is None
        else:
            self.mock_mode = use_mock

        self.cache_hits = 0
        self.cache_misses = 0
        self.api_calls = 0
        self.fallback_calls = 0

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai
            from google.genai import types

            http_opts = types.HttpOptions(timeout=self.timeout_ms)
            self._client = (
                genai.Client(api_key=self.api_key, http_options=http_opts)
                if self.api_key
                else genai.Client(http_options=http_opts)
            )
        return self._client

    def _build_tier1_fallback(
        self,
        *,
        reason: str,
        zone: str,
        timestamp: str,
        frame_description: str,
        tier1_detections: Sequence[Any] | None = None,
    ) -> VLMAnalysis:
        objects: list[DetectedObject] = []
        for det in tier1_detections or []:
            label = str(getattr(det, "label", None) or (det.get("label") if isinstance(det, dict) else "object"))
            conf = float(getattr(det, "confidence", None) if not isinstance(det, dict) else det.get("confidence", 0.4))
            objects.append(
                DetectedObject(
                    label=label,
                    attributes={"source": "tier1_yolo_fallback"},
                    confidence=max(0.0, min(1.0, conf)),
                )
            )

        if objects:
            det_summary = ", ".join(f"{o.label} ({o.confidence:.2f})" for o in objects)
            activity = f"Tier-1 detections awaiting review: {det_summary}"
            conf = min(0.55, max(o.confidence for o in objects))
        else:
            det_summary = frame_description or "no YOLO detections"
            activity = f"Tier-1 escalated frame awaiting manual review ({det_summary[:80]})"
            conf = 0.35

        return VLMAnalysis(
            objects=objects,
            activity=activity,
            anomaly_type="vlm_fallback",
            confidence=conf,
            hitl_required=True,
            hitl_reason=f"Tier 2 VLM unavailable ({reason}) — routed to HITL",
            frame_summary=f"VLM fallback ({reason}) at {zone} ({timestamp}): {det_summary}.",
            motion_intent=f"Unverified motion intent ({reason}) — inspect temporal strip manually.",
            recommended_action="Review this escalated frame manually in the HITL queue.",
        )

    def _mock_analyze(
        self,
        *,
        frame_description: str,
        zone: str,
        timestamp: str,
        escalation_reasons: list[str] | None = None,
        temporal_context: str | None = None,
    ) -> VLMAnalysis:
        desc = (frame_description or "").strip()
        low = desc.lower()
        reasons = set(escalation_reasons or [])
        t_note = f" ({temporal_context})" if temporal_context else ""

        # 1. Smoke / fire / zero-YOLO anomaly
        if "smoke" in low or "plume" in low or "fire" in low:
            hazard = "fire" if "fire" in low else "smoke"
            return VLMAnalysis(
                objects=[
                    DetectedObject(
                        label=hazard,
                        color="gray" if hazard == "smoke" else "orange",
                        attributes={"origin": zone, "yolo_status": "closed_vocab_miss"},
                        confidence=0.84,
                    )
                ],
                activity=f"Visible {hazard} plume rising near {zone}",
                anomaly_type=hazard,
                confidence=0.84,
                hitl_required=True,
                hitl_reason=f"Non-COCO {hazard} anomaly detected via zero-YOLO fallback",
                frame_summary=f"Drone imagery at {zone} ({timestamp}) shows a visible {hazard} plume missed by Tier 1 YOLO.",
                motion_intent=f"Expanding/drifting {hazard} plume across consecutive frames{t_note}.",
                recommended_action=(
                    f"Dispatch facilities and fire-response personnel to {zone} immediately to inspect the {hazard} source."
                ),
            )

        # 2. Blurry / low-confidence frame requiring HITL
        if "blur" in low or "blurry" in low or "blurry_frame" in reasons:
            return VLMAnalysis(
                objects=[
                    DetectedObject(
                        label="person",
                        attributes={"clarity": "low", "motion_blur": "severe"},
                        confidence=0.41,
                    )
                ],
                activity="Unverified movement obscured by motion blur",
                anomaly_type="low_confidence_visual",
                confidence=0.41,
                hitl_required=True,
                hitl_reason="Severe motion blur / low visual confidence requires human review",
                frame_summary=f"Blurry low-confidence frame at {zone} ({timestamp}) showing an unclear figure requiring HITL review.",
                motion_intent=f"Ambiguous trajectory due to severe motion blur{t_note}.",
                recommended_action=f"Route frame from {zone} to HITL analyst queue and re-task drone for a clear pass.",
            )

        # 3. Blue Ford F150 repeat-visitor ground truth
        if "ford" in low and "f150" in low:
            color = "blue" if "blue" in low else "unknown"
            activity = "Vehicle entering facility perimeter" if "enter" in low else "Vehicle observed on site"
            intent = (
                f"Inbound vehicle entering {zone} perimeter{t_note}."
                if "enter" in low
                else f"Transiting across {zone} roadway{t_note}."
            )
            return VLMAnalysis(
                objects=[
                    DetectedObject(
                        label="vehicle",
                        color=color,
                        make="Ford",
                        model="F150",
                        attributes={"body_style": "pickup_truck"},
                        confidence=0.93,
                    )
                ],
                activity=activity,
                anomaly_type=None,
                confidence=0.93,
                hitl_required=False,
                hitl_reason=None,
                frame_summary=f"{color.title()} Ford F150 pickup truck detected at {zone} ({timestamp}).",
                motion_intent=intent,
                recommended_action="Cross-reference Blue Ford F150 entry against authorized visitor log.",
            )

        # 4. Midnight loitering person
        if "loiter" in low or ("person" in low and ("main_gate" in zone or "critical_alert" in reasons)):
            return VLMAnalysis(
                objects=[
                    DetectedObject(
                        label="person",
                        color="dark",
                        attributes={"clothing": "dark hoodie", "posture": "standing stationary"},
                        confidence=0.91,
                    )
                ],
                activity="Person loitering near restricted entry point after hours",
                anomaly_type="loitering",
                confidence=0.91,
                hitl_required=True,
                hitl_reason="After-hours loitering at critical perimeter zone",
                frame_summary=f"Individual in dark clothing loitering at {zone} during restricted hours ({timestamp}).",
                motion_intent=f"Stationary lingering near restricted entry point{t_note}.",
                recommended_action=f"Dispatch security patrol to {zone} and maintain aerial tracking.",
            )

        # 5. Generic vehicle extraction fallback
        if any(k in low for k in ("truck", "sedan", "car", "van", "suv", "vehicle")):
            color_match = re.search(r"\b(blue|red|white|black|silver|gray|green|yellow)\b", low)
            color = color_match.group(1) if color_match else "unknown"
            return VLMAnalysis(
                objects=[
                    DetectedObject(
                        label="vehicle",
                        color=color,
                        attributes={"source_note": desc[:80]},
                        confidence=0.80,
                    )
                ],
                activity=desc or f"Vehicle movement observed at {zone}",
                anomaly_type=None,
                confidence=0.80,
                hitl_required=False,
                hitl_reason=None,
                frame_summary=f"{color.title()} vehicle observed at {zone} ({timestamp}).",
                motion_intent=f"Vehicle traversing {zone}{t_note}.",
                recommended_action="Log vehicle sighting in daily perimeter history.",
            )

        # 6. Default fallback
        is_zero_yolo = "zero_yolo_anomaly" in reasons
        return VLMAnalysis(
            objects=[],
            activity=desc or f"Routine escalated inspection at {zone}",
            anomaly_type="unclassified" if is_zero_yolo else None,
            confidence=0.55 if is_zero_yolo else 0.78,
            hitl_required=is_zero_yolo,
            hitl_reason="Tier 1 zero-YOLO anomaly escalation" if is_zero_yolo else None,
            frame_summary=f"Escalated drone frame at {zone} ({timestamp}): {desc or 'no clear threat identified'}.",
            motion_intent=f"Transient scene motion at {zone}{t_note}." if temporal_context else None,
            recommended_action="Review frame if operator attention is available." if is_zero_yolo else "Continue routine patrol.",
        )

    @staticmethod
    def _emit_log(
        on_event: Callable[[dict[str, Any]], None] | None,
        stage: str,
        timestamp: str,
        zone: str,
        message: str,
        **extra: Any,
    ) -> None:
        if on_event is None:
            return
        on_event(
            {
                "stage": stage,
                "timestamp": timestamp,
                "zone": zone,
                "message": message,
                **extra,
            }
        )

    def _call_gemini_with_backoff(
        self,
        *,
        frame: np.ndarray | None,
        detail_crop: np.ndarray | None,
        image_bytes: bytes | None,
        mime_type: str,
        prompt: str,
        zone: str,
        timestamp: str,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[VLMAnalysis, int, str]:
        from google.genai import types

        client = self._get_client()

        contents: list[Any] = [f"{_SYSTEM_PROMPT}\n\n{prompt}"]
        if image_bytes is not None:
            contents.append(types.Part.from_bytes(data=image_bytes, mime_type=mime_type))
        elif frame is not None:
            jpg_bytes, enc_mime = _encode_image_jpeg_bytes(frame)
            contents.append(types.Part.from_bytes(data=jpg_bytes, mime_type=enc_mime))
        if detail_crop is not None:
            crop_bytes, crop_mime = _encode_image_jpeg_bytes(detail_crop, quality=90)
            contents.append("Zoomed padded crop of primary tracked subject:")
            contents.append(types.Part.from_bytes(data=crop_bytes, mime_type=crop_mime))

        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_clean_schema(VLMAnalysis.model_json_schema()),
            thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level),
        )

        total_attempts = 1 + max(0, self.max_retries)
        ts_short = timestamp[11:19] if len(timestamp) >= 19 else timestamp
        last_exc: Exception | None = None
        active_model = self.model_name
        unavailable_retried = False
        fallback_tried = False

        attempt = 0
        while True:
            attempt += 1
            try:
                self.api_calls += 1
                response = client.models.generate_content(
                    model=active_model,
                    contents=contents,
                    config=config,
                )
                parsed = getattr(response, "parsed", None)
                if isinstance(parsed, VLMAnalysis):
                    return parsed, attempt, active_model
                raw_text = getattr(response, "text", None)
                if not raw_text:
                    raise ValueError("Gemini returned empty response text.")
                return VLMAnalysis.model_validate_json(raw_text), attempt, active_model
            except Exception as exc:
                last_exc = exc
                if _is_daily_quota_error(exc):
                    raise

                # 503/504 high-demand resilience: retry primary once after 2s, then fall back to gemini-3.8-flash
                if _is_unavailable_error(exc):
                    reason = _short_error_reason(exc)
                    if not unavailable_retried and active_model == self.model_name:
                        unavailable_retried = True
                        self._emit_log(
                            on_event,
                            "tier2_retry",
                            timestamp,
                            zone,
                            f"[T2 RETRY] {ts_short} | {zone:<13} | model={active_model} wait=2.0s reason={reason}",
                            attempt=attempt + 1,
                            delay_s=2.0,
                            reason=reason,
                        )
                        self._sleep(2.0)
                        continue
                    if not fallback_tried and active_model != FALLBACK_GEMINI_MODEL:
                        fallback_tried = True
                        active_model = FALLBACK_GEMINI_MODEL
                        self._emit_log(
                            on_event,
                            "tier2_retry",
                            timestamp,
                            zone,
                            f"[T2 RETRY] {ts_short} | {zone:<13} | switching to fallback={active_model} reason={reason}",
                            attempt=attempt + 1,
                            delay_s=0.0,
                            reason=reason,
                            fallback_model=active_model,
                        )
                        continue
                    raise

                if attempt >= total_attempts or not _is_retryable_error(exc):
                    raise
                delay = min(2.0, self.base_delay_s * (2 ** (attempt - 1)))
                reason = _short_error_reason(exc)
                self._emit_log(
                    on_event,
                    "tier2_retry",
                    timestamp,
                    zone,
                    f"[T2 RETRY] {ts_short} | {zone:<13} | attempt={attempt + 1}/{total_attempts} wait={delay:.1f}s reason={reason}",
                    attempt=attempt + 1,
                    delay_s=delay,
                    reason=reason,
                )
                self._sleep(delay)

        assert last_exc is not None
        raise last_exc

    def analyze_frame_with_meta(
        self,
        *,
        frame: np.ndarray | None = None,
        detail_crop: np.ndarray | None = None,
        image_bytes: bytes | None = None,
        mime_type: str = "image/jpeg",
        frame_hash: str | None = None,
        frame_description: str = "",
        zone: str = "unknown",
        timestamp: str = "",
        escalation_reasons: list[str] | None = None,
        tier1_detections: Sequence[Any] | None = None,
        temporal_context: str | None = None,
        bypass_cache: bool = False,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> VLMCallResult:
        t0 = time.perf_counter()
        ts_short = timestamp[11:19] if len(timestamp) >= 19 else timestamp

        if frame_hash is None:
            if image_bytes is not None:
                frame_hash = compute_frame_hash(image_bytes)
            elif frame is not None:
                frame_hash = compute_frame_hash(frame)
            else:
                frame_hash = compute_frame_hash(f"{timestamp}|{zone}|{frame_description}")

        self._emit_log(
            on_event,
            "tier2_start",
            timestamp,
            zone,
            f"[T2 START] {ts_short} | {zone:<13} | model={self.model_name} thinking={self.thinking_level}",
            model_name=self.model_name,
            thinking_level=self.thinking_level,
        )

        # 1. SQLite hash cache check (skippable for fresh VLM runs)
        if self.store is not None and not bypass_cache:
            cached = self.store.get_cached_vlm(frame_hash)
            if cached is not None:
                self.cache_hits += 1
                analysis = VLMAnalysis.model_validate(cached["response"])
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                self._emit_log(
                    on_event,
                    "tier2_done",
                    timestamp,
                    zone,
                    f"[T2 DONE] {ts_short} | {zone:<13} | mode=cache {latency_ms:.1f}ms | "
                    f"{analysis.anomaly_type or analysis.activity[:36]} (conf={analysis.confidence:.2f})",
                    vlm_mode="cache",
                    latency_ms=latency_ms,
                    thinking_level=self.thinking_level,
                )
                return VLMCallResult(
                    analysis=analysis,
                    frame_hash=frame_hash,
                    cache_hit=True,
                    is_mock=cached["is_mock"],
                    model_name=cached["model_name"],
                    attempts=0,
                    latency_ms=latency_ms,
                )

        self.cache_misses += 1

        # 2. Mock/offline mode OR live Gemini generate_content with graceful Tier-1 fallback
        used_fallback = False
        fallback_reason: str | None = None
        if self.mock_mode:
            analysis = self._mock_analyze(
                frame_description=frame_description,
                zone=zone,
                timestamp=timestamp,
                escalation_reasons=escalation_reasons,
                temporal_context=temporal_context,
            )
            is_mock = True
            model_used = "mock-offline"
            attempts = 1
        else:
            temporal_line = f"Temporal tracker context: {temporal_context}\n" if temporal_context else ""
            prompt = (
                f"Zone: {zone}\n"
                f"Timestamp: {timestamp}\n"
                f"Escalation reasons: {', '.join(escalation_reasons or []) or 'manual'}\n"
                f"{temporal_line}"
                f"Context description: {frame_description or 'Analyze the attached frame/strip left-to-right.'}"
            )
            try:
                analysis, attempts, model_used = self._call_gemini_with_backoff(
                    frame=frame,
                    detail_crop=detail_crop,
                    image_bytes=image_bytes,
                    mime_type=mime_type,
                    prompt=prompt,
                    zone=zone,
                    timestamp=timestamp,
                    on_event=on_event,
                )
                is_mock = False
            except Exception as exc:
                self.fallback_calls += 1
                used_fallback = True
                fallback_reason = _short_error_reason(exc)
                analysis = self._build_tier1_fallback(
                    reason=fallback_reason,
                    zone=zone,
                    timestamp=timestamp,
                    frame_description=frame_description,
                    tier1_detections=tier1_detections,
                )
                is_mock = False
                model_used = f"{self.model_name}:fallback"
                attempts = 1

        analysis = _apply_hitl_policy(analysis, used_fallback=used_fallback)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if used_fallback:
            self._emit_log(
                on_event,
                "tier2_fallback",
                timestamp,
                zone,
                f"[T2 FALLBACK] {ts_short} | {zone:<13} | reason={fallback_reason} {latency_ms:.1f}ms -> Tier-1 HITL",
                vlm_mode="fallback",
                latency_ms=latency_ms,
                reason=fallback_reason,
                thinking_level=self.thinking_level,
            )
        else:
            # 3. Persist valid responses into SQLite VLM cache (never cache transient errors)
            if self.store is not None:
                self.store.set_cached_vlm(
                    frame_hash,
                    model_used,
                    analysis.model_dump(),
                    is_mock=is_mock,
                )
            vlm_mode = "mock" if is_mock else "live"
            self._emit_log(
                on_event,
                "tier2_done",
                timestamp,
                zone,
                f"[T2 DONE] {ts_short} | {zone:<13} | mode={vlm_mode} {latency_ms:.1f}ms | "
                f"{analysis.anomaly_type or analysis.activity[:36]} (conf={analysis.confidence:.2f})",
                vlm_mode=vlm_mode,
                latency_ms=latency_ms,
                thinking_level=self.thinking_level,
            )

        return VLMCallResult(
            analysis=analysis,
            frame_hash=frame_hash,
            cache_hit=False,
            is_mock=is_mock,
            model_name=model_used,
            attempts=attempts,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
            latency_ms=latency_ms,
        )

    def analyze_frame(self, **kwargs: Any) -> VLMAnalysis:
        """Convenience wrapper returning only the validated VLMAnalysis model."""
        return self.analyze_frame_with_meta(**kwargs).analysis
