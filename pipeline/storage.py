"""SQLite + FTS5 storage layer for the Drone Security Analyst Agent."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_VALID_SEVERITIES = {"INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"}
_VALID_HITL_STATUSES = {"not_required", "pending", "approved", "dismissed"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_frame_hash(payload: bytes | str | Any) -> str:
    """Compute a deterministic SHA-256 hex digest for frame bytes, text, or ndarray."""
    hasher = hashlib.sha256()
    if isinstance(payload, bytes):
        hasher.update(payload)
    elif isinstance(payload, str):
        hasher.update(payload.encode("utf-8"))
    elif hasattr(payload, "tobytes"):
        # NumPy ndarray (e.g. OpenCV frame) — include shape & dtype to avoid collisions
        shape = getattr(payload, "shape", ())
        dtype = str(getattr(payload, "dtype", ""))
        hasher.update(f"{shape}:{dtype}:".encode("utf-8"))
        hasher.update(payload.tobytes())
    else:
        hasher.update(json.dumps(payload, sort_keys=True, default=str).encode("utf-8"))
    return hasher.hexdigest()


def _objects_to_text(objects_json: str) -> str:
    """Flatten JSON list of detected objects into searchable plain text."""
    try:
        items = json.loads(objects_json) if objects_json else []
    except (TypeError, json.JSONDecodeError):
        return str(objects_json or "")
    parts: list[str] = []
    for item in items:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            for key in ("label", "color", "make", "model", "plate_or_id", "display_name"):
                val = item.get(key)
                if val:
                    parts.append(str(val))
            attrs = item.get("attributes")
            if isinstance(attrs, dict):
                for k, v in attrs.items():
                    if v:
                        parts.append(f"{k} {v}")
    return " ".join(parts)


def sanitize_fts_query(query: str) -> str:
    """Convert raw natural-language input into a safe FTS5 OR query."""
    tokens = re.findall(r"[A-Za-z0-9_]+", query or "")
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


class SecurityStore:
    """Thread-safe SQLite + FTS5 persistence layer for drone security analysis."""

    def __init__(self, db_path: str | Path = "data/security_analyst.db") -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.create_function("objects_to_text", 1, _objects_to_text)

        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL;")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS frames (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_hash TEXT UNIQUE NOT NULL,
                captured_at TEXT NOT NULL,
                zone TEXT NOT NULL,
                altitude_m REAL NOT NULL,
                gps_lat REAL NOT NULL,
                gps_lon REAL NOT NULL,
                motion_score REAL NOT NULL DEFAULT 0.0,
                blur_score REAL,
                image_path TEXT,
                description TEXT,
                tier1_status TEXT NOT NULL DEFAULT 'skipped',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER REFERENCES frames(id) ON DELETE SET NULL,
                timestamp TEXT NOT NULL,
                zone TEXT NOT NULL,
                altitude_m REAL NOT NULL,
                gps_lat REAL NOT NULL,
                gps_lon REAL NOT NULL,
                battery_pct REAL,
                heading_deg REAL
            );

            CREATE INDEX IF NOT EXISTS idx_telemetry_ts ON telemetry(timestamp);
            CREATE INDEX IF NOT EXISTS idx_telemetry_zone ON telemetry(zone);

            CREATE TABLE IF NOT EXISTS event_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER REFERENCES frames(id) ON DELETE SET NULL,
                timestamp TEXT NOT NULL,
                zone TEXT NOT NULL,
                tier TEXT NOT NULL,
                event_type TEXT NOT NULL,
                summary TEXT NOT NULL,
                objects_json TEXT NOT NULL DEFAULT '[]',
                confidence REAL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE INDEX IF NOT EXISTS idx_event_logs_ts ON event_logs(timestamp);
            CREATE INDEX IF NOT EXISTS idx_event_logs_zone ON event_logs(zone);
            CREATE INDEX IF NOT EXISTS idx_event_logs_type ON event_logs(event_type);

            CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
                event_id UNINDEXED,
                timestamp,
                zone,
                event_type,
                summary,
                objects_text,
                tokenize='porter unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS trg_event_logs_ai
            AFTER INSERT ON event_logs BEGIN
                INSERT INTO events_fts(event_id, timestamp, zone, event_type, summary, objects_text)
                VALUES (
                    NEW.id,
                    NEW.timestamp,
                    NEW.zone,
                    NEW.event_type,
                    NEW.summary,
                    objects_to_text(NEW.objects_json)
                );
            END;

            CREATE TRIGGER IF NOT EXISTS trg_event_logs_ad
            AFTER DELETE ON event_logs BEGIN
                DELETE FROM events_fts WHERE event_id = OLD.id;
            END;

            CREATE TRIGGER IF NOT EXISTS trg_event_logs_au
            AFTER UPDATE ON event_logs BEGIN
                DELETE FROM events_fts WHERE event_id = OLD.id;
                INSERT INTO events_fts(event_id, timestamp, zone, event_type, summary, objects_text)
                VALUES (
                    NEW.id,
                    NEW.timestamp,
                    NEW.zone,
                    NEW.event_type,
                    NEW.summary,
                    objects_to_text(NEW.objects_json)
                );
            END;

            CREATE TABLE IF NOT EXISTS security_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER REFERENCES frames(id) ON DELETE SET NULL,
                event_id INTEGER REFERENCES event_logs(id) ON DELETE SET NULL,
                timestamp TEXT NOT NULL,
                zone TEXT NOT NULL,
                severity TEXT NOT NULL CHECK(severity IN ('INFO', 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
                alert_type TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                hitl_required INTEGER NOT NULL DEFAULT 0,
                hitl_status TEXT NOT NULL DEFAULT 'not_required'
                    CHECK(hitl_status IN ('not_required', 'pending', 'approved', 'dismissed')),
                recommended_action TEXT,
                rule_id TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_alerts_severity ON security_alerts(severity);
            CREATE INDEX IF NOT EXISTS idx_alerts_hitl ON security_alerts(hitl_required, hitl_status);

            CREATE TABLE IF NOT EXISTS vlm_cache (
                frame_hash TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                response_json TEXT NOT NULL,
                is_mock INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS entity_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_date TEXT NOT NULL,
                entity_key TEXT NOT NULL,
                label TEXT NOT NULL,
                display_name TEXT NOT NULL,
                color TEXT,
                make TEXT,
                model TEXT,
                zone TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                frame_id INTEGER REFERENCES frames(id) ON DELETE SET NULL,
                confidence REAL,
                attributes_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE INDEX IF NOT EXISTS idx_entity_history_date_key
                ON entity_history(event_date, entity_key);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> SecurityStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Frames & Telemetry
    # ------------------------------------------------------------------
    def save_frame(
        self,
        *,
        frame_hash: str,
        captured_at: str,
        zone: str,
        altitude_m: float,
        gps_lat: float,
        gps_lon: float,
        motion_score: float = 0.0,
        blur_score: float | None = None,
        image_path: str | None = None,
        description: str | None = None,
        tier1_status: str = "skipped",
    ) -> int:
        with self._lock:
            existing = self._conn.execute(
                "SELECT id FROM frames WHERE frame_hash = ?",
                (frame_hash,),
            ).fetchone()
            if existing is not None:
                self._conn.execute(
                    """
                    UPDATE frames
                    SET motion_score = ?, blur_score = ?, description = COALESCE(?, description),
                        tier1_status = ?
                    WHERE id = ?
                    """,
                    (motion_score, blur_score, description, tier1_status, existing["id"]),
                )
                self._conn.commit()
                return int(existing["id"])

            cur = self._conn.execute(
                """
                INSERT INTO frames (
                    frame_hash, captured_at, zone, altitude_m, gps_lat, gps_lon,
                    motion_score, blur_score, image_path, description, tier1_status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame_hash,
                    captured_at,
                    zone,
                    float(altitude_m),
                    float(gps_lat),
                    float(gps_lon),
                    float(motion_score),
                    float(blur_score) if blur_score is not None else None,
                    image_path,
                    description,
                    tier1_status,
                    _utc_now_iso(),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def log_telemetry(
        self,
        *,
        timestamp: str,
        zone: str,
        altitude_m: float,
        gps_lat: float,
        gps_lon: float,
        frame_id: int | None = None,
        battery_pct: float | None = None,
        heading_deg: float | None = None,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO telemetry (
                    frame_id, timestamp, zone, altitude_m, gps_lat, gps_lon, battery_pct, heading_deg
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame_id,
                    timestamp,
                    zone,
                    float(altitude_m),
                    float(gps_lat),
                    float(gps_lon),
                    float(battery_pct) if battery_pct is not None else None,
                    float(heading_deg) if heading_deg is not None else None,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    # ------------------------------------------------------------------
    # Structured Event Logs & FTS5 Search
    # ------------------------------------------------------------------
    def log_event(
        self,
        *,
        timestamp: str,
        zone: str,
        tier: str,
        event_type: str,
        summary: str,
        objects: list[Any] | None = None,
        confidence: float | None = None,
        frame_id: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        objects_json = json.dumps(objects or [])
        metadata_json = json.dumps(metadata or {})
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO event_logs (
                    frame_id, timestamp, zone, tier, event_type, summary,
                    objects_json, confidence, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame_id,
                    timestamp,
                    zone,
                    tier,
                    event_type,
                    summary,
                    objects_json,
                    float(confidence) if confidence is not None else None,
                    metadata_json,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def search_events(self, query: str, limit: int = 25) -> list[dict[str, Any]]:
        """Run a safe FTS5 query across event logs and return matching rows ranked by BM25."""
        fts_query = sanitize_fts_query(query)
        if not fts_query:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT e.*, bm25(events_fts) AS rank
                FROM events_fts
                JOIN event_logs e ON e.id = events_fts.event_id
                WHERE events_fts MATCH ?
                ORDER BY rank ASC, e.timestamp DESC
                LIMIT ?
                """,
                (fts_query, int(limit)),
            ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def get_events(
        self,
        *,
        zone: str | None = None,
        event_type: str | None = None,
        tier: str | None = None,
        date_prefix: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if zone:
            clauses.append("zone = ?")
            params.append(zone)
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type)
        if tier:
            clauses.append("tier = ?")
            params.append(tier)
        if date_prefix:
            clauses.append("timestamp LIKE ?")
            params.append(f"{date_prefix}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM event_logs {where} ORDER BY timestamp ASC, id ASC LIMIT ?",
                params,
            ).fetchall()
        return [self._row_to_event(r) for r in rows]

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["objects"] = json.loads(d.pop("objects_json", "[]") or "[]")
        d["metadata"] = json.loads(d.pop("metadata_json", "{}") or "{}")
        return d

    # ------------------------------------------------------------------
    # Security Alerts & HITL Review Queue
    # ------------------------------------------------------------------
    def create_alert(
        self,
        *,
        timestamp: str,
        zone: str,
        severity: str,
        alert_type: str,
        title: str,
        description: str,
        hitl_required: bool = False,
        hitl_status: str | None = None,
        recommended_action: str | None = None,
        rule_id: str | None = None,
        frame_id: int | None = None,
        event_id: int | None = None,
        metadata: dict[str, Any] | None = None,
        dedupe_window_seconds: int = 60,
    ) -> int:
        sev = severity.upper()
        if sev not in _VALID_SEVERITIES:
            raise ValueError(f"Invalid severity '{severity}'. Expected one of {_VALID_SEVERITIES}")

        if hitl_status is None:
            status = "pending" if hitl_required else "not_required"
        else:
            status = hitl_status
        if status not in _VALID_HITL_STATUSES:
            raise ValueError(f"Invalid hitl_status '{status}'. Expected one of {_VALID_HITL_STATUSES}")

        sev_rank = {"INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}

        with self._lock:
            if dedupe_window_seconds > 0:
                existing = self._conn.execute(
                    """
                    SELECT * FROM security_alerts
                    WHERE zone = ? AND alert_type = ? AND hitl_status IN ('pending', 'not_required')
                    ORDER BY timestamp DESC, id DESC
                    LIMIT 1
                    """,
                    (zone, alert_type),
                ).fetchone()
                if existing is not None:
                    try:
                        new_dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                        old_dt = datetime.fromisoformat(existing["timestamp"].replace("Z", "+00:00"))
                        within_window = abs((new_dt - old_dt).total_seconds()) <= float(dedupe_window_seconds)
                    except (TypeError, ValueError):
                        within_window = False
                    if within_window:
                        old_meta = json.loads(existing["metadata_json"] or "{}")
                        merged_meta = {**old_meta, **(metadata or {})}
                        merged_meta["occurrence_count"] = int(old_meta.get("occurrence_count", 1)) + 1
                        merged_meta.setdefault("first_seen", existing["timestamp"])
                        merged_meta["last_seen"] = timestamp
                        chosen_sev = sev if sev_rank[sev] >= sev_rank[existing["severity"]] else existing["severity"]
                        chosen_hitl = 1 if (hitl_required or existing["hitl_required"]) else 0
                        chosen_status = (
                            "pending"
                            if (chosen_hitl and existing["hitl_status"] == "not_required")
                            else existing["hitl_status"]
                        )
                        self._conn.execute(
                            """
                            UPDATE security_alerts
                            SET timestamp = ?,
                                severity = ?,
                                title = ?,
                                description = ?,
                                hitl_required = ?,
                                hitl_status = ?,
                                recommended_action = COALESCE(?, recommended_action),
                                metadata_json = ?
                            WHERE id = ?
                            """,
                            (
                                max(timestamp, existing["timestamp"]),
                                chosen_sev,
                                title,
                                description,
                                chosen_hitl,
                                chosen_status,
                                recommended_action,
                                json.dumps(merged_meta),
                                int(existing["id"]),
                            ),
                        )
                        self._conn.commit()
                        return int(existing["id"])

            cur = self._conn.execute(
                """
                INSERT INTO security_alerts (
                    frame_id, event_id, timestamp, zone, severity, alert_type,
                    title, description, hitl_required, hitl_status, recommended_action,
                    rule_id, metadata_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame_id,
                    event_id,
                    timestamp,
                    zone,
                    sev,
                    alert_type,
                    title,
                    description,
                    1 if hitl_required else 0,
                    status,
                    recommended_action,
                    rule_id,
                    json.dumps(metadata or {}),
                    _utc_now_iso(),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def update_alert(
        self,
        alert_id: int,
        *,
        severity: str | None = None,
        alert_type: str | None = None,
        title: str | None = None,
        description: str | None = None,
        hitl_required: bool | None = None,
        hitl_status: str | None = None,
        recommended_action: str | None = None,
        rule_id: str | None = None,
        event_id: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Update an existing security alert in-place (e.g. Tier 2 superseding Tier 1)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM security_alerts WHERE id = ?",
                (int(alert_id),),
            ).fetchone()
            if row is None:
                raise ValueError(f"Alert id {alert_id} not found.")

            new_sev = severity.upper() if severity is not None else row["severity"]
            if new_sev not in _VALID_SEVERITIES:
                raise ValueError(f"Invalid severity '{new_sev}'. Expected one of {_VALID_SEVERITIES}")

            new_hitl_req = row["hitl_required"] if hitl_required is None else (1 if hitl_required else 0)
            if hitl_status is not None:
                new_status = hitl_status
            elif hitl_required is not None and hitl_required and row["hitl_status"] == "not_required":
                new_status = "pending"
            else:
                new_status = row["hitl_status"]

            if new_status not in _VALID_HITL_STATUSES:
                raise ValueError(f"Invalid hitl_status '{new_status}'. Expected one of {_VALID_HITL_STATUSES}")

            existing_meta = json.loads(row["metadata_json"] or "{}")
            merged_meta = {**existing_meta, **(metadata or {})} if metadata is not None else existing_meta

            self._conn.execute(
                """
                UPDATE security_alerts
                SET severity = ?,
                    alert_type = ?,
                    title = ?,
                    description = ?,
                    hitl_required = ?,
                    hitl_status = ?,
                    recommended_action = ?,
                    rule_id = ?,
                    event_id = ?,
                    metadata_json = ?
                WHERE id = ?
                """,
                (
                    new_sev,
                    alert_type if alert_type is not None else row["alert_type"],
                    title if title is not None else row["title"],
                    description if description is not None else row["description"],
                    new_hitl_req,
                    new_status,
                    recommended_action if recommended_action is not None else row["recommended_action"],
                    rule_id if rule_id is not None else row["rule_id"],
                    event_id if event_id is not None else row["event_id"],
                    json.dumps(merged_meta),
                    int(alert_id),
                ),
            )
            self._conn.commit()

    def resolve_hitl_alert(self, alert_id: int, status: str) -> None:
        if status not in {"approved", "dismissed", "pending"}:
            raise ValueError(f"Invalid HITL resolution status: {status}")
        with self._lock:
            self._conn.execute(
                "UPDATE security_alerts SET hitl_status = ? WHERE id = ?",
                (status, int(alert_id)),
            )
            self._conn.commit()

    def get_alerts(
        self,
        *,
        severity: str | None = None,
        hitl_only: bool = False,
        hitl_status: str | None = None,
        zone: str | None = None,
        date_prefix: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if severity:
            clauses.append("severity = ?")
            params.append(severity.upper())
        if hitl_only:
            clauses.append("hitl_required = 1")
        if hitl_status:
            clauses.append("hitl_status = ?")
            params.append(hitl_status)
        if zone:
            clauses.append("zone = ?")
            params.append(zone)
        if date_prefix:
            clauses.append("timestamp LIKE ?")
            params.append(f"{date_prefix}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM security_alerts {where} ORDER BY timestamp ASC, id ASC LIMIT ?",
                params,
            ).fetchall()
        results = []
        for r in rows:
            d = dict(r)
            d["hitl_required"] = bool(d["hitl_required"])
            d["metadata"] = json.loads(d.pop("metadata_json", "{}") or "{}")
            results.append(d)
        return results

    # ------------------------------------------------------------------
    # VLM Response Cache
    # ------------------------------------------------------------------
    def get_cached_vlm(self, frame_hash: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT model_name, response_json, is_mock, created_at FROM vlm_cache WHERE frame_hash = ?",
                (frame_hash,),
            ).fetchone()
        if row is None:
            return None
        return {
            "model_name": row["model_name"],
            "response": json.loads(row["response_json"]),
            "is_mock": bool(row["is_mock"]),
            "created_at": row["created_at"],
        }

    def set_cached_vlm(
        self,
        frame_hash: str,
        model_name: str,
        response_dict: dict[str, Any],
        *,
        is_mock: bool = False,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO vlm_cache (frame_hash, model_name, response_json, is_mock, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(frame_hash) DO UPDATE SET
                    model_name = excluded.model_name,
                    response_json = excluded.response_json,
                    is_mock = excluded.is_mock,
                    created_at = excluded.created_at
                """,
                (
                    frame_hash,
                    model_name,
                    json.dumps(response_dict),
                    1 if is_mock else 0,
                    _utc_now_iso(),
                ),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Daily Entity History (Repeat-Visitor Tracking)
    # ------------------------------------------------------------------
    def record_entity(
        self,
        *,
        timestamp: str,
        zone: str,
        entity_key: str,
        label: str,
        display_name: str,
        color: str | None = None,
        make: str | None = None,
        model: str | None = None,
        frame_id: int | None = None,
        confidence: float | None = None,
        attributes: dict[str, Any] | None = None,
        event_date: str | None = None,
    ) -> int:
        day = event_date or timestamp[:10]
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO entity_history (
                    event_date, entity_key, label, display_name, color, make, model,
                    zone, timestamp, frame_id, confidence, attributes_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    day,
                    entity_key.strip().lower(),
                    label.strip().lower(),
                    display_name.strip(),
                    color.strip().lower() if color else None,
                    make.strip() if make else None,
                    model.strip() if model else None,
                    zone,
                    timestamp,
                    frame_id,
                    float(confidence) if confidence is not None else None,
                    json.dumps(attributes or {}),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def get_repeat_entities(
        self,
        event_date: str | None = None,
        min_visits: int = 2,
        visit_cooldown_seconds: int = 600,
    ) -> list[dict[str, Any]]:
        """Cluster chronological sightings into visit sessions separated by visit_cooldown_seconds."""
        params: list[Any] = []
        where = ""
        if event_date:
            where = "WHERE event_date = ?"
            params.append(event_date)

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT
                    event_date, entity_key, label, display_name,
                    color, make, model, zone, timestamp
                FROM entity_history
                {where}
                ORDER BY event_date DESC, entity_key ASC, timestamp ASC, id ASC
                """,
                params,
            ).fetchall()

        grouped: dict[tuple[str, str], list[sqlite3.Row]] = {}
        for r in rows:
            grouped.setdefault((r["event_date"], r["entity_key"]), []).append(r)

        def _to_dt(ts: str) -> datetime | None:
            try:
                return datetime.fromisoformat(ts.replace("Z", "+00:00"))
            except (TypeError, ValueError):
                return None

        results: list[dict[str, Any]] = []
        for (ev_date, entity_key), sightings in grouped.items():
            sessions: list[dict[str, Any]] = []
            prev_dt: datetime | None = None

            for s in sightings:
                ts = s["timestamp"]
                dt = _to_dt(ts)
                zone = s["zone"]
                same_session = (
                    bool(sessions)
                    and prev_dt is not None
                    and dt is not None
                    and (dt - prev_dt).total_seconds() < float(visit_cooldown_seconds)
                )
                if same_session:
                    sess = sessions[-1]
                    sess["last_seen"] = ts
                    sess["sighting_count"] += 1
                    if zone not in sess["zones"]:
                        sess["zones"].append(zone)
                else:
                    sessions.append(
                        {
                            "first_seen": ts,
                            "last_seen": ts,
                            "zone": zone,
                            "zones": [zone],
                            "sighting_count": 1,
                        }
                    )
                prev_dt = dt

            if len(sessions) < int(min_visits):
                continue

            first = sightings[0]
            results.append(
                {
                    "event_date": ev_date,
                    "entity_key": entity_key,
                    "label": first["label"],
                    "display_name": first["display_name"],
                    "color": first["color"],
                    "make": first["make"],
                    "model": first["model"],
                    "visit_count": len(sessions),
                    "total_sightings": len(sightings),
                    "timestamps": [s["first_seen"] for s in sessions],
                    "zones": [s["zone"] for s in sessions],
                    "sessions": sessions,
                }
            )

        results.sort(key=lambda r: (-r["visit_count"], r["event_date"], r["entity_key"]))
        return results

    # ------------------------------------------------------------------
    # Read Helpers & Summary Stats
    # ------------------------------------------------------------------
    def get_frames(self, *, tier1_status: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if tier1_status:
            clauses.append("tier1_status = ?")
            params.append(tier1_status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM frames {where} ORDER BY captured_at ASC, id ASC LIMIT ?",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_telemetry(self, *, zone: str | None = None, limit: int = 2000) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if zone:
            clauses.append("zone = ?")
            params.append(zone)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM telemetry {where} ORDER BY timestamp ASC, id ASC LIMIT ?",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            frames = self._conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
            telemetry = self._conn.execute("SELECT COUNT(*) FROM telemetry").fetchone()[0]
            events = self._conn.execute("SELECT COUNT(*) FROM event_logs").fetchone()[0]
            alerts = self._conn.execute("SELECT COUNT(*) FROM security_alerts").fetchone()[0]
            critical = self._conn.execute(
                "SELECT COUNT(*) FROM security_alerts WHERE severity = 'CRITICAL'"
            ).fetchone()[0]
            hitl_pending = self._conn.execute(
                "SELECT COUNT(*) FROM security_alerts WHERE hitl_required = 1 AND hitl_status = 'pending'"
            ).fetchone()[0]
            vlm_cache = self._conn.execute("SELECT COUNT(*) FROM vlm_cache").fetchone()[0]
            entities = self._conn.execute("SELECT COUNT(*) FROM entity_history").fetchone()[0]
        return {
            "frames": int(frames),
            "telemetry": int(telemetry),
            "events": int(events),
            "alerts": int(alerts),
            "critical_alerts": int(critical),
            "hitl_pending": int(hitl_pending),
            "vlm_cache": int(vlm_cache),
            "entity_sightings": int(entities),
        }
