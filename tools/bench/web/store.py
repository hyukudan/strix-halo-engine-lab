"""Per-run file storage for strix-bench-web (outside Git, stdlib Python only).

Layout under <runs_dir>/<id>/:
  samples.jsonl  append-only JSON lines (one per sample; survives cancel/crash)
  run.json       atomic-write run metadata and summary (schema strix.bench_run.v1)
  label.json     atomic-write editable label ({name, tags, notes})
"""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
from typing import Any

from . import SCHEMA

RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
WINDOWS_RESERVED = frozenset({
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
})
SECRET_KEY_NAMES = frozenset({
    "api_key", "apikey", "authorization", "auth_token", "access_token",
    "secret", "secret_key", "password", "passwd", "bearer",
})
CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

CSV_COLUMNS = [
    "run_id",
    "run_name",
    "run_tags",
    "run_notes",
    "arm",
    "workload",
    "c",
    "pass",
    "pair",
    "load",
    "lane",
    "turn",
    "warmup",
    "valid",
    "invalid_reason",
    "prompt_tokens",
    "cached_tokens",
    "completion_tokens",
    "finish_reason",
    "ttft_ms",
    "total_ms",
    "queue_ms",
    "prefill_ms",
    "decode_ms",
    "prefill_tok_s",
    "decode_tok_s",
    "effective_tok_s",
    "tpot_ms",
    "mtp_proposed",
    "mtp_accepted",
    "prompt_sha256",
    "ids_sha256",
]


def default_runs_dir() -> Path:
    """Return OS-appropriate user data directory outside any Git worktree."""
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
        return base / "strix" / "bench" / "runs"
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data) if xdg_data else (Path.home() / ".local" / "share")
    return base / "strix" / "bench" / "runs"


def validate_run_id(run_id: str) -> str:
    """Strictly validate a run ID against path traversal and unsafe characters."""
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("invalid run id: empty")
    if ".." in run_id or "/" in run_id or "\\" in run_id or "\x00" in run_id:
        raise ValueError("invalid run id: path traversal rejected")
    if not RUN_ID_RE.fullmatch(run_id):
        raise ValueError("invalid run id: disallowed characters")
    stem = run_id.split(".", 1)[0].lower()
    if stem in WINDOWS_RESERVED:
        raise ValueError("invalid run id: reserved name")
    return run_id


def sanitize_secrets(obj: Any) -> Any:
    """Defensively strip any API key / Authorization fields before writing to disk."""
    if isinstance(obj, dict):
        cleaned = {}
        for key, value in obj.items():
            key_lower = str(key).lower()
            if key_lower in SECRET_KEY_NAMES:
                continue
            if isinstance(value, str) and value.strip().lower().startswith("bearer "):
                continue
            cleaned[key] = sanitize_secrets(value)
        return cleaned
    if isinstance(obj, list):
        return [sanitize_secrets(item) for item in obj]
    return obj


def sanitize_csv_cell(value: Any) -> str:
    """Format a CSV cell and neutralize spreadsheet formula injection."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if text and text[0] in CSV_FORMULA_PREFIXES:
        return "'" + text
    return text


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_payload = sanitize_secrets(payload)
    encoded = json.dumps(safe_payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def normalize_label(label: dict[str, Any] | None) -> dict[str, Any]:
    raw = label if isinstance(label, dict) else {}
    name = raw.get("name")
    name_str = str(name)[:200] if isinstance(name, str) else ""
    raw_tags = raw.get("tags")
    tags: list[str] = []
    if isinstance(raw_tags, list):
        seen: set[str] = set()
        for item in raw_tags:
            tag = str(item).strip()[:64]
            if tag and tag not in seen:
                seen.add(tag)
                tags.append(tag)
    notes = raw.get("notes")
    notes_str = str(notes)[:4000] if isinstance(notes, str) else ""
    return {"name": name_str, "tags": tags, "notes": notes_str}


class RunStore:
    """File-backed store for strix-bench-web runs."""

    def __init__(self, runs_dir: str | Path | None = None) -> None:
        self.runs_dir = Path(runs_dir).expanduser() if runs_dir is not None else default_runs_dir()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._resolved_root = self.runs_dir.resolve()
        self._lock = threading.RLock()

    def run_dir(self, run_id: str) -> Path:
        validate_run_id(run_id)
        candidate = (self._resolved_root / run_id).resolve()
        if candidate.parent != self._resolved_root:
            raise ValueError("invalid run id: escapes runs directory")
        return candidate

    def exists(self, run_id: str) -> bool:
        with self._lock:
            return (self.run_dir(run_id) / "run.json").is_file()

    def create_run(self, run_id: str, run_doc: dict[str, Any], label: dict[str, Any] | None = None) -> Path:
        with self._lock:
            target = self.run_dir(run_id)
            target.mkdir(parents=True, exist_ok=True)
            doc = dict(run_doc)
            doc.setdefault("schema", SCHEMA)
            doc["id"] = run_id
            _atomic_write_json(target / "run.json", doc)
            _atomic_write_json(target / "label.json", normalize_label(label))
            samples_path = target / "samples.jsonl"
            if not samples_path.exists():
                samples_path.write_text("", encoding="utf-8")
            return target

    def write_run(self, run_id: str, run_doc: dict[str, Any]) -> None:
        with self._lock:
            target = self.run_dir(run_id)
            doc = dict(run_doc)
            doc.setdefault("schema", SCHEMA)
            doc["id"] = run_id
            _atomic_write_json(target / "run.json", doc)

    def append_sample(self, run_id: str, sample: dict[str, Any]) -> None:
        with self._lock:
            target = self.run_dir(run_id)
            target.mkdir(parents=True, exist_ok=True)
            safe_sample = sanitize_secrets(sample)
            line = json.dumps(safe_sample, separators=(",", ":"), ensure_ascii=False) + "\n"
            with open(target / "samples.jsonl", "a", encoding="utf-8", newline="\n") as stream:
                stream.write(line)
                stream.flush()

    def read_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            path = self.run_dir(run_id) / "run.json"
            if not path.is_file():
                return None
            with open(path, encoding="utf-8") as stream:
                return json.load(stream)

    def read_label(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            path = self.run_dir(run_id) / "label.json"
            if not path.is_file():
                return normalize_label(None)
            try:
                with open(path, encoding="utf-8") as stream:
                    return normalize_label(json.load(stream))
            except (OSError, ValueError):
                return normalize_label(None)

    def write_label(self, run_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            target = self.run_dir(run_id)
            if not (target / "run.json").is_file():
                raise FileNotFoundError(run_id)
            current = self.read_label(run_id)
            merged = dict(current)
            for field in ("name", "tags", "notes"):
                if field in patch:
                    merged[field] = patch[field]
            normalized = normalize_label(merged)
            _atomic_write_json(target / "label.json", normalized)
            return normalized

    def read_samples(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            path = self.run_dir(run_id) / "samples.jsonl"
            if not path.is_file():
                return []
            samples: list[dict[str, Any]] = []
            with open(path, encoding="utf-8") as stream:
                for line in stream:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        samples.append(json.loads(stripped))
                    except ValueError:
                        continue
            return samples

    def get_run_detail(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            doc = self.read_run(run_id)
            if doc is None:
                return None
            result = dict(doc)
            result["label"] = self.read_label(run_id)
            result["samples"] = self.read_samples(run_id)
            return result

    def list_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self._resolved_root.is_dir():
                return []
            entries: list[dict[str, Any]] = []
            for child in self._resolved_root.iterdir():
                if not child.is_dir():
                    continue
                try:
                    run_id = validate_run_id(child.name)
                except ValueError:
                    continue
                doc = self.read_run(run_id)
                if doc is None:
                    continue
                label = self.read_label(run_id)
                entries.append({
                    "id": run_id,
                    "schema": doc.get("schema", SCHEMA),
                    "status": doc.get("status"),
                    "created_at": doc.get("created_at"),
                    "finished_at": doc.get("finished_at"),
                    "suite": doc.get("suite"),
                    "plan": doc.get("plan"),
                    "arms": [
                        {k: arm.get(k) for k in ("name", "model", "profile", "git_sha")}
                        for arm in (doc.get("arms") or [])
                        if isinstance(arm, dict)
                    ],
                    "summary": doc.get("summary") or [],
                    "label": label,
                })
            entries.sort(key=lambda item: (item.get("created_at") or "", item.get("id") or ""), reverse=True)
            return entries

    def delete_run(self, run_id: str) -> bool:
        with self._lock:
            target = self.run_dir(run_id)
            if not target.exists():
                return False
            shutil.rmtree(target)
            return True

    def export_json(self, run_id: str) -> str | None:
        detail = self.get_run_detail(run_id)
        if detail is None:
            return None
        return json.dumps(sanitize_secrets(detail), indent=2, ensure_ascii=False) + "\n"

    def export_csv(self, run_id: str) -> str | None:
        detail = self.get_run_detail(run_id)
        if detail is None:
            return None
        label = detail.get("label") or {}
        run_name = label.get("name", "")
        run_tags = ";".join(label.get("tags") or [])
        run_notes = label.get("notes", "")

        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for sample in detail.get("samples") or []:
            row = [
                run_id,
                run_name,
                run_tags,
                run_notes,
                sample.get("arm"),
                sample.get("workload"),
                sample.get("c"),
                sample.get("pass"),
                sample.get("pair"),
                sample.get("load"),
                sample.get("lane"),
                sample.get("turn"),
                sample.get("warmup"),
                sample.get("valid"),
                sample.get("invalid_reason"),
                sample.get("prompt_tokens"),
                sample.get("cached_tokens"),
                sample.get("completion_tokens"),
                sample.get("finish_reason"),
                sample.get("ttft_ms"),
                sample.get("total_ms"),
                sample.get("queue_ms"),
                sample.get("prefill_ms"),
                sample.get("decode_ms"),
                sample.get("prefill_tok_s"),
                sample.get("decode_tok_s"),
                sample.get("effective_tok_s"),
                sample.get("tpot_ms"),
                sample.get("mtp_proposed"),
                sample.get("mtp_accepted"),
                sample.get("prompt_sha256"),
                sample.get("ids_sha256"),
            ]
            writer.writerow([sanitize_csv_cell(cell) for cell in row])
        return buf.getvalue()
