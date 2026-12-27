"""Remedies / care-guidance loader (expansion plumbing, additive).

Loads the static, versioned remedies content from a ``remedies.json``
copy if one is present; degrades gracefully (never raises) when it is
missing or malformed, so the backend behaves exactly as before until
reviewed content is shipped. Content is NEVER model-generated: this
module only selects pre-authored entries by key.

Primary schema (``expansion/remedies.json``, content_version
2026-12-27.1): all (wound_type, urgency) combinations materialised::

    {"schema_version": "1.0.0", "content_version": "...",
     "status": "draft_for_clinician_review",
     "entries": {"surgical": {"green": {...}, "yellow": {...},
                              "red": {...}, "unknown": {...}},
                 "diabetic_foot_ulcer": {...}, ..., "uncertain": {...}}}

Gating is baked into that content (red entries have food/lifestyle
emptied; ``uncertain`` is seek-care-only at every urgency), and the
integrator-side rule is: OOD / abstained / unknown wound type ->
select the ``uncertain`` entry regardless of predicted type
(EXPANSION_PLAN section 3). A simpler flat shape
``{"conditions": {key: entry}, "generic": entry}`` is also accepted
for tests/future content.

Search order for the file:
  1. ``$WOUNDAI_REMEDIES_PATH`` (explicit override)
  2. ``remedies.json`` beside this module (deployable copy)
  3. ``<repo-root>/expansion/remedies.json``
  4. ``<repo-root>/../expansion/remedies.json`` (local workspace layout,
     where ``expansion/`` sits beside the repo checkout)

NOTE: shipped content is ``draft_for_clinician_review``. Per Bharath's
2026-12-27 instruction it is displayed only with the educational
disclaimer + a visible clinician-review flag, and safety gating
(red / OOD / abstained -> seek-care only) is always applied.
``select_remedies`` surfaces ``content_status`` + ``review_flag``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional

UNCERTAIN_KEY = "uncertain"
URGENCY_BUCKETS = ("green", "yellow", "red", "unknown")

_cache: Dict = {"path": None, "mtime_ns": None, "size": None,
                "status": "missing", "version": None,
                "content_status": None, "entries": {}}


def _candidate_paths() -> list[Path]:
    here = Path(__file__).resolve()
    repo_root = here.parents[3]  # services -> app -> backend -> repo root
    candidates = []
    env = os.environ.get("WOUNDAI_REMEDIES_PATH", "").strip()
    if env:
        candidates.append(Path(env))
    candidates += [
        here.with_name("remedies.json"),
        repo_root / "expansion" / "remedies.json",
        repo_root.parent / "expansion" / "remedies.json",
    ]
    return candidates


def _parse(raw) -> tuple[Optional[str], Optional[str], Dict]:
    """Normalise to (version, content_status, entries) where entries is
    {wound_type: {urgency_bucket: entry}}."""
    if not isinstance(raw, dict):
        return None, None, {}
    version = raw.get("content_version") or raw.get("version")
    entries = raw.get("entries")
    if isinstance(entries, dict) and entries:
        clean = {}
        for wtype, by_urgency in entries.items():
            if isinstance(by_urgency, dict):
                clean[wtype] = {u: e for u, e in by_urgency.items()
                                if isinstance(e, dict)}
        return version, raw.get("status"), clean
    conditions = raw.get("conditions")
    if isinstance(conditions, dict) and conditions:
        # Flat fallback: one entry per key, shown at any urgency;
        # "generic" maps to the uncertain/seek-care slot.
        clean = {}
        for key, entry in conditions.items():
            if isinstance(entry, dict):
                slot = UNCERTAIN_KEY if key == "generic" else key
                clean[slot] = {u: entry for u in URGENCY_BUCKETS}
        if isinstance(raw.get("generic"), dict):
            clean.setdefault(UNCERTAIN_KEY,
                             {u: raw["generic"] for u in URGENCY_BUCKETS})
        return version, raw.get("status"), clean
    return version, raw.get("status"), {}


def load_remedies(force: bool = False) -> Dict:
    """Load (and cache) remedies content. Never raises.

    Returns the cache dict: {path, status, version, content_status,
    entries} where status is "loaded" | "missing" |
    "invalid:<ErrorType>". Reloads if the file's mtime/size changes.
    """
    path = next((p for p in _candidate_paths() if p.is_file()), None)
    if path is None:
        _cache.update(path=None, mtime_ns=None, size=None,
                      status="missing", version=None,
                      content_status=None, entries={})
        return _cache
    try:
        stat = path.stat()
    except OSError:
        _cache.update(path=str(path), status="missing", version=None,
                      content_status=None, entries={})
        return _cache
    if (not force and _cache["path"] == str(path)
            and _cache["mtime_ns"] == stat.st_mtime_ns
            and _cache["size"] == stat.st_size):
        return _cache
    try:
        version, content_status, entries = _parse(
            json.loads(path.read_text(encoding="utf-8")))
        if not entries:
            raise ValueError("no remedy entries")
        _cache.update(path=str(path), mtime_ns=stat.st_mtime_ns,
                      size=stat.st_size, status="loaded",
                      version=version, content_status=content_status,
                      entries=entries)
    except Exception as exc:  # malformed content must never crash analyze
        _cache.update(path=str(path), mtime_ns=stat.st_mtime_ns,
                      size=stat.st_size,
                      status=f"invalid:{type(exc).__name__}",
                      version=None, content_status=None, entries={})
    return _cache


def remedies_info() -> Dict:
    """Status/version/content_status for /health and /models/info."""
    data = load_remedies()
    return {"status": data["status"], "version": data["version"],
            "content_status": data["content_status"],
            "review_flag": data["content_status"] == "draft_for_clinician_review"}


def remedies_status() -> str:
    """Short status for /health and /models/info (e.g. 'loaded',
    'missing', 'invalid:JSONDecodeError')."""
    return load_remedies()["status"]


def select_remedies(wound_type: Optional[str] = None,
                    urgency: Optional[str] = None,
                    is_ood: bool = False,
                    abstained: bool = False) -> Optional[Dict]:
    """Snapshot of the remedies entry to show/persist, or None when no
    content is loaded (current behaviour: no remedies shown).

    OOD / abstained / unknown wound type -> ``uncertain`` entry
    (seek-care only). Red urgency keeps the type entry, whose content
    is already gated seek-care-only in the source file.
    """
    data = load_remedies()
    entries = data["entries"]
    if not entries:
        return None
    key = (wound_type or "").strip().lower() or None
    urg = (urgency or "").strip().lower()
    bucket = urg if urg in URGENCY_BUCKETS else "unknown"
    gated_reason = None
    if is_ood:
        gated_reason = "ood"
    elif abstained:
        gated_reason = "abstained"
    elif key is None or key not in entries:
        gated_reason = "unknown_wound_type"
    elif bucket == "red":
        gated_reason = "urgency_red"
    shown_key = UNCERTAIN_KEY if gated_reason in (
        "ood", "abstained", "unknown_wound_type") else key
    by_urgency = entries.get(shown_key) or {}
    entry = by_urgency.get(bucket) or by_urgency.get("unknown")
    if entry is None:
        return None
    return {
        "version": data["version"],
        "content_status": data["content_status"],
        "review_flag": data["content_status"] == "draft_for_clinician_review",
        "display_note": ("Educational guidance only — not a prescription. "
                         "Content is draft pending clinician review; follow "
                         "your treating team's advice."),
        "condition_key": shown_key,
        "requested_wound_type": key,
        "urgency_bucket": bucket,
        "gated_reason": gated_reason,
        "entry": entry,
    }
