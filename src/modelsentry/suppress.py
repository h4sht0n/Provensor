"""Suppression of reviewed false positives.

A suppression file records that a person reviewed a specific finding on a specific file and
accepted it. Each entry is pinned to the file's SHA-256, so a changed file never inherits it,
must give a reason, and may carry an expiry date. Critical findings can never be suppressed.
Suppressed findings stay visible in every report; they only stop counting towards the verdict.

    {
      "suppressions": [
        {
          "sha256": "3f2a...64 hex characters...",
          "check": "content.network",
          "title": "External URL",
          "reason": "Model card link to the publisher's site, reviewed by J. Smith",
          "expires": "2027-06-30"
        }
      ]
    }

"title" is optional; without it every finding of that check on that file is suppressed.
"""

from __future__ import annotations

import datetime
import json
import re

from .core import CHECKS, SEV_RANK, safe


class SuppressError(Exception):
    pass


def load(path: str) -> list:
    try:
        with open(path, "rb") as fh:
            raw = fh.read(4 << 20)
        data = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise SuppressError(f"cannot read the suppression file: {safe(exc, 200)}") from None
    entries = data.get("suppressions") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise SuppressError('the suppression file needs a top-level "suppressions" list')
    rules = []
    for i, e in enumerate(entries, 1):
        where = f"suppression #{i}"
        if not isinstance(e, dict):
            raise SuppressError(f"{where} is not an object")
        sha = str(e.get("sha256", "")).lower()
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise SuppressError(f"{where}: sha256 must be the file's full 64-character SHA-256")
        if e.get("check") not in CHECKS:
            raise SuppressError(f"{where}: unknown check {safe(e.get('check'), 60)!r} (see `modelsentry checks`)")
        reason = e.get("reason")
        if not isinstance(reason, str) or len(reason.strip()) < 8:
            raise SuppressError(f"{where}: a reason of at least 8 characters is required")
        expires = None
        if e.get("expires") is not None:
            try:
                expires = datetime.date.fromisoformat(str(e["expires"]))
            except ValueError:
                raise SuppressError(f"{where}: expires must be a date like 2027-06-30") from None
        title = e.get("title")
        if title is not None and not isinstance(title, str):
            raise SuppressError(f"{where}: title must be text")
        rules.append({"sha256": sha, "check": e["check"], "title": title, "reason": reason.strip(),
                      "expires": expires})
    return rules


def _matches(rule: dict, finding) -> bool:
    return finding.check == rule["check"] and (rule["title"] is None or finding.title == rule["title"])


def apply(scan, rules: list, today: datetime.date | None = None) -> dict:
    """Moves matching findings out of the verdict and into each file's suppressed list."""
    today = today or datetime.date.today()
    live = [r for r in rules if r["expires"] is None or r["expires"] >= today]
    stats = {"rules": len(rules), "expired rules": len(rules) - len(live), "findings suppressed": 0,
             "critical findings not suppressed": 0}
    for rep in scan.files:
        sha = rep.sha256 or rep.info.get("SHA-256 published by the hub", "")
        mine = [r for r in live if r["sha256"] == sha]
        if not mine:
            continue
        keep, touched = [], set()
        for f in rep.findings:
            rule = next((r for r in mine if _matches(r, f)), None)
            if rule is None or SEV_RANK[f.severity] == 0:
                keep.append(f)
            elif f.severity == "critical":
                keep.append(f)
                stats["critical findings not suppressed"] += 1
            else:
                rep.suppressed.append({**vars(f), "reason": rule["reason"],
                                       "expires": rule["expires"].isoformat() if rule["expires"] else ""})
                touched.add(f.check)
                stats["findings suppressed"] += 1
        if touched:
            rep.findings = keep
            for cid in touched:
                c = rep.checks[cid]
                if not any(f.check == cid and SEV_RANK[f.severity] >= 1 for f in keep):
                    c.status = c.flag or "pass"
            rep.finalize()
    scan.suppression = stats
    return stats
