"""Check GitHub for a newer MacWhisper release (notify only).

Sends one HTTPS GET to the GitHub releases API: no auth, no user data, no
query parameters. Never downloads or runs anything.
"""
from __future__ import annotations

import json
import logging
import re
import shlex
import ssl
import urllib.request
from dataclasses import dataclass

logger = logging.getLogger(__name__)

API_URL = "https://api.github.com/repos/sfc-gh-jiyan/MacWhisper/releases/latest"
RELEASE_URL_PREFIX = "https://github.com/sfc-gh-jiyan/MacWhisper/"
AUTO_INTERVAL_S = 24 * 3600
NOTES_MAX = 400

UP_TO_DATE = "up_to_date"
UPDATE_AVAILABLE = "update_available"
FAILED = "failed"

_TAG_RE = re.compile(r"^v\d+\.\d+\.\d+$")


@dataclass(frozen=True)
class Release:
    version: str   # without the leading "v"
    url: str
    body: str


@dataclass(frozen=True)
class CheckResult:
    status: str
    version: str = ""
    url: str = ""
    notes: str = ""


def _app_version() -> str:
    try:
        from pathlib import Path
        return (Path(__file__).with_name("VERSION").read_text().strip()) or "unknown"
    except OSError:
        return "unknown"


def _ssl_context() -> ssl.SSLContext:
    import certifi
    return ssl.create_default_context(cafile=certifi.where())


def latest_release(timeout: float = 5) -> Release | None:
    """Latest published release, or None on any error or invalid data."""
    req = urllib.request.Request(API_URL, headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": f"MacWhisper/{_app_version()}",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        logger.warning("Update check failed: %s", type(e).__name__)
        return None
    if not isinstance(data, dict):
        logger.warning("Update check: unexpected response shape")
        return None
    tag, url, body = data.get("tag_name"), data.get("html_url"), data.get("body") or ""
    if not isinstance(tag, str) or not _TAG_RE.match(tag):
        logger.warning("Update check: invalid tag %r", tag)
        return None
    if not isinstance(url, str) or not url.startswith(RELEASE_URL_PREFIX):
        logger.warning("Update check: unexpected release URL")
        return None
    return Release(tag[1:], url, body if isinstance(body, str) else "")


def _parse(version: str) -> tuple[int, ...] | None:
    m = re.match(r"^v?(\d+)\.(\d+)\.(\d+)$", str(version).strip())
    return tuple(int(x) for x in m.groups()) if m else None


def is_newer(latest: str, current: str) -> bool:
    a, b = _parse(latest), _parse(current)
    return a is not None and b is not None and a > b


def notes_excerpt(body: str | None, limit: int = NOTES_MAX) -> str:
    """First lines of the release notes as plain text, at most `limit` chars."""
    lines = []
    in_code = False
    for raw in (body or "").splitlines():
        if raw.lstrip().startswith("```"):
            in_code = not in_code   # code blocks are install commands, not news
            continue
        if in_code:
            continue
        line = re.sub(r"^\s*(#+|[-*+])\s*", "", raw)
        line = re.sub(r"[*_`]", "", line).strip()
        if line:
            lines.append(line)
    text = "\n".join(lines)
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def check(current_version: str) -> CheckResult:
    rel = latest_release()
    if rel is None:
        return CheckResult(FAILED)
    if is_newer(rel.version, current_version):
        return CheckResult(UPDATE_AVAILABLE, rel.version, rel.url, notes_excerpt(rel.body))
    return CheckResult(UP_TO_DATE, rel.version, rel.url)


# ── Daily auto-check throttle (state lives in config.json) ──

def should_auto_check(state: dict, now: float) -> bool:
    last = state.get("last_check")
    if not isinstance(last, (int, float)):
        return True
    return now - last >= AUTO_INTERVAL_S


def should_notify(state: dict, result: CheckResult) -> bool:
    return result.status == UPDATE_AVAILABLE and state.get("last_notified") != result.version


def update_command(repo_dir: str) -> str:
    return f"cd {shlex.quote(repo_dir)} && git pull && bash install.sh"
