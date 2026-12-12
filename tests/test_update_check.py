"""Tests for update_check (no network: urlopen is always mocked)."""
import io
import json
import urllib.error
from unittest import mock

import update_check as uc

GOOD = {
    "tag_name": "v0.9.0",
    "html_url": "https://github.com/sfc-gh-jiyan/MacWhisper/releases/tag/v0.9.0",
    "body": "## What's new\n- **Faster** startup\n- Check for Updates\n",
}


def _resp(payload):
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    cm = mock.MagicMock()
    cm.__enter__.return_value = io.BytesIO(data)
    return cm


def test_is_newer_numeric():
    assert uc.is_newer("0.10.0", "0.9.9")
    assert uc.is_newer("v1.0.0", "0.9.9")
    assert not uc.is_newer("0.8.0", "0.8.0")
    assert not uc.is_newer("0.7.9", "0.8.0")
    assert not uc.is_newer("garbage", "0.8.0")


def test_latest_release_parses_and_sends_headers():
    with mock.patch("urllib.request.urlopen", return_value=_resp(GOOD)) as op:
        rel = uc.latest_release()
    assert rel.version == "0.9.0"
    assert rel.url == GOOD["html_url"]
    req = op.call_args[0][0]
    assert req.full_url == uc.API_URL and "?" not in req.full_url
    assert req.get_header("Accept") == "application/vnd.github+json"
    assert req.get_header("User-agent").startswith("MacWhisper/")
    assert op.call_args.kwargs["timeout"] == 5
    assert op.call_args.kwargs["context"] is not None


def test_latest_release_rejects_bad_tag():
    with mock.patch("urllib.request.urlopen", return_value=_resp({**GOOD, "tag_name": "v1.0-beta"})):
        assert uc.latest_release() is None


def test_latest_release_rejects_foreign_url():
    bad = {**GOOD, "html_url": "https://evil.example/MacWhisper/"}
    with mock.patch("urllib.request.urlopen", return_value=_resp(bad)):
        assert uc.latest_release() is None


def test_latest_release_missing_fields_and_bad_json():
    with mock.patch("urllib.request.urlopen", return_value=_resp({"tag_name": "v1.0.0"})):
        assert uc.latest_release() is None
    with mock.patch("urllib.request.urlopen", return_value=_resp(b"not json")):
        assert uc.latest_release() is None
    with mock.patch("urllib.request.urlopen", return_value=_resp([1, 2])):
        assert uc.latest_release() is None


def test_network_error_is_failed_and_logged(caplog):
    with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
        assert uc.latest_release() is None
        r = uc.check("0.8.0")
    assert r.status == uc.FAILED
    assert "URLError" in caplog.text


def test_check_paths():
    with mock.patch("urllib.request.urlopen", return_value=_resp(GOOD)):
        r = uc.check("0.8.0")
    assert r.status == uc.UPDATE_AVAILABLE and r.version == "0.9.0"
    assert r.url == GOOD["html_url"]
    assert "Faster startup" in r.notes and "**" not in r.notes and "#" not in r.notes
    with mock.patch("urllib.request.urlopen", return_value=_resp(GOOD)):
        assert uc.check("0.9.0").status == uc.UP_TO_DATE


def test_notes_excerpt_skips_code_blocks():
    body = "## v0.9.0\n\n- Fix A\n```bash\ngit pull\nbash install.sh\n```\n- Fix B\n"
    assert uc.notes_excerpt(body) == "v0.9.0\nFix A\nFix B"


def test_notes_excerpt_capped():
    assert len(uc.notes_excerpt("x" * 5000)) <= 400
    assert uc.notes_excerpt(None) == ""


def test_throttle_24h():
    assert uc.should_auto_check({}, now=1000.0)
    assert not uc.should_auto_check({"last_check": 1000.0}, now=1000.0 + 3600)
    assert uc.should_auto_check({"last_check": 1000.0}, now=1000.0 + 86400)
    assert uc.should_auto_check({"last_check": "junk"}, now=1.0)


def test_notify_once_per_version():
    r = uc.CheckResult(uc.UPDATE_AVAILABLE, "0.9.0", "u", "")
    assert uc.should_notify({}, r)
    assert not uc.should_notify({"last_notified": "0.9.0"}, r)
    assert uc.should_notify({"last_notified": "0.8.5"}, r)
    assert not uc.should_notify({}, uc.CheckResult(uc.UP_TO_DATE))
    assert not uc.should_notify({}, uc.CheckResult(uc.FAILED))


def test_update_command_quotes_dir():
    assert uc.update_command("/a b/MW") == "cd '/a b/MW' && git pull && bash install.sh"
