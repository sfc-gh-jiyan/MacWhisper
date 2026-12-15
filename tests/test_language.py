"""Language setting (English / English + 中文) — config, menu, sidecar, cleanup."""
import json
import logging
from unittest.mock import patch

import pytest

import app


@pytest.fixture
def tmp_config(tmp_path):
    cfg_file = tmp_path / "config.json"
    with patch("app.CONFIG_PATH", str(cfg_file)):
        yield cfg_file


# ── Step 1: config + migration ──

def test_new_install_defaults_to_english():
    assert app.initial_language({}, config_exists=False) == "en"


def test_upgrade_without_key_keeps_mixed(caplog):
    with caplog.at_level(logging.INFO, logger="app"):
        assert app.initial_language({"live_mode": False}, config_exists=True) == "en+zh"
    assert any("language" in r.getMessage() for r in caplog.records)


def test_saved_language_is_kept():
    assert app.initial_language({"language": "en"}, config_exists=True) == "en"
    assert app.initial_language({"language": "en+zh"}, config_exists=True) == "en+zh"


def test_invalid_language_falls_back_with_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="app"):
        assert app.initial_language({"language": "fr"}, config_exists=True) == "en+zh"
        assert app.initial_language({"language": 3}, config_exists=False) == "en"
    assert sum(r.levelno == logging.WARNING for r in caplog.records) == 2


def test_language_is_saved(tmp_config):
    inst = app.TranscriberApp.__new__(app.TranscriberApp)
    inst.current_model = "x"
    inst.live_mode = False
    inst.save_audio = False
    inst.log_level = "WARNING"
    inst.meeting_subtitles = True
    inst.save_meeting_audio = False
    inst.language = "en"
    inst._save_config()
    assert json.loads(tmp_config.read_text())["language"] == "en"


def test_save_without_attribute_writes_mixed(tmp_config):
    inst = app.TranscriberApp.__new__(app.TranscriberApp)
    inst.current_model = "x"
    inst.live_mode = False
    inst.save_audio = False
    inst.log_level = "WARNING"
    inst.meeting_subtitles = True
    inst.save_meeting_audio = False
    inst._save_config()
    assert json.loads(tmp_config.read_text())["language"] == "en+zh"
