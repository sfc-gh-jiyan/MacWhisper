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


# ── Step 2: Language submenu ──

def _lang_app(language="en"):
    inst = app.TranscriberApp.__new__(app.TranscriberApp)
    inst.language = language
    return inst


def test_language_submenu_checks_the_active_option():
    inst = _lang_app("en+zh")
    menu = inst._build_language_menu()
    assert menu.title == "Language"
    assert inst.language_items["en"].state == 0
    assert inst.language_items["en+zh"].state == 1
    assert [inst.language_items[k].title for k in ("en", "en+zh")] == ["English", "English + 中文"]


def test_language_switch_persists_and_logs(tmp_config, caplog):
    inst = _lang_app("en+zh")
    inst._build_language_menu()
    with patch.object(inst, "_save_config") as save, caplog.at_level(logging.INFO, logger="app"):
        inst._set_language("en")
    assert inst.language == "en"
    assert inst.language_items["en"].state == 1 and inst.language_items["en+zh"].state == 0
    save.assert_called_once()
    assert any("Language" in r.getMessage() and "en" in r.getMessage() for r in caplog.records)


def test_language_switch_rejects_unknown_value():
    inst = _lang_app("en")
    with pytest.raises(ValueError):
        inst._set_language("fr")


def test_language_menu_sits_after_the_models():
    import test_app
    inst = test_app._menu_app()
    inst.language = "en"
    menu = inst._build_menu()
    last_model = max(menu.index(inst.model_items[k]) for k in app.ALL_MODEL_KEYS)
    assert menu[last_model + 1] is inst.item_language
