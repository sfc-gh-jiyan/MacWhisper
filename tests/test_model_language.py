"""The model menu decides the language: Qwen3 = English + 中文, Parakeet v2 = English only."""
import json
import logging
from unittest.mock import MagicMock, patch

import app

QWEN_06 = "mlx-community/Qwen3-ASR-0.6B-bf16"
QWEN_17 = "mlx-community/Qwen3-ASR-1.7B-bf16"
FAST = "Qwen3 0.6B — English + 中文 (Fast)"
BEST = "Qwen3 1.7B — English + 中文 (Best)"
PARAKEET = "Parakeet v2 — English only (Fast)"


def _app(language="en+zh", qwen_model=QWEN_17):
    inst = app.TranscriberApp.__new__(app.TranscriberApp)
    inst.language = language
    inst.qwen_model = qwen_model
    inst.engine = "qwen"
    inst._start_qwen = MagicMock()
    inst._refresh_model_menu = MagicMock()
    inst._refresh_settings = MagicMock()
    inst._set_status = MagicMock()
    inst._save_config = MagicMock()
    return inst


# ── labels + menu ──

def test_model_labels_and_values():
    assert app.ALL_MODEL_KEYS == [FAST, BEST, PARAKEET]
    assert app.ALL_MODEL_OPTIONS == {FAST: QWEN_06, BEST: QWEN_17, PARAKEET: app.PARAKEET_MODEL}
    assert app.MODEL_LANGUAGE == {FAST: "en+zh", BEST: "en+zh", PARAKEET: "en"}


def test_menu_has_qwen_items_separator_parakeet_and_no_language_menu():
    import test_app
    inst = test_app._menu_app()
    menu = inst._build_menu()
    i = menu.index(inst.model_items[FAST])
    assert menu[i + 1] is inst.model_items[BEST]
    assert menu[i + 2] is app.rumps.separator
    assert menu[i + 3] is inst.model_items[PARAKEET]
    assert not hasattr(inst, "item_language")
    assert not any(getattr(e, "title", "") == "Language" for e in menu)
    assert not hasattr(app.TranscriberApp, "_set_language")
    assert not hasattr(app.TranscriberApp, "_build_language_menu")


def test_checkmark_follows_the_selection():
    import rumps
    inst = app.TranscriberApp.__new__(app.TranscriberApp)
    inst.engine, inst.qwen_model, inst.language = "qwen", QWEN_06, "en"
    inst.model_items = {k: rumps.MenuItem(k, callback=lambda _: None) for k in app.ALL_MODEL_KEYS}
    inst._refresh_model_menu()
    assert inst.model_items[PARAKEET].title == f"✅ {PARAKEET}"
    assert inst.model_items[FAST].title == f"   {FAST}"
    assert all(i.callback is not None for i in inst.model_items.values())
    inst.language = "en+zh"
    inst._refresh_model_menu()
    assert inst.model_items[FAST].title == f"✅ {FAST}"


def test_active_label():
    assert _app("en")._active_model_label() == PARAKEET
    assert _app("en+zh", QWEN_06)._active_model_label() == FAST
    assert _app("en+zh", QWEN_17)._active_model_label() == BEST
    fallback = _app("en")
    fallback._parakeet_failed = True            # still the user's selection
    assert fallback._active_model_label() == PARAKEET


# ── selecting an item sets model + language, one reload ──

def test_select_parakeet_sets_english_and_keeps_qwen_choice(caplog):
    inst = _app("en+zh", QWEN_17)
    with caplog.at_level(logging.INFO, logger="app"):
        inst._set_model(PARAKEET)
    assert inst.language == "en" and inst.qwen_model == QWEN_17
    assert inst._asr_model() == app.PARAKEET_MODEL
    inst._start_qwen.assert_called_once()
    inst._save_config.assert_called_once()
    assert any(PARAKEET in r.getMessage() for r in caplog.records)


def test_select_qwen_from_parakeet_sets_mixed():
    inst = _app("en", QWEN_17)
    inst._set_model(FAST)
    assert inst.language == "en+zh" and inst.qwen_model == QWEN_06
    inst._start_qwen.assert_called_once()


def test_select_other_qwen_reloads_once():
    inst = _app("en+zh", QWEN_06)
    inst._set_model(BEST)
    assert inst.qwen_model == QWEN_17 and inst.language == "en+zh"
    inst._start_qwen.assert_called_once()


def test_select_same_model_does_not_reload():
    inst = _app("en")
    inst._set_model(PARAKEET)
    inst._start_qwen.assert_not_called()


def test_reselecting_parakeet_after_a_load_failure_retries_it():
    inst = _app("en")
    inst._parakeet_failed = True
    inst._set_model(PARAKEET)
    assert inst._asr_model() == app.PARAKEET_MODEL
    inst._start_qwen.assert_called_once()


def test_old_labels_still_select_their_model():
    inst = _app("en", QWEN_06)
    inst._set_model("Qwen3 1.7B (Best, zh+en)")
    assert inst.qwen_model == QWEN_17 and inst.language == "en+zh"


def test_cycle_model_goes_through_all_three():
    inst = _app("en+zh", QWEN_17)
    inst._set_model = MagicMock()
    inst._cycle_model()
    inst._set_model.assert_called_once_with(PARAKEET)


# ── config migration ──

def _saved(tmp_path, cfg):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    return path


def _selected(cfg, config_exists=True):
    inst = app.TranscriberApp.__new__(app.TranscriberApp)
    inst.engine = "qwen"
    inst.qwen_model = app.migrated_qwen_model(cfg)
    inst.language = app.initial_language(cfg, config_exists)
    return inst._active_model_label()


def test_migration_language_en_selects_parakeet():
    assert _selected({"language": "en", "qwen_model": QWEN_17}) == PARAKEET


def test_migration_mixed_selects_their_qwen():
    assert _selected({"language": "en+zh", "qwen_model": QWEN_17}) == BEST
    assert _selected({"language": "en+zh", "qwen_model": QWEN_06}) == FAST


def test_migration_without_language_keeps_their_qwen():
    assert _selected({"qwen_model": QWEN_17}) == BEST


def test_new_install_selects_parakeet():
    assert app.NEW_INSTALL_LANGUAGE == "en"
    assert _selected({}, config_exists=False) == PARAKEET


# ── first-use download notice ──

def test_parakeet_cached_checks_the_pinned_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert app.parakeet_cached() is False
    snap = (tmp_path / "models--mlx-community--parakeet-tdt-0.6b-v2" / "snapshots"
            / __import__("model_revisions").revision_for(app.PARAKEET_MODEL))
    snap.mkdir(parents=True)
    assert app.parakeet_cached() is False        # empty snapshot = not downloaded
    (snap / "config.json").write_text("{}")
    assert app.parakeet_cached() is True


def _start(language, cached):
    inst = app.TranscriberApp.__new__(app.TranscriberApp)
    inst.engine, inst.qwen_model, inst.language = "qwen", QWEN_17, language
    inst._qwen = MagicMock()
    inst._set_status = MagicMock()
    inst._notify = MagicMock()
    with patch("app.parakeet_cached", return_value=cached):
        inst._start_qwen()
    return inst


def test_parakeet_not_cached_shows_download_notice():
    inst = _start("en", cached=False)
    status = inst._set_status.call_args_list[0].args[0]
    assert status == "Downloading Parakeet v2 (~2.5 GB, first use)…"
    assert "Downloading Parakeet v2" in inst._notify.call_args.args[1]


def test_parakeet_cached_has_no_download_notice():
    inst = _start("en", cached=True)
    assert "Downloading" not in inst._set_status.call_args_list[0].args[0]
    inst._notify.assert_not_called()


def test_qwen_start_is_unchanged():
    inst = _start("en+zh", cached=False)
    assert inst._set_status.call_args_list[0].args[0] == "Loading Qwen3..."
    inst._notify.assert_not_called()
