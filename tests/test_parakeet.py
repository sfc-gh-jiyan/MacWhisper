"""Parakeet TDT 0.6B v2 for English mode — pin, model family, sidecar run, app selection."""
import logging
from unittest.mock import MagicMock, patch

import numpy as np

import app
import model_revisions as mr
import qwen_sidecar as qs

PARAKEET = "mlx-community/parakeet-tdt-0.6b-v2"
QWEN_17 = "mlx-community/Qwen3-ASR-1.7B-bf16"


# ── pin + family ──

def test_parakeet_is_pinned():
    assert mr.revision_for(PARAKEET) == "8ae155301e23d820d82aa60d24817c900e69e487"


def test_model_family():
    assert mr.model_family(PARAKEET) == "parakeet"
    assert mr.model_family("someone/Parakeet-TDT-1.1b") == "parakeet"
    assert mr.model_family(QWEN_17) == "qwen3"
    assert mr.model_family("someone/custom") == "qwen3"


# ── sidecar ──

class _Out:
    def __init__(self, text):
        self.text = text


class StrictParakeet:
    """Fails like a strict signature would if the run passed Qwen-only kwargs."""
    def __init__(self, text="Hello there."):
        self.text, self.calls = text, []

    def generate(self, audio, **kw):
        bad = set(kw) & {"language", "hotwords", "max_tokens"}
        assert not bad, f"unsupported kwargs sent: {bad}"
        self.calls.append((audio, kw))
        return _Out(self.text)


def test_parakeet_run_sends_no_qwen_kwargs_and_detects_english():
    m = StrictParakeet()
    run = qs.make_run(m, family="parakeet", to_array=lambda a: a)
    assert run(np.zeros(16000, np.float32), "auto", ["Snowflake"]) == ("Hello there.", "en")
    assert m.calls[0][1] == {}


def test_parakeet_empty_output_stays_empty():
    run = qs.make_run(StrictParakeet(""), family="parakeet", to_array=lambda a: a)
    assert run(np.zeros(16000, np.float32), "Chinese") == ("", None)


def test_parakeet_long_audio_is_chunked():
    m = StrictParakeet()
    run = qs.make_run(m, family="parakeet", to_array=lambda a: a)
    run(np.zeros(16000 * (qs.PARAKEET_CHUNK_S + 1), np.float32), "auto")
    assert m.calls[0][1]["chunk_duration"] == qs.PARAKEET_CHUNK_S


def test_parakeet_through_handle():
    run = qs.make_run(StrictParakeet("Hi."), family="parakeet", to_array=lambda a: a)
    req = {"id": 1, "cmd": "transcribe", "pcm16_b64": "AAAAAA==", "language": "auto",
           "hotwords": ["x"]}
    r = qs.handle(req, run)
    assert r["ok"] and r["text"] == "Hi." and r["language"] == "en"


def test_qwen_run_unchanged_by_default():
    m = MagicMock()
    m.generate.return_value = MagicMock(text="你好", language=["Chinese"])
    run = qs.make_run(m)
    assert run(np.zeros(16000, np.float32), "Chinese") == ("你好", "zh")
    assert m.generate.call_args.kwargs["language"] == "Chinese"


# ── app: model by language ──

def _app(language="en", qwen_model=QWEN_17):
    inst = app.TranscriberApp.__new__(app.TranscriberApp)
    inst.language = language
    inst.qwen_model = qwen_model
    inst.engine = "qwen"
    return inst


def test_english_mode_uses_parakeet():
    assert _app("en")._asr_model() == app.PARAKEET_MODEL
    assert _app("en+zh")._asr_model() == QWEN_17


def test_english_mode_falls_back_after_load_failure():
    inst = _app("en")
    inst._parakeet_failed = True
    assert inst._asr_model() == QWEN_17


def test_active_label_reports_parakeet():
    assert _app("en")._active_model_label() == app.PARAKEET_LABEL
    assert "1.7B" in _app("en+zh")._active_model_label()


def test_set_language_switches_model_and_back_restores_qwen(tmp_path):
    inst = _app("en+zh")
    inst._start_qwen = MagicMock()
    inst._refresh_model_menu = MagicMock()
    inst._refresh_settings = MagicMock()
    inst._set_status = MagicMock()
    with patch("app.CONFIG_PATH", str(tmp_path / "c.json")), \
            patch.object(app.TranscriberApp, "_save_config"):
        inst._set_language("en")
        assert inst._start_qwen.call_count == 1 and inst._asr_model() == app.PARAKEET_MODEL
        inst._set_language("en+zh")
        assert inst._start_qwen.call_count == 2
    assert inst.qwen_model == QWEN_17 and inst._asr_model() == QWEN_17


def test_set_language_same_model_does_not_reload():
    inst = _app("en")
    inst._start_qwen = MagicMock()
    inst._refresh_model_menu = MagicMock()
    with patch.object(app.TranscriberApp, "_save_config"):
        inst._set_language("en")
    inst._start_qwen.assert_not_called()


def test_parakeet_load_failure_falls_back_to_qwen(caplog):
    inst = _app("en")
    inst._start_qwen = MagicMock()
    inst._notify = MagicMock()
    with caplog.at_level(logging.ERROR, logger="app"):
        assert inst._parakeet_load_failed("offline") is True
    assert inst._asr_model() == QWEN_17
    inst._start_qwen.assert_called_once()
    assert "Could not load the English model" in inst._notify.call_args.args[1]
    assert any(r.levelno == logging.ERROR for r in caplog.records)


def test_qwen_load_failure_is_not_a_parakeet_fallback():
    inst = _app("en+zh")
    inst._start_qwen = MagicMock()
    assert inst._parakeet_load_failed("x") is False
    inst._start_qwen.assert_not_called()


def test_empty_english_result_notifies():
    inst = _app("en")
    inst._notify = MagicMock()
    inst._set_status = MagicMock()
    inst._note_empty_english("", PARAKEET)
    assert "No English speech recognised" in inst._notify.call_args.args[1]
    inst._notify.reset_mock()
    inst._note_empty_english("Hello", PARAKEET)
    inst._note_empty_english("", QWEN_17)
    inst._notify.assert_not_called()


def test_model_menu_in_english_mode_disables_qwen_items():
    import rumps
    inst = _app("en")
    inst.model_items = {k: rumps.MenuItem(k, callback=lambda _: None) for k in app.ALL_MODEL_KEYS}
    inst._refresh_model_menu()
    for item in inst.model_items.values():
        assert item.callback is None and app.ENGLISH_MODE_NOTE in item.title
    inst.language = "en+zh"
    inst._refresh_model_menu()
    assert all(i.callback is not None for i in inst.model_items.values())
    assert inst.model_items[app.ALL_MODEL_KEYS[1]].title.startswith("✅")


def test_cycle_model_in_english_mode_cycles_qwen_choice():
    inst = _app("en")
    inst._set_model = MagicMock()
    inst._cycle_model()
    inst._set_model.assert_called_once_with(app.ALL_MODEL_KEYS[0])   # 1.7B -> 0.6B


