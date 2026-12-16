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


# ── Step 3: the language reaches the Qwen3 sidecar ──

import sys  # noqa: E402

import numpy as np  # noqa: E402

import qwen_backend as qb  # noqa: E402
import qwen_engine  # noqa: E402
import qwen_meeting  # noqa: E402
import qwen_sidecar as qs  # noqa: E402


def test_sidecar_language_mapping():
    assert qb.sidecar_language("en") == "auto"
    assert qb.sidecar_language("en+zh") == "Chinese"
    assert qb.sidecar_language(None) is None
    with pytest.raises(ValueError):
        qb.sidecar_language("fr")


def _handle_language(req_language):
    seen = []
    req = {"id": 1, "cmd": "transcribe", "pcm16_b64": "AAA="}
    if req_language is not ...:
        req["language"] = req_language
    qs.handle(req, lambda a, language: seen.append(language) or "")
    return seen[0]


def test_sidecar_accepts_only_english_or_chinese(capsys):
    assert _handle_language("English") == "English"
    assert _handle_language("Chinese") == "Chinese"
    assert _handle_language(...) == qs.DEFAULT_LANGUAGE        # old clients: unchanged
    assert _handle_language("Klingon") == qs.DEFAULT_LANGUAGE
    assert "Klingon" in capsys.readouterr().err


def _fake_backend(tmp_path):
    return qb.QwenSidecarBackend(model_repo="fake", python_path=sys.executable,
                                 extra_args=["--fake"], log_path=str(tmp_path / "s.log"))


def test_backend_sends_the_language_per_request(tmp_path):
    b = _fake_backend(tmp_path)
    try:
        assert b.start(timeout=20)
        audio = np.zeros(16000, dtype=np.float32)
        assert b.transcribe(audio, language="en").text.endswith("auto")   # model detects
        assert b.transcribe(audio, language="en+zh").text.endswith("Chinese")
        assert b.transcribe(audio).text.endswith("Chinese")      # no language: sidecar default
    finally:
        b.close()


class _RecBackend:
    def __init__(self):
        self.kw = []
        self.is_ready = True

    def transcribe(self, audio, **kw):
        self.kw.append(kw)
        return qb.TranscriptionResult(text="hello", language="zh")


def test_engine_final_pass_forwards_language():
    rec = _RecBackend()
    eng = qwen_engine.QwenEngine(backend_factory=lambda repo: rec)
    eng.backend, eng.started_ok = rec, True
    eng.transcribe_final(np.zeros(100), language="en")
    eng.transcribe_final(np.zeros(100))
    assert rec.kw[0]["language"] == "en"
    assert "language" not in rec.kw[1]


def test_live_loop_forwards_language():
    rec = _RecBackend()
    frames = [np.zeros((16000, 1), dtype=np.int16)]
    calls = iter([True, False])
    clock = iter(range(0, 100))
    qwen_engine.run_live_loop(rec, lambda: frames, lambda: next(calls, False), lambda c, t: None,
                              language="en", now=lambda: float(next(clock)), sleep=lambda s: None)
    assert rec.kw and all(k.get("language") == "en" for k in rec.kw)


def test_meeting_segment_processor_forwards_language():
    rec = _RecBackend()
    proc = qwen_meeting.QwenSegmentProcessor(rec, language="en")
    proc.insert_audio_chunk(np.zeros(16000, dtype=np.float32))
    proc.process_iter()
    assert rec.kw[0] == {"hotwords": False, "language": "en"}


def test_meeting_default_processor_uses_session_language():
    import meeting
    s = meeting.MeetingSession.__new__(meeting.MeetingSession)
    s._processor_factory = None
    s.backend = _RecBackend()
    s.language = "en"
    assert s._new_processor().language == "en"


def test_dictation_final_text_uses_the_current_language():
    import test_app
    inst = test_app._engine_app()
    inst.language = "en"
    inst._final_text(np.zeros(16000, dtype=np.float32), np.zeros(16000, dtype=np.int16))
    assert inst._qwen.language == "en"
    inst.language = "en+zh"               # menu switch: applies to the next dictation
    inst._final_text(np.zeros(16000, dtype=np.float32), np.zeros(16000, dtype=np.int16))
    assert inst._qwen.language == "en+zh"


def test_meeting_live_engine_pins_the_language_at_start():
    import test_app
    inst = test_app._engine_app()
    inst._qwen.backend = _RecBackend()
    inst.language = "en"
    factory = inst._meeting_live_engine()["processor_factory"]
    inst.language = "en+zh"               # switched mid-meeting
    assert factory().language == "en"


# ── Step 4: English text cleanup ──

import qwen_text  # noqa: E402


@pytest.mark.parametrize("raw, want", [
    ("minimum。Okay, so", "Minimum. Okay, so"),
    ("hello，world！how are you？fine：yes；no、maybe", "Hello, world! How are you? Fine: yes; no, maybe"),
    ("we use an iPhone here", "We use an iPhone here"),
    ("iPhone sales are up. eBay too", "iPhone sales are up. eBay too"),
    ("done.  next   step", "Done. Next step"),
    ("version 3.5 is out", "Version 3.5 is out"),
    ("“quoted”（aside）", "\"quoted\" (aside)"),
    ("", ""),
])
def test_english_cleanup(raw, want):
    assert qwen_text.english_cleanup(raw) == want


def test_english_postprocess_skips_t2s_and_cleans_punctuation():
    assert qwen_text.postprocess("minimum。Okay, so", language="en") == "Minimum. Okay, so"
    # traditional characters are left alone in English mode (no t2s)
    assert "這個" in qwen_text.postprocess("ok 這個", language="en")


def test_english_postprocess_capitalizes_after_a_removed_filler():
    assert qwen_text.postprocess("um, okay then", language="en") == "Okay then"


MIXED_SAMPLES = [
    "這個commit的情況。Okay, so",
    "嗯，我们先看一下 Jira 的 search。",
    "minimum。Okay, so",
    "um, okay then",
    "hello，world！",
    "我我我们先看一下",
    "  ",
]


@pytest.mark.parametrize("raw", MIXED_SAMPLES)
def test_mixed_mode_is_byte_identical_to_the_default(raw):
    for kw in ({}, {"collapse": True}, {"tight": False}, {"strip_filler_words": False}):
        assert qwen_text.postprocess(raw, language="en+zh", **kw) == qwen_text.postprocess(raw, **kw)


def test_mixed_mode_output_is_unchanged():
    # Regression pins on today's behaviour (before the language setting)
    assert qwen_text.postprocess("這個commit的情況。Okay, so") == "这个commit的情况。Okay, so"
    assert qwen_text.postprocess("minimum。Okay, so") == "minimum。Okay, so"


def test_script_cleanup_routes_by_language():
    assert qwen_text.script_cleanup("這個", "en+zh") == "这个"
    assert qwen_text.script_cleanup("這個", None) == "这个"
    assert qwen_text.script_cleanup("minimum。okay", "en") == "Minimum. Okay"


def test_live_loop_cleans_english_text():
    class B:
        def transcribe(self, audio, **kw):
            return qb.TranscriptionResult(text="minimum。okay so", language="en")
    frames = [np.zeros((16000, 1), dtype=np.int16)]
    calls = iter([True, True, True, False])
    clock = iter(range(0, 100))
    shown = qwen_engine.run_live_loop(B(), lambda: frames, lambda: next(calls, False),
                                      lambda c, t: None, language="en",
                                      now=lambda: float(next(clock)), sleep=lambda s: None)
    assert "。" not in shown and shown.startswith("Minimum.")


def test_meeting_segment_cleans_english_text():
    class B:
        def transcribe(self, audio, **kw):
            return qb.TranscriptionResult(text="minimum。okay so", language="en")
    proc = qwen_meeting.QwenSegmentProcessor(B(), language="en")
    proc.insert_audio_chunk(np.zeros(16000, dtype=np.float32))
    assert proc.segment_close() == "Minimum. Okay so"


def test_engine_final_pass_cleans_english_text():
    class B:
        is_ready = True

        def transcribe(self, audio, **kw):
            return qb.TranscriptionResult(text="minimum。okay so", language="en")
    eng = qwen_engine.QwenEngine()
    eng.backend, eng.started_ok = B(), True
    assert eng.transcribe_final(np.zeros(100), language="en") == "Minimum. Okay so"


# ── Step 5: the language used is recorded ──

def test_record_language_codes():
    assert qb.record_language("en") == "en"
    assert qb.record_language("en+zh") == "zh"     # existing readers expect "zh"
    assert qb.record_language(None) == "zh"


def test_backend_result_carries_the_language(tmp_path):
    b = _fake_backend(tmp_path)
    try:
        assert b.start(timeout=20)
        audio = np.zeros(16000, dtype=np.float32)
        assert b.transcribe(audio, language="en").language == "en"
        assert b.transcribe(audio, language="en+zh").language == "zh"
        assert b.transcribe(audio).language == "zh"
    finally:
        b.close()


@pytest.mark.parametrize("code, want", [("en", "en"), ("en+zh", "zh")])
def test_dictation_log_records_the_language(tmp_path, code, want):
    import test_app
    _app, inst = test_app._correction_app(tmp_path, "hello there")
    inst.language = code
    log = tmp_path / "transcripts.jsonl"
    with patch("app.TRANSCRIPT_LOG", str(log)), patch("app.MEETINGS_DIR", str(tmp_path)), \
         patch("app.AUDIO_DIR", str(tmp_path / "audio")), patch("app._DATA_DIR", str(tmp_path)), \
         patch.object(inst, "_auto_paste"), \
         patch("app.save_enhanced_history") as hist:
        inst._do_transcribe(test_app._make_frames(5, 1024))
    assert json.loads(log.read_text().splitlines()[-1])["language"] == want
    assert hist.call_args.kwargs["language"] == want


@pytest.mark.parametrize("code, want", [("en", "en"), ("en+zh", "zh"), (None, "zh")])
def test_meeting_json_records_the_language(tmp_path, code, want):
    import meeting
    s = meeting.MeetingSession(backend=_RecBackend(), language=code)
    with patch("meeting.MEETINGS_DIR", str(tmp_path)):
        s._write_files()
    data = json.loads(next(tmp_path.glob("meeting_*.json")).read_text())
    assert data["language"] == want


# ── English mode: the model detects the language (never translates) ──

def test_english_mode_asks_the_sidecar_to_auto_detect():
    assert qb.sidecar_language("en") == "auto"
    assert qb.sidecar_language("en+zh") == "Chinese"      # mixed mode: unchanged


def _handle(req_language, model_fn):
    req = {"id": 1, "cmd": "transcribe", "pcm16_b64": "AAA=", "language": req_language}
    return qs.handle(req, model_fn)


def test_sidecar_auto_passes_no_language_and_returns_the_detection():
    seen = []
    resp = _handle("auto", lambda a, language: seen.append(language) or ("你好", "zh"))
    assert seen == ["auto"]
    assert resp["text"] == "你好" and resp["language"] == "zh"


def test_sidecar_text_only_model_fn_still_works():
    resp = _handle("Chinese", lambda a, language: "hello")
    assert resp["text"] == "hello" and resp["language"] is None


class _Out:
    def __init__(self, text, language):
        self.text, self.language = text, language


class _Model:
    def __init__(self, language, hotwords_ok=True):
        self.calls, self.out_language, self.hotwords_ok = [], language, hotwords_ok

    def generate(self, audio, **kw):
        if "hotwords" in kw and not self.hotwords_ok:
            raise TypeError("unexpected keyword argument 'hotwords'")
        self.calls.append(kw)
        return _Out("text", self.out_language)


def test_make_run_auto_calls_generate_without_language():
    m = _Model(["Chinese"])
    text, lang = qs.make_run(m)(np.zeros(1600, dtype=np.float32), "auto")
    assert m.calls[0]["language"] is None
    assert (text, lang) == ("text", "zh")


def test_make_run_forced_language_is_unchanged():
    m = _Model(["Chinese"])
    qs.make_run(m)(np.zeros(1600, dtype=np.float32), "Chinese")
    assert m.calls[0]["language"] == "Chinese"


def test_make_run_hotword_fallback_keeps_auto():
    m = _Model(["English"], hotwords_ok=False)
    text, lang = qs.make_run(m)(np.zeros(1600, dtype=np.float32), "auto", ["Jira"])
    assert m.calls == [{"language": None, "max_tokens": qs.MIN_TOKENS}] and lang == "en"


@pytest.mark.parametrize("raw, want", [
    (["English"], "en"), (["Chinese"], "zh"), ("Chinese", "zh"),
    (["Chinese", "English", "Chinese"], "zh"), (["", "English"], "en"),
    (["Japanese"], "japanese"), (["None"], None), ([], None), (None, None),
])
def test_normalize_language(raw, want):
    assert qs.normalize_language(raw) == want


def test_fake_sidecar_detects_english_unless_asked_for_chinese(tmp_path):
    b = _fake_backend(tmp_path)
    try:
        assert b.start(timeout=20)
        audio = np.zeros(16000, dtype=np.float32)
        assert b.transcribe(audio, language="en").language == "en"
        assert b.transcribe(audio, language="en+zh").language == "zh"
    finally:
        b.close()


@pytest.mark.parametrize("setting, detected, want", [
    ("en", "en", "en"), ("en", None, "en"), ("en", "", "en"), ("en", "japanese", "en"),
    ("en", "zh", "en+zh"),
    ("en+zh", "en", "en+zh"), ("en+zh", "zh", "en+zh"), (None, "en", "en+zh"),
])
def test_cleanup_language_follows_the_detection_in_english_mode(setting, detected, want):
    assert qwen_text.cleanup_language(setting, detected) == want


class _Detects:
    is_ready = True

    def __init__(self, text, language):
        self.text, self.language = text, language

    def transcribe(self, audio, **kw):
        return qb.TranscriptionResult(text=self.text, language=self.language)


def test_engine_keeps_chinese_speech_in_english_mode(caplog):
    eng = qwen_engine.QwenEngine()
    eng.backend, eng.started_ok = _Detects("這是測試。", "zh"), True
    with caplog.at_level(logging.INFO):
        assert eng.transcribe_final(np.zeros(100), language="en") == "这是测试。"
        eng.transcribe_final(np.zeros(100), language="en")
    assert eng.last_language == "zh"
    assert sum("kept as Chinese" in r.message for r in caplog.records) == 1


def test_engine_english_detection_uses_english_cleanup():
    eng = qwen_engine.QwenEngine()
    eng.backend, eng.started_ok = _Detects("minimum。okay so", "en"), True
    assert eng.transcribe_final(np.zeros(100), language="en") == "Minimum. Okay so"
    assert eng.last_language == "en"


def test_live_loop_cleans_each_chunk_by_its_detection():
    frames = [np.zeros((16000, 1), dtype=np.int16)]
    calls = iter([True, True, False])
    clock = iter(range(0, 100))
    shown = qwen_engine.run_live_loop(_Detects("這是", "zh"), lambda: frames,
                                      lambda: next(calls, False), lambda c, t: None,
                                      language="en", now=lambda: float(next(clock)),
                                      sleep=lambda s: None)
    assert shown == "这是"


def test_meeting_segment_keeps_chinese_in_english_mode():
    proc = qwen_meeting.QwenSegmentProcessor(_Detects("這是測試", "zh"), language="en")
    proc.insert_audio_chunk(np.zeros(16000, dtype=np.float32))
    assert proc.segment_close() == "这是测试"
    assert proc.last_language == "zh"


def test_record_language_prefers_the_detection_in_english_mode():
    assert qb.record_language("en", "zh") == "zh"
    assert qb.record_language("en", None) == "en"
    assert qb.record_language("en+zh", "en") == "zh"   # mixed mode: unchanged


def test_dictation_log_records_the_detected_language(tmp_path):
    import test_app
    _app, inst = test_app._correction_app(tmp_path, "hello there")
    inst.language = "en"
    inst._qwen.last_language = "zh"
    log = tmp_path / "transcripts.jsonl"
    with patch("app.TRANSCRIPT_LOG", str(log)), patch("app.MEETINGS_DIR", str(tmp_path)), \
         patch("app.AUDIO_DIR", str(tmp_path / "audio")), patch("app._DATA_DIR", str(tmp_path)), \
         patch.object(inst, "_auto_paste"), \
         patch("app.save_enhanced_history") as hist:
        inst._do_transcribe(test_app._make_frames(5, 1024))
    assert json.loads(log.read_text().splitlines()[-1])["language"] == "zh"
    assert hist.call_args.kwargs["language"] == "zh"


def test_meeting_json_records_the_detected_language(tmp_path):
    import meeting
    s = meeting.MeetingSession(backend=_RecBackend(), language="en")
    s.detected_language = "zh"
    with patch("meeting.MEETINGS_DIR", str(tmp_path)):
        s._write_files()
    data = json.loads(next(tmp_path.glob("meeting_*.json")).read_text())
    assert data["language"] == "en" and data["detected_language"] == "zh"


def test_meeting_final_transcript_keeps_the_detected_language(tmp_path):
    import meeting
    s = meeting.MeetingSession(backend=_RecBackend(), language="en")
    with patch("meeting.MEETINGS_DIR", str(tmp_path)):
        s.transcript_path = s._write_files()
        s.detected_language = "zh"
        s.write_final_transcript("这是", "Qwen3, full pass")
    data = json.loads(next(tmp_path.glob("meeting_*.json")).read_text())
    assert data["detected_language"] == "zh"
