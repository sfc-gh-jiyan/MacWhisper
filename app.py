"""
MacWhisper - macOS Menu Bar App  v0.8.1
Hold Right Option to record, release to transcribe
Ctrl + Shift + M  switch model
Ctrl + Shift + S  toggle live subtitles (show preview while recording)

v0.5: LocalAgreement architecture — word-level confirmation,
      dual-color overlay, Silero VAD, pluggable ASR backend.
"""

__version__ = "0.8.1"

import json
import io
import logging
import threading
import os
import time
import queue
import subprocess
import shlex
import sys
import traceback
import glob
import wave
import datetime

import certifi
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

# ── NSBundle swizzle ───────────────────────────────────────
# Homebrew's framework Python contains Python.app which hijacks
# NSBundle.mainBundle(), making it return Python.app's bundle instead
# of MacWhisper.app's.  This breaks LSUIElement (menu-bar-only mode)
# and the status bar icon.  We fix it by swizzling mainBundle at the
# ObjC runtime level before any AppKit code reads it.
import ctypes, ctypes.util  # noqa: E401,E402
_objc_lib = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
_swizzle_prevent_gc = None  # prevent GC of ctypes callback

def _swizzle_main_bundle():
    """Override NSBundle.mainBundle() to return MacWhisper.app's bundle."""
    global _swizzle_prevent_gc
    import objc
    from Foundation import NSBundle as _NSB

    _app_path = "/Applications/MacWhisper.app"
    if not os.path.isdir(_app_path):
        return  # not installed as .app — nothing to fix

    _custom = _NSB.bundleWithPath_(_app_path)
    if _custom is None:
        return

    lib = _objc_lib  # noqa: F821 — defined at module level before this function
    for fn, res, args in [
        ("objc_getClass",         ctypes.c_void_p, [ctypes.c_char_p]),
        ("sel_registerName",      ctypes.c_void_p, [ctypes.c_char_p]),
        ("class_getClassMethod",  ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_void_p]),
        ("method_setImplementation", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_void_p]),
    ]:
        f = getattr(lib, fn)
        f.restype, f.argtypes = res, args

    cls = lib.objc_getClass(b"NSBundle")
    sel = lib.sel_registerName(b"mainBundle")
    method = lib.class_getClassMethod(cls, sel)
    if not method:
        return

    _ptr = objc.pyobjc_id(_custom)
    _IMP = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)

    def _replacement(self, _cmd):
        return _ptr

    _swizzle_prevent_gc = _IMP(_replacement)
    lib.method_setImplementation(method, _swizzle_prevent_gc)

_swizzle_main_bundle()
del _swizzle_main_bundle, _objc_lib  # one-shot; clean up namespace
# ── end NSBundle swizzle ───────────────────────────────────

from AppKit import NSApplication, NSImage
from PyObjCTools import AppHelper

_app = NSApplication.sharedApplication()
_app.setActivationPolicy_(1)  # NSApplicationActivationPolicyAccessory

_bundle_icon = os.path.join(os.path.dirname(sys.argv[0]), "..", "Resources", "AppIcon.icns") if ".app" in sys.argv[0] else None
if _bundle_icon and os.path.exists(_bundle_icon):
    _app.setApplicationIconImage_(NSImage.alloc().initByReferencingFile_(_bundle_icon))

import numpy as np
import rumps
import pyperclip
import update_check  # noqa: E402
import sounddevice as sd
import audio_capture
from pynput import keyboard
from ApplicationServices import AXIsProcessTrusted

# ── New modular imports ──────────────────────────────────
from vad import VoiceActivityDetector
from overlay import create_overlay, update_overlay, destroy_overlay
from subtitle_export import save_enhanced_history
from meeting import MeetingSession, MEETINGS_DIR
from meeting_labels import source_label as _seg_source_label
import crash_guard
import private_dirs
import error_alert
import qwen_backend
import qwen_engine
import qwen_text
import beautifier
import settings_window
import shortcuts
import correction_flow
import correction_report
import learn
import llm_backend
import vocab_miner
import vocabulary
import quit_guard
import single_instance
from qwen_backend import QwenBusy, QwenUnavailable
import permissions
import permission_guide
import setup_wizard

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────
SAMPLE_RATE = 16000
MIN_CHUNK_SIZE = 1.0          # seconds — LocalAgreement confirmation latency ≈ 2x this
MAX_BUFFER_S = 8.0            # audio buffer cap (seconds) — balance inference speed vs context

_DATA_DIR = os.path.expanduser("~/.macwhisper")
CONFIG_PATH = os.path.join(_DATA_DIR, "config.json")
OVERLAY_FRAME_PATH = os.path.join(_DATA_DIR, "overlay.json")
LOG_DIR = os.path.join(_DATA_DIR, "logs")
CRASH_LOG_PATH = os.path.join(LOG_DIR, "crash.log")
ERROR_REPORT_PATH = os.path.join(LOG_DIR, "error_report.md")
RUN_MARKER_PATH = os.path.join(_DATA_DIR, ".running")
# Permission statuses seen at the last launch (tells a macOS relaunch from a crash)
PERMISSION_SNAPSHOT_PATH = os.path.join(_DATA_DIR, "last_permissions.json")
INSTANCE_LOCK_PATH = os.path.join(_DATA_DIR, ".instance.lock")
_INSTANCE_LOCK = None  # held for the whole process (GC would release the lock)


def _stream_is_file(stream, path: str) -> bool:
    """True if `stream` writes to the file at `path` (same device + inode)."""
    try:
        a = os.fstat(stream.fileno())
        b = os.stat(path)
    except (OSError, ValueError, AttributeError, io.UnsupportedOperation):
        return False
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def _input_monitoring_granted():
    """True/False from macOS (CGPreflightListenEventAccess); None if unknown."""
    try:
        import Quartz
        return bool(Quartz.CGPreflightListenEventAccess())
    except Exception:
        return None


def _permission_status() -> dict:
    """Ask macOS directly — the hotkeys need both, for THIS app identity."""
    return {"accessibility": bool(AXIsProcessTrusted()),
            "input_monitoring": _input_monitoring_granted()}


def _previous_crash_tail(marker) -> str | None:
    """crash.log tail if the last run crashed, else None.

    Also saves this launch's permission statuses. An unclean exit with no
    fault output right after a permission change is macOS's "Quit & Reopen",
    not a crash: logged, no alert.
    """
    statuses = {perm.key: permissions.status(perm.key) for perm in permissions.PERMISSIONS}
    changed = crash_guard.permissions_changed(PERMISSION_SNAPSHOT_PATH, statuses)
    if not marker.previous_run_crashed():
        return None
    tail = crash_guard.read_tail(CRASH_LOG_PATH)
    if crash_guard.ended_by_permission_relaunch(tail, changed):
        logger.warning("Previous run was ended by macOS (permission change) — not a crash")
        return None
    logger.error("Previous MacWhisper run did not exit cleanly; crash.log tail:\n%s", tail)
    return tail


def _notify_already_running() -> None:
    """Tell the user why a second launch did nothing (no rumps app yet)."""
    import subprocess
    try:
        subprocess.run(
            ["osascript", "-e", 'display notification "MacWhisper is already running '
             '— look for it in the menu bar." with title "MacWhisper"'],
            timeout=5, check=False,
        )
    except Exception:
        pass


def _claim_single_instance() -> bool:
    """True if this process is the only MacWhisper; otherwise notify and return False."""
    global _INSTANCE_LOCK
    _INSTANCE_LOCK = single_instance.acquire(INSTANCE_LOCK_PATH)
    if _INSTANCE_LOCK is not None:
        return True
    logging.getLogger(__name__).warning(
        "MacWhisper is already running (pid %s) — exiting this launch",
        single_instance.holder_pid(INSTANCE_LOCK_PATH))
    _notify_already_running()
    return False
HOTKEY_RESTART_DELAY_S = 2.0   # backoff base when the pynput listener dies
# A combo pressed again without a release within this window is macOS key
# auto-repeat (holding the keys), not a new press.
COMBO_REPEAT_WINDOW_S = 1.5
# Less speech than this (Silero VAD) = silence: a lone vocabulary word is an echo
MIN_SPEECH_MS = 200
# Meeting start/stop ignores further toggles for this long (double start/stop)
MEETING_TOGGLE_COOLDOWN_S = 1.0

# Set by __main__ when the previous run did not exit cleanly (crash.log tail)
_PREVIOUS_CRASH_TAIL: str | None = None

MODEL_OPTIONS = {
    "Small (Fast)":      "mlx-community/whisper-small-mlx",
    "Medium (Accurate)": "mlx-community/whisper-medium-mlx",
    "Large (Best)":      "mlx-community/whisper-large-v3-mlx",
}
MODEL_KEYS = list(MODEL_OPTIONS.keys())

# Qwen3-ASR models run in a separate sidecar process (.venv-qwen). Qwen3 is
# the only engine (B): Whisper is no longer offered, loaded or used as fallback.
QWEN_MODEL_OPTIONS = {
    "Qwen3 0.6B (Fast, zh+en)": "mlx-community/Qwen3-ASR-0.6B-bf16",
    "Qwen3 1.7B (Best, zh+en)": "mlx-community/Qwen3-ASR-1.7B-bf16",
}
ALL_MODEL_OPTIONS = dict(QWEN_MODEL_OPTIONS)
ALL_MODEL_KEYS = list(ALL_MODEL_OPTIONS.keys())
DEFAULT_QWEN_MODEL = QWEN_MODEL_OPTIONS["Qwen3 0.6B (Fast, zh+en)"]
# English mode (Language ▸ English) uses NVIDIA Parakeet TDT 0.6B v2 (CC-BY-4.0):
# English-only and faster; "English + 中文" keeps the selected Qwen3 model.
PARAKEET_MODEL = "mlx-community/parakeet-tdt-0.6b-v2"
PARAKEET_LABEL = "Parakeet v2 (English mode)"
ENGLISH_MODE_NOTE = "English mode uses Parakeet v2"


_flag_listener_cache: dict = {}


def _flag_listener_cls(base):
    """Subclass of `base` (pynput keyboard.Listener) that hands each event's
    own modifier flags to the app.

    The app resyncs its modifier tracking (a lost key release must not leave
    a modifier stuck). It must use the flags carried by the event being
    handled, not the keyboard state "now": by the time a fast ⌃⌥M is
    processed the keys may already be up, and the shortcut would be lost.
    The flags are stored on `sink._event_flags` right before pynput calls
    on_press/on_release, on the same thread.

    Built from the CURRENT keyboard.Listener at listener start, so tests that
    patch keyboard.Listener (the restart watchdog test) still take effect.
    """
    cls = _flag_listener_cache.get(base)
    if cls is not None:
        return cls

    class FlagListener(base):
        def __init__(self, sink, **kwargs):
            super().__init__(**kwargs)
            self._mw_sink = sink

        def _handle_message(self, proxy, event_type, event, refcon, injected):
            try:
                import Quartz
                self._mw_sink._event_flags = int(Quartz.CGEventGetFlags(event))
            except Exception:
                self._mw_sink._event_flags = None   # no resync for this event
            return super()._handle_message(proxy, event_type, event, refcon, injected)

    _flag_listener_cache[base] = cls = FlagListener
    return cls


def initial_engine(cfg: dict, qwen_env_exists: bool) -> str:
    """Qwen3 is the only engine; an old "whisper" setting is migrated."""
    return "qwen"


def migrated_qwen_model(cfg: dict) -> str:
    """Qwen3 model from config. Whisper users get the closest match:
    Large -> 1.7B (best), anything else -> 0.6B (fast)."""
    repo = cfg.get("qwen_model")
    if repo in QWEN_MODEL_OPTIONS.values():
        return repo
    if cfg.get("engine") == "whisper" and "large" in str(cfg.get("current_model", "")):
        return QWEN_MODEL_OPTIONS["Qwen3 1.7B (Best, zh+en)"]
    return DEFAULT_QWEN_MODEL


# Transcription language for dictation, live subtitles and meetings.
# "en+zh" is the original Chinese-first mode that keeps code-switched English.
LANGUAGE_OPTIONS = {"en": "English", "en+zh": "English + 中文"}
NEW_INSTALL_LANGUAGE = "en"
UPGRADE_LANGUAGE = "en+zh"   # existing installs keep today's behaviour


def initial_language(cfg: dict, config_exists: bool) -> str:
    """Language from config. A brand-new install gets English; an existing
    config.json without the key keeps the original zh+en behaviour."""
    default = UPGRADE_LANGUAGE if config_exists else NEW_INSTALL_LANGUAGE
    if "language" not in cfg:
        if config_exists:
            logger.info("Config has no language setting — keeping %s (existing install)", default)
        return default
    lang = cfg.get("language")
    if lang in LANGUAGE_OPTIONS:
        return lang
    logger.warning("Invalid language setting %r — using %s", lang, default)
    return default

HISTORY_DIR = _DATA_DIR
AUDIO_DIR = os.path.join(_DATA_DIR, "audio")
# Push to Talk recordings Qwen3 could not transcribe (menu: Retry Last Failed Recording)
FAILED_DIR = os.path.join(_DATA_DIR, "failed")
QWEN_WAIT_S = 60.0       # a dictation right after launch waits this long for Qwen3 to load
PTT_ENGINE_WAIT_S = 15.0 # a dictation never queues longer than this behind another request
FINAL_PASS_S_PER_AUDIO_S = 0.07  # meeting final pass speed seen in logs (1321s audio in 80s)
FINALIZING_NOTICE_EVERY_S = 10.0
TRANSCRIPT_LOG = os.path.join(_DATA_DIR, "transcripts.jsonl")
VOCAB_PATH = os.path.join(_DATA_DIR, "vocabulary.json")
CORRECTIONS_REPORT_PATH = os.path.join(_DATA_DIR, "corrections.md")
MINER_STATE_PATH = os.path.join(_DATA_DIR, "vocab_miner.json")
MINER_INTERVAL_S = 24 * 3600      # learn new vocabulary at most once a day
MINER_CHECK_S = 30 * 60           # how often to check whether a run is due
REVIEW_IDLE_S = 120               # ask about suggestions only after 2 min without dictation
SUBTITLE_LOG = os.path.join(_DATA_DIR, "subtitles.jsonl")


def _ensure_history_dirs():
    os.makedirs(AUDIO_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)


def _migrate_old_data():
    """One-time migration from old locations to ~/.macwhisper/."""
    import shutil
    _ensure_history_dirs()

    old_config = os.path.expanduser("~/.macwhisper_config.json")
    if os.path.isfile(old_config) and not os.path.isfile(CONFIG_PATH):
        shutil.move(old_config, CONFIG_PATH)
        print(f"[MIGRATE] Moved config: {old_config} -> {CONFIG_PATH}")

    _project_dir = os.path.dirname(os.path.abspath(__file__))
    old_history = os.path.join(_project_dir, "history")

    old_audio = os.path.join(old_history, "audio")
    if os.path.isdir(old_audio):
        for fname in os.listdir(old_audio):
            src = os.path.join(old_audio, fname)
            dst = os.path.join(AUDIO_DIR, fname)
            if os.path.isfile(src) and not os.path.exists(dst):
                shutil.move(src, dst)
        if os.path.isdir(old_audio) and not os.listdir(old_audio):
            os.rmdir(old_audio)
        print(f"[MIGRATE] Moved audio files: {old_audio} -> {AUDIO_DIR}")

    old_transcript = os.path.join(old_history, "transcripts.jsonl")
    if os.path.isfile(old_transcript) and not os.path.isfile(TRANSCRIPT_LOG):
        shutil.move(old_transcript, TRANSCRIPT_LOG)
        print(f"[MIGRATE] Moved transcripts: {old_transcript} -> {TRANSCRIPT_LOG}")
    elif os.path.isfile(old_transcript) and os.path.isfile(TRANSCRIPT_LOG):
        with open(old_transcript, "r", encoding="utf-8") as src:
            data = src.read()
        if data.strip():
            with open(TRANSCRIPT_LOG, "a", encoding="utf-8") as dst:
                dst.write(data)
        os.remove(old_transcript)
        print(f"[MIGRATE] Merged transcripts: {old_transcript} -> {TRANSCRIPT_LOG}")

    old_subtitle = os.path.join(old_history, "subtitles.jsonl")
    if os.path.isfile(old_subtitle) and not os.path.isfile(SUBTITLE_LOG):
        shutil.move(old_subtitle, SUBTITLE_LOG)
        print(f"[MIGRATE] Moved subtitles: {old_subtitle} -> {SUBTITLE_LOG}")
    elif os.path.isfile(old_subtitle) and os.path.isfile(SUBTITLE_LOG):
        with open(old_subtitle, "r", encoding="utf-8") as src:
            data = src.read()
        if data.strip():
            with open(SUBTITLE_LOG, "a", encoding="utf-8") as dst:
                dst.write(data)
        os.remove(old_subtitle)
        print(f"[MIGRATE] Merged subtitles: {old_subtitle} -> {SUBTITLE_LOG}")

    if os.path.isdir(old_history) and not os.listdir(old_history):
        os.rmdir(old_history)

    old_logs = os.path.join(_project_dir, "logs")
    if os.path.isdir(old_logs):
        for fname in os.listdir(old_logs):
            src = os.path.join(old_logs, fname)
            dst = os.path.join(LOG_DIR, fname)
            if os.path.isfile(src) and not os.path.exists(dst):
                shutil.move(src, dst)
        if os.path.isdir(old_logs) and not os.listdir(old_logs):
            os.rmdir(old_logs)
        print(f"[MIGRATE] Moved logs: {old_logs} -> {LOG_DIR}")


MEETING_TRACK_LABELS = {"mic": "Mic", "remote": "Remote"}


def _is_dual(session) -> bool:
    """True only for a real dual-channel session (mocks and old sessions: False)."""
    return getattr(session, "_dual_channel", False) is True

class TranscriberApp(rumps.App):

    # ── Config ────────────────────────────────────────────────

    def _load_config(self):
        try:
            with open(CONFIG_PATH) as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _save_config(self):
        cfg = {
            "current_model": self.current_model,
            "live_mode": self.live_mode,
            "meeting_subtitles": self.meeting_subtitles,
            "save_meeting_audio": self.save_meeting_audio,
            "save_audio": self.save_audio,
            "log_level": self.log_level,
            "engine": getattr(self, "engine", "qwen"),
            "qwen_model": getattr(self, "qwen_model", DEFAULT_QWEN_MODEL),
            "qwen_strip_fillers": getattr(self, "qwen_strip_fillers", True),
            "collapse_repeats": getattr(self, "collapse_repeats", True),
            "paste_style": getattr(self, "paste_style", "original"),
            "custom_style": getattr(self, "custom_style", ""),
            "qwen_tight_spacing": getattr(self, "qwen_tight_spacing", True),
            "meeting_final_pass": getattr(self, "meeting_final_pass", True),
            "shortcuts": getattr(self, "shortcuts", None) or shortcuts.merged({}),
            "auto_update_check": getattr(self, "auto_update_check", True),
            "update_check": dict(getattr(self, "_update_state", None) or {}),
            "language": getattr(self, "language", UPGRADE_LANGUAGE),
        }
        with open(CONFIG_PATH, "w") as f:
            json.dump(cfg, f)

    # ── Init ──────────────────────────────────────────────────

    def __init__(self):
        _migrate_old_data()
        config_exists = os.path.isfile(CONFIG_PATH)
        cfg = self._load_config()
        # Translate to English was Whisper-only; removed with Qwen3-only (B)
        if cfg.get("translate_mode"):
            logger.warning("Translate to English was on — removed (Qwen3 only transcribes)")
        self.current_model  = cfg.get("current_model", MODEL_OPTIONS["Medium (Accurate)"])
        self.live_mode      = cfg.get("live_mode", False)
        self.meeting_subtitles = cfg.get("meeting_subtitles", True)
        # Off by default: recording participants requires their consent
        self.save_meeting_audio = cfg.get("save_meeting_audio", False)
        self.save_audio     = cfg.get("save_audio", False)
        self.log_level      = cfg.get("log_level", "WARNING")
        # Qwen3-ASR is the only engine (B); "engine"/"current_model" are legacy
        if cfg.get("engine") == "whisper":
            logger.warning("Whisper engine setting migrated to Qwen3 (%s)", migrated_qwen_model(cfg))
        self.engine = initial_engine(cfg, os.path.isfile(qwen_backend.default_python_path()))
        self.qwen_model = migrated_qwen_model(cfg)
        self.qwen_strip_fillers = cfg.get("qwen_strip_fillers", True)
        self.collapse_repeats = cfg.get("collapse_repeats", True)
        style = cfg.get("paste_style", "original")
        self.paste_style = style if style in beautifier.LEVEL_KEYS else "original"
        self.custom_style = str(cfg.get("custom_style", "") or "")
        self.qwen_tight_spacing = cfg.get("qwen_tight_spacing", True)
        # Re-transcribe meetings with Qwen3 from in-memory audio (never written to disk)
        self.meeting_final_pass = cfg.get("meeting_final_pass", True)
        # Keyboard shortcuts (v0.7.1): defaults fill anything missing/invalid
        self.shortcuts = shortcuts.merged(cfg.get("shortcuts"))
        # Update check (notify only): daily auto-check state lives in config.json
        self.auto_update_check = cfg.get("auto_update_check", True)
        state = cfg.get("update_check")
        self._update_state = dict(state) if isinstance(state, dict) else {}
        self.language = initial_language(cfg, config_exists)
        if cfg.get("language") != self.language:
            self._save_config()   # persist the migrated / default language once
        self._apply_shortcut_hints()
        # Self-correction: user vocabulary, deterministic rules, learning
        self.correction = correction_flow.CorrectionFlow(
            vocabulary.Vocabulary.load(VOCAB_PATH), on_change=self._sync_hotwords)

        # Meeting mode state
        self._meeting_session: MeetingSession | None = None

        idle_icon = "🎙"
        super().__init__(idle_icon, quit_button="Quit")

        # Model menu items
        self.model_items = {}
        model_menu_items = []
        for label, repo in ALL_MODEL_OPTIONS.items():
            prefix = "✅" if label == self._active_model_label() else "  "
            title = f"{prefix} {label}"
            item = rumps.MenuItem(title, callback=self._make_model_callback(label))
            self.model_items[label] = item
            model_menu_items.append(item)

        live_prefix = "✅" if self.live_mode else "  "
        live_label = "On" if self.live_mode else "Off"

        self.item_live = rumps.MenuItem(f"{live_prefix} Live Subtitles: {live_label}", callback=self._toggle_live_mode)

        save_audio_prefix = "✅" if self.save_audio else "  "
        save_audio_label = "On" if self.save_audio else "Off"
        self.item_save_audio = rumps.MenuItem(f"{save_audio_prefix} Save Audio: {save_audio_label}", callback=self._toggle_save_audio)

        self.item_meeting = rumps.MenuItem("   Meeting Mode: Off", callback=self._toggle_meeting_mode)

        msub_prefix = "✅" if self.meeting_subtitles else "  "
        msub_label = "On" if self.meeting_subtitles else "Off"
        self.item_meeting_subtitles = rumps.MenuItem(
            f"{msub_prefix} Meeting Subtitles: {msub_label}",
            callback=self._toggle_meeting_subtitles,
        )

        msa_prefix = "✅" if self.save_meeting_audio else "  "
        msa_label = "On" if self.save_meeting_audio else "Off"
        self.item_save_meeting_audio = rumps.MenuItem(
            f"{msa_prefix} Save Meeting Audio: {msa_label}",
            callback=self._toggle_save_meeting_audio,
        )

        # v0.7.1: slim menu (status, models, meeting, Settings…). Every option
        # lives in the Settings window; the item_* objects are still kept so
        # the existing toggle handlers can update their titles unchanged.
        self._settings = None
        self.menu = self._build_menu()
        self.status_item    = self.menu["Status: Ready"]

        # Hold-to-record state
        self.recording     = False
        self.frames        = []
        self.stream        = None
        self._stream_lock  = threading.Lock()  # guards self.stream open/close
        self._rec_gen      = 0                 # recording generation token
        self._idle_icon    = idle_icon

        # Error reporting — every failure must reach the user, never silent
        self._reporter = crash_guard.ErrorReporter(alert=self._show_error)
        crash_guard.install_thread_excepthook(self._reporter)
        self._hotkey_stop = threading.Event()
        self._miner_lock = threading.Lock()
        threading.Thread(target=self._vocab_miner_scheduler, daemon=True,
                         name="vocab-miner-scheduler").start()
        threading.Thread(target=self._update_check_scheduler, daemon=True,
                         name="update-check-scheduler").start()

        # Hotkey modifier tracking ({"ctrl", "alt", "shift", "cmd"} held now)
        self._held_mods: set = set()
        self._ptt_cancelled = False   # PTT key turned out to be part of a combo
        self._shortcuts_paused = False  # True while Settings records a shortcut
        self._combo_down: dict = {}     # combo spec -> last press time (until released)
        self._event_flags = None        # modifier flags of the event being handled
        self._key_event_received = False

        # Live subtitle overlay state
        self._overlay_panel    = None
        self._overlay_mode     = None
        self._overlay_text     = None
        self._last_overlay_key = None   # (confirmed, unconfirmed) dedup

        self._live_loop_done = threading.Event()
        self._live_loop_done.set()  # initially "done" (no loop running)

        # Qwen3 sidecar: the only speech engine
        self._qwen: qwen_engine.QwenEngine | None = None
        self._qwen_alerted = False
        if self.engine == "qwen":
            self._start_qwen()
        self._beautify_llm = None
        if self.paste_style != "original":
            self._start_beautifier()

        # VAD — created once, reset() per recording (avoids reloading Silero model)
        self._vad: VoiceActivityDetector | None = None
        self._vad_available = False
        try:
            self._vad = VoiceActivityDetector(
                threshold=0.5, min_silence_ms=800, min_speech_ms=250,
            )
            self._vad_available = True
        except Exception:
            print("[WARN] VAD unavailable at startup")

        # Workers
        self.transcribe_queue = queue.Queue()
        threading.Thread(target=self._transcription_worker, daemon=True).start()
        threading.Thread(target=self._start_hotkey_listener, daemon=True).start()
        threading.Thread(target=self._check_permissions, daemon=True).start()

    @rumps.timer(2)
    def _report_previous_crash(self, sender):
        """One-shot: if the last run died, tell the user (needs a live event loop)."""
        sender.stop()
        tail = _PREVIOUS_CRASH_TAIL
        if tail is None:
            return
        last = "\n".join(tail.splitlines()[-6:]) or "(no details captured)"
        self._show_error(
            "⚠️ MacWhisper crashed last time",
            "The previous session ended unexpectedly. Anything you said right "
            "before that may not have been transcribed.\n\n"
            f"Last lines of crash.log:\n{last}",
        )

    # ── Main-thread UI helpers ────────────────────────────────
    # AppKit raises NSInternalInconsistencyException (or aborts the process)
    # when menu/window state is modified off the main thread. All UI writes
    # from worker/hotkey threads go through _on_main.

    @staticmethod
    def _on_main(fn):
        from Foundation import NSThread
        if NSThread.isMainThread():
            fn()
        else:
            AppHelper.callAfter(fn)

    def _set_status(self, text):
        item = self.status_item
        self._on_main(lambda: setattr(item, "title", f"Status: {text}"))

    def _set_title(self, icon):
        def apply():
            self.title = icon
        self._on_main(apply)

    def _show_error(self, title, message):
        """Persistent red alert + notification. Safe from any thread."""
        def apply():
            error_alert.show_error_alert(title, message, frame_path=OVERLAY_FRAME_PATH)
            try:
                rumps.notification(title, "", message.splitlines()[0])
            except Exception:
                logger.debug("notification failed", exc_info=True)
        self._on_main(apply)

    def _guarded(self, fn, where):
        """Wrap a callback so exceptions are reported instead of propagating.

        pynput stops the whole keyboard listener on any unhandled exception,
        which silently disables the Option key — never let one escape.

        pynput inspects the callback's signature and passes as many args as
        it accepts (a *args callback gets (key, injected)), so trim to the
        wrapped function's own arity.
        """
        import inspect
        try:
            arity = len(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            arity = None

        def inner(*args):
            if arity is not None:
                args = args[:arity]
            try:
                return fn(*args)
            except Exception as e:
                self._reporter.report(where, e, while_recording=getattr(self, "recording", False))
        return inner

    # ── Model switching ───────────────────────────────────────

    def _make_model_callback(self, label):
        def cb(_):
            self._set_model(label)
        return cb

    def _build_language_menu(self):
        """Language ▸ English / English + 中文 (checkmark on the active one)."""
        self.item_language = rumps.MenuItem("Language")
        self.language_items = {}
        for code, label in LANGUAGE_OPTIONS.items():
            item = rumps.MenuItem(label, callback=lambda _, c=code: self._set_language(c))
            item.state = 1 if code == getattr(self, "language", UPGRADE_LANGUAGE) else 0
            self.language_items[code] = item
            self.item_language.add(item)
        return self.item_language

    def _set_language(self, code: str) -> None:
        """Takes effect from the next recording / meeting (read per request)."""
        if code not in LANGUAGE_OPTIONS:
            raise ValueError(f"unknown language: {code}")
        old_model = self._asr_model() if hasattr(self, "qwen_model") else None
        old, self.language = getattr(self, "language", UPGRADE_LANGUAGE), code
        for c, item in getattr(self, "language_items", {}).items():
            item.state = 1 if c == code else 0
        logger.info("Language switched: %s -> %s", old, code)
        self._parakeet_failed = False          # a new switch tries Parakeet again
        self._switch_asr_model(old_model)
        self._save_config()

    def _switch_asr_model(self, old_model: str) -> None:
        """Reload the sidecar when the language changed the model (one model loaded)."""
        if old_model is None:      # not fully set up (no model chosen yet)
            return
        new_model = self._asr_model()
        if new_model == old_model:
            return
        logger.info("ASR model for language %s: %s -> %s", self.language, old_model, new_model)
        self._qwen_alerted = False
        self._start_qwen()
        refresh = getattr(self, "_refresh_settings", None)
        self._refresh_model_menu()
        if refresh:
            refresh()

    def _parakeet_load_failed(self, err: str) -> bool:
        """Parakeet could not load (offline, …): use the selected Qwen3 model in
        English mode (auto-detect). True if this was a Parakeet failure."""
        if self._asr_model() != PARAKEET_MODEL:
            return False
        logger.error("English model %s failed to load (%s) — falling back to %s",
                     PARAKEET_MODEL, err, self.qwen_model)
        self._parakeet_failed = True
        self._notify("MacWhisper", "Could not load the English model — using Qwen3 in English mode",
                     str(err or "")[:200])
        self._start_qwen()
        return True

    def _note_empty_english(self, text: str, model: str | None) -> None:
        """Parakeet heard no English (e.g. Chinese speech): say so, paste nothing."""
        from model_revisions import model_family
        if text or model_family(model or "") != "parakeet":
            return
        logger.warning("English mode: Parakeet returned no text (no English speech?)")
        self._set_status("No English speech recognised")
        self._notify("MacWhisper", "No English speech recognised (English mode)",
                     "Switch Language to English + 中文 for Chinese speech")

    def _build_menu(self) -> list:
        settings = rumps.MenuItem("Settings…", callback=self._open_settings, key=",")
        report = rumps.MenuItem("Error Report (7 days)…", callback=self._open_error_report)
        updates = rumps.MenuItem("Check for Updates…", callback=self._check_for_updates)
        self.item_auto_update = rumps.MenuItem("Check for Updates Automatically",
                                               callback=self._toggle_auto_update_check)
        self.item_auto_update.state = 1 if getattr(self, "auto_update_check", True) else 0
        retry = rumps.MenuItem("Retry Last Failed Recording", callback=self._retry_failed_recording)
        copy_last = rumps.MenuItem("Copy Last Transcript", callback=self._copy_last_transcript)
        add_fix = rumps.MenuItem("Add Correction…", callback=self._add_correction_dialog)
        fixes = rumps.MenuItem("Corrections & Vocabulary…", callback=self._open_corrections)
        mine = rumps.MenuItem("Learn New Vocabulary Now", callback=lambda _: threading.Thread(
            target=self._run_vocab_miner, kwargs={"manual": True}, daemon=True).start())
        review = rumps.MenuItem("Review Suggestions…", callback=lambda _: self._review_suggestions(force=True))
        perms = rumps.MenuItem("Permissions…",
                               callback=lambda _: self._open_permission_wizard(from_menu=True))
        return [
            rumps.MenuItem("Status: Ready"),
            rumps.separator,
            *[self.model_items[label] for label in ALL_MODEL_KEYS],
            self._build_language_menu(),
            rumps.separator,
            self.item_meeting,
            rumps.separator,
            add_fix,
            fixes,
            review,
            mine,
            rumps.separator,
            settings,
            perms,
            copy_last,
            retry,
            report,
            rumps.separator,
            updates,
            self.item_auto_update,
            rumps.separator,
        ]

    def _add_correction_dialog(self, _):
        """Type corrections the ASR can't hear right, e.g. "哈什 = hash"."""
        w = rumps.Window(
            message="One per line:  heard = correct\n例如：哈什 = hash    漫威 = memory    CIC = CSE",
            title="Add Correction", default_text="", ok="Add", cancel="Cancel",
            dimensions=(320, 80))
        r = w.run()
        if not r.clicked or not r.text.strip():
            return
        pairs = [p for p in learn.parse_manual(r.text)
                 if not vocab_miner.typed_risks(self.correction.vocab, *p)
                 or self._confirm_review_line(p, None, vocab_miner.typed_risks(self.correction.vocab, *p))
                 == "typed"]
        added = self.correction.add_manual(pairs) if pairs else []
        if added:
            msg = "Added: " + ", ".join(f"{a} → {b}" for a, b in added)
        else:
            msg = "Nothing added. Use: heard = correct (e.g. 哈什 = hash)"
        logger.warning("Manual corrections: %s", added or r.text)
        self._set_status(msg)
        rumps.notification("MacWhisper", "Correction", msg)

    # ── Vocabulary miner (local LLM, once a day) ─────────────

    def _asr_model_for_mining(self):
        """Model name stored with new dictations; mine only those (engines mishear differently)."""
        return self.qwen_model if getattr(self, "engine", "") == "qwen" else self.current_model

    def _busy_for_mining(self) -> bool:
        session = getattr(self, "_meeting_session", None)
        return bool(getattr(self, "recording", False) or (session and session.is_recording))

    def _vocab_miner_scheduler(self):
        time.sleep(300)   # let startup (model loads) finish first
        while True:
            try:
                if (llm_backend.llm_available() and not self._busy_for_mining()
                        and vocab_miner.due(MINER_STATE_PATH, MINER_INTERVAL_S, time.time())):
                    self._run_vocab_miner(manual=False)
                if self.correction.vocab.pending() and self._idle_for_review():
                    AppHelper.callAfter(self._review_suggestions)
            except Exception:
                logger.exception("Vocabulary miner scheduler error")
            time.sleep(MINER_CHECK_S)

    def _run_vocab_miner(self, manual=False):
        """Read new dictations with the local LLM and add misheard terms to the vocabulary."""
        if not llm_backend.llm_available():
            if manual:
                rumps.notification("MacWhisper", "Learn vocabulary",
                                   "Local LLM not installed (.venv-llm missing)")
            return
        if not self._miner_lock.acquire(blocking=False):
            return
        backend = None
        try:
            if manual:
                self._set_status("Learning vocabulary…")
            vocab_miner.mark_run(MINER_STATE_PATH, time.time())
            shared = getattr(self, "_beautify_llm", None)   # AI paste style keeps one loaded
            if shared is not None:
                backend = None                               # not ours to close
                complete = shared.complete
            else:
                backend = self._llm_backend = llm_backend.LLMSidecarBackend(max_restarts=0)
                complete = backend.complete
            started = []

            def progress(done, total, paused):
                if not started:
                    started.append(1)
                    rumps.notification("MacWhisper", "Learning vocabulary",
                                       f"Reading your recent dictations ({total} parts). "
                                       "It pauses while you dictate.")
                if paused:
                    self._set_status(f"Learning vocabulary… {done}/{total} (paused while you dictate)")
                    return
                self._set_status(f"Learning vocabulary… {done}/{total}")
                if not self._busy_for_mining():
                    self._set_title(f"📖 {done}/{total}")

            res = vocab_miner.run(
                complete, self.correction.vocab, TRANSCRIPT_LOG, MINER_STATE_PATH,
                model=self._asr_model_for_mining(), min_new=1 if manual else vocab_miner.MIN_NEW_DICTATIONS,
                should_pause=self._busy_for_mining, on_progress=progress)
            self._sync_hotwords()
            if res.active or res.pending:
                learned = ", ".join(f"{c.heard}→{c.correct}" for c in res.active[:6])
                msg = f"Learned {len(res.active)} new terms" + (f": {learned}" if learned else "")
                if res.pending:
                    msg += f" (+{len(res.pending)} pending)"
                self._set_status(msg)
                rumps.notification("MacWhisper", "New vocabulary", msg + "\nSee menu → Corrections & Vocabulary…")
            elif manual or res.stopped:
                why = "stopped (you kept dictating for 30 min)" if res.stopped else \
                      "no new dictations" if not res.examined else "done — nothing new found"
                self._set_status(f"Vocabulary: {why}")
                rumps.notification("MacWhisper", "Learn vocabulary", why)
            if manual and self.correction.vocab.pending() and not self._busy_for_mining():
                AppHelper.callAfter(lambda: self._review_suggestions(force=True))
        except Exception as e:
            logger.exception("Vocabulary miner failed")
            if manual:
                rumps.notification("MacWhisper", "Learn vocabulary failed", str(e)[:120])
        finally:
            if backend is not None:
                backend.close()   # free GPU memory right away
            self._llm_backend = None
            if not self._busy_for_mining():
                self._set_title(self._idle_icon)
            self._miner_lock.release()

    def _idle_for_review(self) -> bool:
        last = getattr(self, "_last_dictation", None)
        return not self._busy_for_mining() and (last is None or time.monotonic() - last >= REVIEW_IDLE_S)

    def _review_suggestions(self, force=False):
        """Ask about pending suggestions: delete the wrong lines, keep the right ones."""
        if getattr(self, "_reviewing", False):
            return
        lines = vocab_miner.pending_lines(self.correction.vocab)
        if not lines:
            if force:   # a visible answer: banners may be hidden by macOS settings
                runs = vocab_miner._load_state(MINER_STATE_PATH).get("runs", [])
                last = runs[-1] if runs else None
                info = (f"Last scan: {last['at'][:16].replace('T', ' ')} — {last['examined']} dictations, "
                        f"{last['active']} learned, {last['pending']} suggested." if last
                        else "No scan yet — use “Learn New Vocabulary Now”.")
                rumps.alert(title="No suggestions waiting",
                            message=info + "\n\nSee everything learned in “Corrections & Vocabulary…”.")
            return
        if not force and (not self._idle_for_review()
                          or time.monotonic() < getattr(self, "_review_snooze_until", 0)):
            return
        self._reviewing = True
        try:
            w = rumps.Window(
                message=(f"{len(lines)} words MacWhisper may be mishearing.\n"
                         "Each line is:  what MacWhisper HEARD  =  what it SHOULD BE   (e.g. 哈什 = hash)\n"
                         "Delete the lines that are wrong, keep the right ones, then Approve.\n"
                         "Deleted lines are never suggested again. To fix a wrong right side, edit the RIGHT side."
                         + (f"\n\n{warn}" if (warn := vocab_miner.review_warning(self.correction.vocab)) else "")),
                title="Vocabulary suggestions", default_text="\n".join(lines),
                ok="Approve", cancel="Later", dimensions=(420, min(40 + 18 * len(lines), 320)))
            r = w.run()
            if not r.clicked:
                self._review_snooze_until = time.monotonic() + MINER_INTERVAL_S   # "Later" = tomorrow
                return
            approved, rejected = vocab_miner.apply_review(
                self.correction.vocab, MINER_STATE_PATH, r.text, confirm=self._confirm_review_line)
            self._sync_hotwords()
            msg = f"Approved {len(approved)}, rejected {len(rejected)}"
            self._set_status(msg)
            rumps.notification("MacWhisper", "Vocabulary", msg)
        finally:
            self._reviewing = False

    @staticmethod
    def _confirm_review_line(typed, alternative, reasons) -> str:
        """Ask before applying a review line that looks reversed or harmful."""
        heard, correct = typed
        msg = (f"“{heard} = {correct}” would change “{heard}” into “{correct}” every time.\n\n"
               + "\n".join(f"• {r}" for r in reasons))
        if alternative:
            msg += f"\n\nDid you mean: when you say “{alternative[1]}” and it is heard as " \
                   f"“{alternative[0]}”, fix it to “{alternative[1]}”?"
            r = rumps.alert(title="Check this correction", message=msg,
                            ok=f"Use {alternative[0]} → {alternative[1]}", cancel="Skip",
                            other=f"Keep {heard} → {correct}")
            return {1: "alternative", -1: "typed"}.get(r, "skip")
        r = rumps.alert(title="Check this correction", message=msg,
                        ok="Skip", cancel=None, other=f"Keep {heard} → {correct}")
        return "typed" if r == -1 else "skip"

    def _open_corrections(self, _):
        """Write corrections.md (vocabulary + what was corrected/learned) and open it."""
        try:
            self.correction.vocab.reload_if_changed()
            path = correction_report.write(self.correction.vocab, TRANSCRIPT_LOG, CORRECTIONS_REPORT_PATH)
            subprocess.Popen(["open", path])
        except Exception as e:
            logger.exception("Corrections report failed")
            rumps.notification("MacWhisper", "Corrections report failed", str(e))

    def _open_error_report(self, _):
        """Write a de-duplicated error summary of the last 7 days and open it."""
        import error_report
        try:
            path = error_report.write_report(
                os.path.join(LOG_DIR, "macwhisper.log"), ERROR_REPORT_PATH, days=7)
            subprocess.Popen(["open", path])
        except Exception as e:
            logger.exception("Error report failed")
            rumps.notification("MacWhisper", "Error report failed", str(e))

    # ── Update check (notify only; never downloads or runs code) ──

    UPDATE_FIRST_DELAY_S = 60
    UPDATE_TICK_S = 3600   # wake hourly; update_check throttles to once per 24 h

    def _check_for_updates(self, _):
        """Menu: check now in the background, then show the result."""
        def run():
            result = update_check.check(__version__)
            self._on_main(lambda: self._show_update_result(result))
        threading.Thread(target=run, daemon=True, name="update-check").start()

    def _show_update_result(self, result):
        if result.status == update_check.UP_TO_DATE:
            rumps.alert(title="MacWhisper is up to date",
                        message=f"You're on the latest version (v{__version__}).")
            return
        if result.status != update_check.UPDATE_AVAILABLE:
            rumps.alert(title="Update check failed",
                        message="Could not check for updates (offline?).")
            return
        cmd = update_check.update_command(os.path.dirname(os.path.abspath(__file__)))
        notes = f"\n\n{result.notes}" if result.notes else ""
        r = rumps.alert(
            title=f"MacWhisper v{result.version} is available",
            message=f"You have v{__version__}.{notes}\n\nTo update, run in Terminal:\n{cmd}",
            ok="Open Release Page", cancel="Later", other="Copy Command")
        if r == 1:
            subprocess.Popen(["open", result.url])
        elif r == -1:
            pyperclip.copy(cmd)

    def _toggle_auto_update_check(self, sender):
        self.auto_update_check = not self.auto_update_check
        sender.state = 1 if self.auto_update_check else 0
        self._save_config()
        logger.info("Automatic update check %s", "enabled" if self.auto_update_check else "disabled")

    def _is_busy(self) -> bool:
        return bool(getattr(self, "recording", False)
                    or getattr(self, "_meeting_session", None) is not None)

    def _update_check_scheduler(self):
        stop = self._hotkey_stop
        if stop.wait(self.UPDATE_FIRST_DELAY_S):
            return
        while True:
            try:
                self._auto_update_tick()
            except Exception:
                logger.exception("Automatic update check failed")
            if stop.wait(self.UPDATE_TICK_S):
                return

    def _auto_update_tick(self, now=None) -> None:
        """Daily check; notifies once per new version; skipped when off or busy."""
        if not self.auto_update_check or self._is_busy():
            return
        now = time.time() if now is None else now
        if not update_check.should_auto_check(self._update_state, now):
            return
        result = update_check.check(__version__)
        if result.status == update_check.FAILED:
            return   # retry on the next tick
        state = {**self._update_state, "last_check": now}
        if update_check.should_notify(state, result):
            state["last_notified"] = result.version
            rumps.notification("MacWhisper", f"Update available: v{result.version}",
                               "Menu bar → Check for Updates… for details")
        self._update_state = state
        self._save_config()

    # ── Settings window ───────────────────────────────────────

    # Preferences without a dedicated toggle handler (set from Settings)
    _PREFS = ("meeting_final_pass", "qwen_strip_fillers", "qwen_tight_spacing", "collapse_repeats")

    def _open_settings(self, _):
        if getattr(self, "login_item", None) is None:
            import login_item  # loads ServiceManagement only when Settings is opened
            self.login_item = login_item.LoginItem.for_this_app()
        if self._settings is None:
            self._settings = settings_window.SettingsWindow(self, ALL_MODEL_KEYS)
        self._settings.show()

    def _refresh_settings(self):
        if getattr(self, "_settings", None) is not None:
            self._settings.refresh()

    def _set_pref(self, name: str, value: bool) -> None:
        if name not in self._PREFS:
            raise ValueError(f"unknown preference: {name}")
        setattr(self, name, bool(value))
        qwen = getattr(self, "_qwen", None)
        if qwen is not None:   # apply to the running engine without a restart
            if name == "qwen_strip_fillers":
                qwen.strip_fillers = bool(value)
            elif name == "qwen_tight_spacing":
                qwen.tight = bool(value)
        logger.info("Preference %s = %s", name, value)
        self._save_config()

    def _set_shortcuts(self, cfg: dict) -> None:
        self.shortcuts = shortcuts.merged(cfg)
        self._apply_shortcut_hints()
        logger.info("Shortcuts updated: %s", self.shortcuts)
        self._save_config()

    def _apply_shortcut_hints(self) -> None:
        """Text that names shortcuts (meeting overlay label) follows the config."""
        import overlay as _overlay
        meeting = self.shortcuts.get("meeting") or []
        _overlay.meeting_stop_hint = shortcuts.display(meeting[0]) if meeting else ""

    def _asr_model(self) -> str:
        """Model the sidecar should run: Parakeet in English mode (unless it failed
        to load), else the selected Qwen3 model (qwen_model is never changed here)."""
        if (getattr(self, "language", UPGRADE_LANGUAGE) == "en"
                and not getattr(self, "_parakeet_failed", False)):
            return PARAKEET_MODEL
        return self.qwen_model

    def _active_model_label(self) -> str:
        """Menu label of the engine/model actually selected."""
        repo = self.qwen_model if self.engine == "qwen" else self.current_model
        if self.engine == "qwen" and self._asr_model() == PARAKEET_MODEL:
            return PARAKEET_LABEL
        for label, r in ALL_MODEL_OPTIONS.items():
            if r == repo:
                return label
        return ALL_MODEL_KEYS[0]

    def _refresh_model_menu(self):
        active = self._active_model_label()
        qwen = getattr(self, "_qwen", None)
        qwen_down = (self.engine == "qwen" and qwen is not None
                     and not qwen.is_ready and bool(qwen.last_error))
        parakeet = active == PARAKEET_LABEL
        for k, item in getattr(self, "model_items", {}).items():
            prefix = "✅" if k == active else "  "
            suffix = " — unavailable (restarting…)" if (k == active and qwen_down) else ""
            if parakeet:   # English mode ignores the Qwen3 choice (kept for English + 中文)
                suffix = f" — {ENGLISH_MODE_NOTE}{' (restarting…)' if qwen_down else ''}"
                item.set_callback(None)
            elif item.callback is None:
                item.set_callback(self._make_model_callback(k))
            item.title = f"{prefix} {k}{suffix}"

    def _set_model(self, label):
        self.engine = "qwen"
        self.qwen_model = QWEN_MODEL_OPTIONS[label]
        self._qwen_alerted = False
        self._start_qwen()
        logger.info("Model selected: %s (engine=%s)", label, self.engine)
        self._refresh_model_menu()
        self._refresh_settings()
        self._set_status(f"Model: {label.split(' (')[0]}")
        self._save_config()

    # ── Qwen3-ASR engine ──────────────────────────────────────

    def _sync_hotwords(self):
        """Push vocabulary terms to Qwen3 (they bias recognition, live and final)."""
        qwen = getattr(self, "_qwen", None)
        flow = getattr(self, "correction", None)
        if qwen is not None and flow is not None:
            qwen.set_hotwords(flow.hotwords())

    # ── AI beautifier (local LLM, opt-in) ─────────────────────

    BEAUTIFY_TIMEOUT_S = 5.0          # dictation: wait at most this, then paste the original
    BEAUTIFY_LOCK_S = 1.0             # LLM busy (vocabulary learning): give up after this
    BEAUTIFY_MEETING_TIMEOUT_S = 60.0

    def _start_beautifier(self) -> None:
        """Keep the local LLM loaded while an AI paste style is selected."""
        if getattr(self, "_beautify_llm", None) is not None:
            return
        if not llm_backend.llm_available():
            logger.warning("AI paste style %s selected but the local LLM is not installed",
                           self.paste_style)
            return
        backend = llm_backend.LLMSidecarBackend(max_restarts=3)
        self._beautify_llm = backend
        self._load_beautifier(backend, backend.start)

    def _load_beautifier(self, backend, start) -> None:
        """Load / reload the LLM in the background — never inside a dictation."""
        if getattr(self, "_beautify_loading", False):
            return
        self._beautify_loading = True

        def run():
            try:
                ok = start()
                logger.warning("AI beautifier LLM %s",
                               "ready" if ok else f"failed: {backend.last_error}")
            except Exception:
                logger.exception("AI beautifier LLM failed to load")
            finally:
                self._beautify_loading = False
        threading.Thread(target=run, daemon=True, name="beautifier-load").start()

    def _restart_beautifier_async(self) -> None:
        backend = getattr(self, "_beautify_llm", None)
        if backend is not None:
            logger.warning("AI beautifier LLM not ready — reloading it in the background")
            self._load_beautifier(backend, backend.restart)

    def _stop_beautifier(self) -> None:
        backend, self._beautify_llm = getattr(self, "_beautify_llm", None), None
        if backend is not None:
            threading.Thread(target=backend.close, daemon=True, name="beautifier-stop").start()

    def _set_paste_style(self, style: str) -> None:
        if style not in beautifier.LEVEL_KEYS:
            raise ValueError(f"unknown paste style: {style}")
        self.paste_style = style
        if style == "original":
            self._stop_beautifier()
        else:
            self._start_beautifier()
        logger.info("Paste style = %s", style)
        self._save_config()

    def _set_custom_style(self, rules: str) -> None:
        self.custom_style = (rules or "").strip()
        self._save_config()

    def _beautify_terms(self) -> list:
        """(term, known mishearings) from the user's active vocabulary."""
        flow = getattr(self, "correction", None)
        try:
            return [(e.term, tuple(e.aliases)) for e in flow.vocab.active()] if flow else []
        except Exception:
            logger.exception("Reading the vocabulary for the AI style failed")
            return []

    def _beautify(self, text: str) -> str | None:
        """AI version of a dictation, or None (original style, no LLM, timeout, error)."""
        style = getattr(self, "paste_style", "original")
        llm = getattr(self, "_beautify_llm", None)
        if style == "original" or llm is None or not text:
            return None

        not_ready = []

        def call(prompt, **kw):
            try:
                return llm.complete(prompt, lock_timeout=self.BEAUTIFY_LOCK_S,
                                    require_ready=True, **kw)
            except llm_backend.LLMUnavailable as e:
                if "not ready" in str(e):
                    not_ready.append(1)
                raise
        t0 = time.time()
        out = beautifier.beautify(text, style, llm=call, custom=getattr(self, "custom_style", ""),
                                  timeout=self.BEAUTIFY_TIMEOUT_S, terms=self._beautify_terms())
        if not_ready and not getattr(self, "_beautify_loading", False):
            self._restart_beautifier_async()       # crashed / timed out earlier: reload
        logger.info("AI beautify (%s): %s in %.1fs", style, "ok" if out else "failed",
                    time.time() - t0)
        return out

    def _start_qwen(self):
        """Start (or switch) the Qwen3 sidecar in the background."""
        if self._qwen is None:
            self._qwen = qwen_engine.QwenEngine(strip_fillers=self.qwen_strip_fillers,
                                                tight=self.qwen_tight_spacing)
            self._sync_hotwords()
        repo = self._asr_model()
        parakeet = repo == PARAKEET_MODEL
        self._set_status("Loading Parakeet v2 (first use downloads ~2.5 GB)..." if parakeet
                         else "Loading Qwen3...")
        logger.info("Starting ASR sidecar: %s (language=%s)", repo,
                    getattr(self, "language", UPGRADE_LANGUAGE))

        def done(ok, err):
            if self.engine != "qwen" or repo != self._asr_model():
                return  # user switched again meanwhile
            if ok:
                logger.info("Qwen3 ready: %s", repo)
                self._set_status("Ready — Parakeet v2 (English)" if parakeet else
                                 f"Ready — Qwen3 {'1.7B' if '1.7B' in repo else '0.6B'}")
            elif not (parakeet and self._parakeet_load_failed(err)):
                self._qwen_failed(f"Qwen3 could not start ({err})")
            self._on_main(self._refresh_model_menu)

        self._qwen.start_async(repo, on_done=done)

    def _use_qwen(self) -> bool:
        """Qwen3 has started at least once (live subtitles need it ready)."""
        qwen = getattr(self, "_qwen", None)
        return (getattr(self, "engine", "qwen") == "qwen" and qwen is not None
                and getattr(qwen, "started_ok", False))

    def _qwen_live_ok(self) -> bool:
        """Live subtitles need a sidecar that is ready NOW (no restart delays)."""
        return self._use_qwen() and self._qwen.is_ready

    def _qwen_recovered(self):
        """Qwen3 served a request: re-arm the alert and clear the menu mark."""
        if self._qwen_alerted:
            logger.warning("Qwen3 recovered — using Qwen3 again")
            self._qwen_alerted = False
            self._on_main(self._refresh_model_menu)

    def _qwen_failed(self, reason: str, exc: Exception | None = None):
        """Qwen3 unusable: alert once per incident."""
        logger.error("Qwen3 unavailable: %s", reason)
        self._on_main(self._refresh_model_menu)
        if self._qwen_alerted:
            return
        self._qwen_alerted = True
        self._reporter.report(
            f"Qwen3 speech engine — {reason} "
            f"MacWhisper restarts Qwen3 automatically; if it keeps failing, pick the model "
            f"again in the menu or restart MacWhisper",
            exc or RuntimeError(reason),
        )

    def _toggle_live_mode(self, _):
        self.live_mode = not self.live_mode
        if self.live_mode:
            self.item_live.title = "✅ Live Subtitles: On"
        else:
            self.item_live.title = "   Live Subtitles: Off"
        self._set_status("Subtitles ON" if self.live_mode else "Subtitles OFF")
        self._save_config()
        print(f"[INFO] Live subtitles {'enabled' if self.live_mode else 'disabled'}")

    def _toggle_meeting_subtitles(self, _):
        """Show/hide the Meeting Mode overlay. Recording is unaffected."""
        self.meeting_subtitles = not self.meeting_subtitles
        if self.meeting_subtitles:
            self.item_meeting_subtitles.title = "✅ Meeting Subtitles: On"
        else:
            self.item_meeting_subtitles.title = "   Meeting Subtitles: Off"
        self._save_config()
        logger.info("Meeting subtitles %s (meeting active=%s)",
                    "enabled" if self.meeting_subtitles else "disabled",
                    self._meeting_session is not None)

        if self._meeting_session is None:
            return
        if self.meeting_subtitles and not self._overlay_panel:
            self._last_overlay_key = None  # force re-render on next update
            AppHelper.callAfter(lambda: self._create_overlay(mode="meeting"))
        elif not self.meeting_subtitles and self._overlay_panel:
            AppHelper.callAfter(self._destroy_overlay)

    def _toggle_save_meeting_audio(self, _):
        """Save raw meeting audio (WAV) next to the transcript. Default off."""
        self.save_meeting_audio = not self.save_meeting_audio
        if self.save_meeting_audio:
            self.item_save_meeting_audio.title = "✅ Save Meeting Audio: On"
        else:
            self.item_save_meeting_audio.title = "   Save Meeting Audio: Off"
        # Audio is written at stop, so a mid-meeting toggle applies to this meeting
        if self._meeting_session is not None:
            self._meeting_session.save_audio = self.save_meeting_audio
        self._save_config()
        logger.info("Save meeting audio %s", "enabled" if self.save_meeting_audio else "disabled")

    def _toggle_save_audio(self, _):
        self.save_audio = not self.save_audio
        if self.save_audio:
            self.item_save_audio.title = "✅ Save Audio: On"
        else:
            self.item_save_audio.title = "   Save Audio: Off"
        self._set_status("Save Audio ON" if self.save_audio else "Save Audio OFF")
        self._save_config()
        print(f"[INFO] Save audio {'enabled' if self.save_audio else 'disabled'}")

    def _quit_cleanup(self, marker) -> None:
        """Everything that must happen before the process ends (menu Quit,
        SIGTERM from logout/shutdown or ./run.sh). Each step is independent:
        one failing must not skip the others.

        An active meeting is saved (live transcript) with a short wait; the
        Qwen3 full pass is skipped — there is no time for it at quit.
        """
        finalizing = getattr(self, "_finalizing_session", None)
        if finalizing is not None and getattr(self, "_meeting_finalizing", None):
            # Quit cuts the final pass short: keep its audio so it can be redone
            try:
                saved = self._keep_meeting_audio(finalizing)
                logger.warning("Quit during the meeting final pass — audio kept: %s", saved)
            except Exception:
                logger.exception("Keeping the meeting audio at quit failed")
        session = getattr(self, "_meeting_session", None)
        if session is not None:
            try:
                session.stop(wait_s=2.0)
                logger.warning("Quit during a meeting — live transcript saved: %s",
                               getattr(session, "transcript_path", None))
            except Exception:
                logger.exception("Saving the meeting at quit failed")
            try:
                session.release_audio()
            except Exception:
                logger.exception("Releasing meeting audio at quit failed")
            self._meeting_session = None
        try:
            marker.clear()
        except Exception:
            logger.exception("Clearing the run marker at quit failed")
        qwen = getattr(self, "_qwen", None)
        if qwen is not None:
            try:
                qwen.close()   # never leave the sidecar holding GPU memory
            except Exception:
                logger.exception("Closing the Qwen3 sidecar at quit failed")
        for llm in (getattr(self, "_llm_backend", None), getattr(self, "_beautify_llm", None)):
            proc = getattr(llm, "_proc", None)
            if proc is not None and proc.poll() is None:
                try:   # kill, not close(): a running generation holds the backend lock
                    proc.kill()
                except Exception:
                    logger.exception("Stopping the LLM sidecar at quit failed")

    def _stop_meeting_from_overlay(self):
        """Stop button in the meeting overlay (called after the user confirms).

        Never toggles: if the meeting already ended while the confirm dialog
        was open (e.g. stopped by shortcut), this must not start a new one.
        """
        if self._meeting_session and self._meeting_session.is_recording:
            logger.info("Meeting stopped from the overlay Stop button")
            self._overlay_stop_at = time.monotonic()
            self._stop_meeting()
        else:
            logger.info("Overlay Stop: meeting already ended, nothing to do")

    def _toggle_meeting_mode(self, _):
        """Start or stop Meeting Mode."""
        now = time.monotonic()
        last = max(getattr(self, "_meeting_toggled_at", -1e9),
                   getattr(self, "_overlay_stop_at", -1e9))
        if now - last < MEETING_TOGGLE_COOLDOWN_S:
            # Double press, key repeat, or a shortcut queued while the Stop
            # confirm dialog was open: never stop/start again right away
            logger.warning("Ignoring meeting toggle %.2fs after the last start/stop", now - last)
            return
        self._meeting_toggled_at = now
        if self._meeting_session and self._meeting_session.is_recording:
            self._stop_meeting()
        else:
            self._start_meeting()

    def _start_meeting(self):
        """Start a new meeting recording session."""
        if self._meeting_session and self._meeting_session.is_recording:
            logger.warning("Meeting already running — not starting a second one")
            return
        if self.recording:
            print("[WARN] Cannot start meeting while hold-to-record is active")
            return
        if getattr(self, "_meeting_finalizing", None):
            self._notify_finalizing("A new meeting")
            return

        if getattr(self, "_qwen", None) is None:
            self._reporter.report("Meeting Mode — the Qwen3 engine is not set up (run: make qwen-setup)",
                                  RuntimeError("Qwen3 engine missing"))
            return

        self._meeting_session = MeetingSession(
            backend=self._qwen.backend,
            vad=self._vad if self._vad_available else None,
            # Remote track needs its own (stateful) VAD
            vad_factory=(lambda: VoiceActivityDetector(
                threshold=0.5, min_silence_ms=800, min_speech_ms=250,
            )) if self._vad_available else None,
            min_chunk_size=MIN_CHUNK_SIZE,
            max_buffer_s=MAX_BUFFER_S,
            # Fixed for this meeting (live + final pass); a menu change applies next time
            language=getattr(self, "language", UPGRADE_LANGUAGE),
            on_update=self._meeting_overlay_update,
            capture_system_audio=self._screen_audio_ok(),
            on_remote_silent=self._on_remote_silent,
            save_audio=self.save_meeting_audio,
            **self._meeting_live_engine(),
        )

        # Show overlay (unless the user turned Meeting Subtitles off)
        if self.meeting_subtitles:
            AppHelper.callAfter(lambda: self._create_overlay(mode="meeting"))

        self._meeting_session.start()
        self._set_title("🔴")
        self.item_meeting.title = "✅ Meeting Mode: Recording"
        self._set_status("Meeting recording...")
        print("[INFO] Meeting Mode started")

    def _screen_audio_ok(self) -> bool:
        """False only when Screen & System Audio Recording is definitely off:
        then the meeting runs Mic-only and the user is told why (once per run).
        UNKNOWN tries the Remote channel anyway."""
        state = permissions.status("screen_audio")
        if state == permissions.GRANTED:
            return True
        if state == permissions.UNKNOWN:
            logger.warning("Screen & System Audio Recording status unknown — trying the Remote channel anyway")
            return True
        logger.warning("Screen & System Audio Recording is %s — Meeting Mode records the Mic only", state)
        if not getattr(self, "_screen_audio_explained", False):
            self._screen_audio_explained = True
            AppHelper.callAfter(self._explain_screen_audio)
        return False

    def _explain_screen_audio(self) -> None:
        """Main thread: why Remote is missing, with a button to System Settings."""
        try:
            setup_wizard.explain_screen_audio(setup_wizard.AlertUI())
        except Exception as e:
            logger.warning("Screen audio explanation failed: %s", e)

    def _on_remote_silent(self) -> None:
        """Helper thread: the Remote channel only gets zeros (once per meeting)."""
        self._notify("MacWhisper — Remote audio is silent",
                     "Check Screen & System Audio Recording",
                     "System Settings → Privacy & Security, then restart MacWhisper")

    def _meeting_live_engine(self) -> dict:
        """MeetingSession kwargs for live subtitles: Qwen3 only.

        One segment at a time, closed after 0.8 s of silence. If Qwen3 is
        still loading or fails mid-meeting, audio is buffered and decoded once
        it is back (no Whisper); the meeting final pass covers any gap.
        """
        import qwen_meeting
        qwen = self._qwen
        strip = getattr(self, "qwen_strip_fillers", True)
        tight = getattr(self, "qwen_tight_spacing", True)
        language = getattr(self, "language", UPGRADE_LANGUAGE)
        logger.info("Meeting live subtitles: Qwen3 (buffer + catch up on failure), language=%s",
                    language)
        return {
            "processor_factory": lambda: qwen_meeting.QwenSegmentProcessor(
                qwen.backend, strip_fillers=strip, tight=tight, language=language),
            "on_engine_failed": lambda exc: self._qwen_failed(
                f"live meeting subtitles: {exc}.", exc),
            "engine_restart": self._restart_qwen_for_meeting,
            "engine_ready": lambda: qwen.is_ready,
            "on_engine_recovered": self._qwen_recovered,
            "extended_silence_ms": 800,
        }

    def _restart_qwen_for_meeting(self) -> bool:
        """Meeting recovery: wait for a first load, otherwise restart the sidecar."""
        qwen = self._qwen
        if not qwen.started_ok:
            return qwen.wait_ready(QWEN_WAIT_S) or qwen.start(self._asr_model())
        return bool(qwen.backend.restart())

    def _stop_meeting(self):
        """Stop the current meeting session."""
        if not self._meeting_session:
            return

        # 1. Destroy overlay IMMEDIATELY so user sees instant response
        #    (same pattern as _stop_and_transcribe)
        if self._overlay_panel:
            AppHelper.callAfter(self._destroy_overlay)

        # 2. Stop session with exception protection
        try:
            transcript = self._meeting_session.stop()
        except Exception as e:
            logger.error("Meeting stop failed: %s", e)
            transcript = ""

        self._set_title(self._idle_icon)
        self.item_meeting.title = "   Meeting Mode: Off"

        seg_count = len(self._meeting_session.segments) if self._meeting_session else 0
        self._set_status(f"Meeting saved ({seg_count} segments)")
        print(f"[INFO] Meeting Mode stopped — {seg_count} segments")

        # Meetings are long (20-30 min): copy the transcript FILE PATH, not the
        # full text. Fall back to the text only if the file could not be saved.
        path = getattr(self._meeting_session, "transcript_path", None)
        if path:
            pyperclip.copy(path)
            # WARNING level on purpose: the default log_level is WARNING and the
            # user relies on this line to open the transcript from the log.
            import pathlib
            logger.warning("MEETING SAVED — transcript: %s | open: %s",
                           path, pathlib.Path(path).as_uri())
            self._notify("MacWhisper — Meeting saved",
                         "Transcript file path copied to clipboard", path)
        elif transcript:
            pyperclip.copy(transcript)
            self._reporter.report(
                "saving the meeting transcript file — the full text was copied "
                "to the clipboard instead, paste it somewhere now",
                OSError("meeting transcript file was not written"),
            )

        session = self._meeting_session
        self._meeting_session = None
        outage = bool(getattr(session, "had_engine_outage", False))
        if path and getattr(self, "_qwen", None) is not None and (
                getattr(self, "meeting_final_pass", True) or outage):
            try:   # wall-clock length: no second copy of the meeting audio
                seconds = max(0.0, time.time() - float(session._meeting_start))
            except (AttributeError, TypeError, ValueError):
                seconds = 0.0
            if _is_dual(session):   # one final request per Mic / Remote track
                try:
                    seconds *= int(session.active_channel_count())
                except Exception:
                    logger.exception("Counting the meeting tracks failed")
            # Set before the thread starts: no press can slip in between
            self._meeting_finalizing = (time.monotonic(), seconds)
            self._finalizing_session = session
            logger.warning("Push to Talk paused for the meeting final pass (%.0fs audio, ~%d min)",
                           seconds, self._finalizing_minutes_left())
            threading.Thread(target=self._meeting_final_pass, args=(session,),
                             daemon=True, name="meeting-final-pass").start()
        elif session is not None:
            if outage:
                # No final pass will run, and the live transcript has a gap:
                # keep the audio for "Retry Last Failed Recording" (never lose it)
                self._keep_meeting_audio(session)
            session.release_audio()

    def _beautify_meeting(self, text: str) -> tuple[str | None, str | None]:
        """AI version of the meeting transcript (chunked; a failed chunk keeps its
        original). (None, None) when no AI style is selected or the LLM is missing."""
        style = getattr(self, "paste_style", "original")
        llm = getattr(self, "_beautify_llm", None)
        if style == "original" or llm is None or not text:
            return None, None
        try:
            out, failed = beautifier.beautify_long(
                text, style, llm=llm.complete, custom=getattr(self, "custom_style", ""),
                timeout=self.BEAUTIFY_MEETING_TIMEOUT_S, terms=self._beautify_terms())
        except Exception:
            logger.exception("AI version of the meeting failed — final transcript kept as is")
            return None, None
        if failed:
            logger.warning("AI meeting version: %d chunk(s) kept as original", failed)
        label = dict(beautifier.LEVELS).get(style, style)
        return out, label

    def _keep_meeting_audio(self, session, audio=None) -> str | None:
        """Save the meeting audio for "Retry Last Failed Recording".

        Dual channel: one file per track (meeting_<sid>_mic / _sys); returns
        the first saved path. `audio` is the mixed track (single) or the
        channel_audio() list (dual) already read by the caller.
        """
        sid = getattr(session, "_session_id", None) or time.strftime("%Y%m%d_%H%M%S")
        try:
            if _is_dual(session):
                tracks = audio if isinstance(audio, list) else session.channel_audio()
            else:
                tracks = [(None, session.mixed_audio() if audio is None else audio)]
        except Exception:
            logger.exception("Reading the meeting audio failed")
            return None
        first = None
        for source, track in tracks:
            if track is None or len(track) < SAMPLE_RATE:
                continue
            pcm = (np.clip(track, -1.0, 1.0) * 32767).astype(np.int16)
            suffix = {"mic": "_mic", "remote": "_sys"}.get(source, "")
            path = self._save_failed_audio(pcm, name=f"meeting_{sid}{suffix}")
            first = first or path
        return first

    def _meeting_final_pass(self, session):
        """Re-transcribe the whole meeting with Qwen3 from in-memory audio.

        The live transcript is already saved (and its path copied) before
        this starts, so a failure here loses nothing. The .md is rewritten
        in place: final transcript first, live transcript second. Audio is
        never written to disk by this pass. Dual channel: one request per
        track (Mic, then Remote), written as labelled blocks.
        """
        audio = None
        blocks: list[str] = []
        engine = None
        try:
            dual = _is_dual(session)
            if dual:
                audio = session.channel_audio()
                channels = [(src, a) for src, a in audio if len(a) / SAMPLE_RATE >= 1.0]
            else:
                audio = session.mixed_audio()
                channels = [(None, audio)] if len(audio) / SAMPLE_RATE >= 1.0 else []
            if not channels:
                return
            duration = sum(len(a) for _, a in channels) / SAMPLE_RATE
            self._set_status("Meeting: final transcript (Qwen3)...")
            logger.warning("Meeting final pass started: %.0fs audio (Qwen3)", duration)
            qwen = self._qwen
            if not qwen.started_ok and not qwen.wait_ready(QWEN_WAIT_S) \
                    and not qwen.start(self._asr_model()):
                raise QwenUnavailable(qwen.last_error or "Qwen3 did not finish loading")
            label = next((k for k, v in {**QWEN_MODEL_OPTIONS, PARAKEET_LABEL: PARAKEET_MODEL}.items()
                          if v == self._qwen.model_repo), "Qwen3")
            engine = f"{label.split(' (')[0]}, full pass"
            t0 = time.time()
            text = ""
            detected: list[str] = []
            for source, track in channels:
                name = MEETING_TRACK_LABELS.get(source)
                if dual:
                    logger.warning("Meeting final pass %s: started (%.0fs audio)",
                                   name, len(track) / SAMPLE_RATE)
                t1 = time.time()
                part = qwen.transcribe_final(track, retry=True, hotwords=False,
                                             language=getattr(session, "language", None))
                if getattr(qwen, "last_language", None):
                    detected.append(qwen.last_language)
                if getattr(self, "collapse_repeats", True):
                    part = qwen_text.collapse_repeats(part)
                if not dual:
                    text = part
                    break
                logger.warning("Meeting final pass %s: done (%.0fs audio in %.1fs)",
                               name, len(track) / SAMPLE_RATE, time.time() - t1)
                blocks.append(f"**{name}:**\n\n{part}")
            if dual:
                text = "\n\n".join(blocks)
            if getattr(session, "language", None) == "en" and detected:
                session.detected_language = detected[0] if len(set(detected)) == 1 else "mixed"
            path = session.write_final_transcript(text, engine)
            # AI version afterwards: it can take minutes and must not delay the file
            ai_text, ai_label = self._beautify_meeting(text)
            if ai_text and path:
                path = session.write_final_transcript(text, engine, ai_text=ai_text,
                                                      ai_style=ai_label) or path
            logger.warning("MEETING FINAL TRANSCRIPT — %s (%.0fs audio in %.1fs)",
                           path, duration, time.time() - t0)
            self._set_status("Meeting saved (final transcript ready)")
            self._notify("MacWhisper — Final meeting transcript ready",
                         "Same file, final version on top", path or "")
        except Exception as e:
            # A track that already finished must not be lost with the one that failed
            if blocks and engine:
                failed = MEETING_TRACK_LABELS.get(channels[len(blocks)][0], "a track")
                partial = engine.replace("full pass", f"partial: {failed} failed")
                try:
                    session.write_final_transcript("\n\n".join(blocks), partial)
                except Exception:
                    logger.exception("Writing the finished meeting tracks failed")
            # Never lose the meeting: the live transcript may have a gap (engine
            # outage), so keep the audio for "Retry Last Failed Recording".
            saved = self._keep_meeting_audio(session, audio) if audio is not None else None
            where = (f" Meeting audio saved: {saved} — menu → Retry Last Failed Recording."
                     if saved else "")
            if isinstance(e, QwenUnavailable):
                self._qwen_failed(f"meeting final transcript: {e}.{where}", e)
            else:
                self._reporter.report(f"meeting final transcript (the live transcript is saved).{where}", e)
            self._set_status("Meeting saved (live transcript only)")
        finally:
            self._meeting_finalizing = None
            self._finalizing_session = None
            logger.warning("Meeting final pass finished — Push to Talk available again")
            session.release_audio()

    def _finalizing_minutes_left(self) -> int:
        """Rough minutes left in the meeting final pass (at least 1)."""
        started, seconds = getattr(self, "_meeting_finalizing", None) or (time.monotonic(), 0.0)
        left = seconds * FINAL_PASS_S_PER_AUDIO_S - (time.monotonic() - started)
        return max(1, -int(-left // 60))   # round up: never promise too soon

    def _notify_finalizing(self, what: str) -> None:
        """Tell the user why a press did nothing (at most every few seconds)."""
        now = time.monotonic()
        if now - getattr(self, "_finalizing_notified_at", -1e9) < FINALIZING_NOTICE_EVERY_S:
            return
        self._finalizing_notified_at = now
        minutes = self._finalizing_minutes_left()
        logger.warning("%s blocked: meeting final pass running (~%d min left)", what, minutes)
        self._notify("MacWhisper — meeting final transcript in progress",
                     f"{what} is paused until it is ready",
                     f"About {minutes} min left")

    def _meeting_overlay_update(self, confirmed, unconfirmed, segments, debug=None):
        """Callback from MeetingSession to update overlay."""
        # Prepend committed segment text for context; use "Label: text" for labelled sources.
        if segments:
            parts = []
            for s in segments[-2:]:
                label = _seg_source_label(s.source)
                parts.append(f"{label}: {s.text}" if label else s.text)
            seg_text = "\n".join(parts)
        else:
            seg_text = ""
        if seg_text:
            full_confirmed = seg_text + "\n" + confirmed
        else:
            full_confirmed = confirmed

        overlay_key = (full_confirmed, unconfirmed)
        if overlay_key != self._last_overlay_key and self._overlay_panel:
            self._last_overlay_key = overlay_key
            AppHelper.callAfter(
                lambda c=full_confirmed, u=unconfirmed: update_overlay(
                    self._overlay_panel, self._overlay_text, c, u, mode="meeting"
                )
            )

        # Log to subtitles.jsonl (same format as Live Subtitles)
        self._log_subtitle_live(confirmed, unconfirmed, debug or {}, mode="meeting")

    def _cycle_model(self):
        label = self._active_model_label()
        if label not in ALL_MODEL_KEYS:     # English mode (Parakeet): cycle the Qwen3 choice
            label = next((k for k, v in QWEN_MODEL_OPTIONS.items() if v == self.qwen_model),
                         ALL_MODEL_KEYS[0])
        current_idx = ALL_MODEL_KEYS.index(label)
        next_idx = (current_idx + 1) % len(ALL_MODEL_KEYS)
        self._set_model(ALL_MODEL_KEYS[next_idx])

    # ── Permissions ────────────────────────────────────────────

    def _notify(self, title, subtitle, message):
        try:
            rumps.notification(title, subtitle, message)
        except RuntimeError:
            pass

    def _check_permissions(self):
        status = _permission_status()
        logger.warning("Permissions (pid %d, %s): accessibility=%s input_monitoring=%s",
                       os.getpid(), sys.executable, status["accessibility"],
                       status["input_monitoring"])
        # Optional ones (Screen & System Audio Recording) never open the setup at startup
        statuses = {perm.key: permissions.status(perm.key)
                    for perm in permissions.PERMISSIONS if perm.required}
        unknown = [k for k, v in statuses.items() if v == permissions.UNKNOWN]
        if unknown:
            logger.warning("Could not check permissions %s — not opening the setup for them", unknown)
        # Only a definite "missing" opens it at startup: a failing check must not nag every launch
        missing = [k for k, v in statuses.items() if v not in (permissions.GRANTED, permissions.UNKNOWN)]
        if missing:
            # The step-by-step setup replaces the old notifications
            logger.warning("Missing permissions %s — opening the setup dialogs", missing)
            AppHelper.callAfter(self._open_permission_wizard)
            return
        if not status["accessibility"]:
            print("[WARN] Accessibility permission NOT granted — auto-paste will fail")
            print("       → System Settings → Privacy & Security → Accessibility")
            self._notify(
                "MacWhisper — Permission Needed",
                "Accessibility access is required",
                "System Settings → Privacy & Security → Accessibility",
            )
        if status["input_monitoring"] is False:
            logger.warning("Input Monitoring NOT granted — hotkeys (Right ⌥) will not work. "
                           "System Settings → Privacy & Security → Input Monitoring, then restart")
            self._notify(
                "MacWhisper — Permission Needed",
                "Input Monitoring is required for the hotkeys",
                "System Settings → Privacy & Security → Input Monitoring, then restart MacWhisper",
            )

        time.sleep(8)
        if self._key_event_received:
            return
        if status["input_monitoring"] is True:
            # Granted: the user simply pressed no key yet
            logger.info("No key events in the first 8 s (Input Monitoring granted)")
        else:
            print("[WARN] No key events detected — Input Monitoring may not be granted")
            print("       → System Settings → Privacy & Security → Input Monitoring")
            self._notify(
                "MacWhisper — Permission Needed",
                "Input Monitoring access is required",
                "System Settings → Privacy & Security → Input Monitoring",
            )

    # ── Hotkeys ──────────────────────────────────────────────

    def _start_hotkey_listener(self):
        """Run the pynput listener forever; restart it if it ever dies."""
        failures = 0
        while not self._hotkey_stop.is_set():
            try:
                logger.info("Hotkey listener starting (restart #%d)", failures)
                listener_cls = keyboard.Listener
                if hasattr(listener_cls, "_handle_message"):   # real pynput (darwin)
                    listener_cls = _flag_listener_cls(listener_cls)
                    kwargs = {"sink": self}
                else:
                    kwargs = {}
                with listener_cls(
                    **kwargs,
                    on_press=self._guarded(self._on_press, "hotkey (key press)"),
                    on_release=self._guarded(self._on_release, "hotkey (key release)"),
                ) as listener:
                    listener.join()
                if self._hotkey_stop.is_set():
                    return
                raise RuntimeError("keyboard listener stopped unexpectedly")
            except Exception as e:
                failures += 1
                self._reporter.report(
                    "hotkey listener — restarting it; the Option key may not "
                    "have worked until now", e,
                )
                self._hotkey_stop.wait(min(HOTKEY_RESTART_DELAY_S * failures, 30))

    # Combo action -> handler (menu actions touch AppKit: run on main thread)
    def _combo_handlers(self):
        return {
            "meeting": lambda: self._toggle_meeting_mode(None),
            "cycle_model": lambda: self._cycle_model(),
            "live_subtitles": lambda: self._toggle_live_mode(None),
        }

    def _take_event_mods(self) -> set | None:
        """Modifiers carried by the event being handled (consumed once).

        None when unavailable (e.g. pynput internals changed): then the
        tracked state is used as before, without resync.
        """
        flags = getattr(self, "_event_flags", None)
        self._event_flags = None
        return None if flags is None else shortcuts.mods_from_flags(flags)

    def _ptt_spec(self) -> str:
        return (self.shortcuts.get("push_to_talk") or shortcuts.DEFAULTS["push_to_talk"])[0]

    def _on_press(self, key):
        self._key_event_received = True
        mod = shortcuts.modifier_of(key)
        if getattr(self, "_shortcuts_paused", False):
            # Settings is recording a shortcut: track modifiers, trigger nothing
            if mod:
                self._held_mods.add(mod)
            return
        ptt = self._ptt_spec()
        is_ptt_key = shortcuts.key_token(key) == ptt

        if is_ptt_key:
            real = self._take_event_mods()
            if real is not None and real != self._held_mods - {mod}:
                # Includes this key's own modifier (just pressed); drop stale ones
                if self._held_mods - real:
                    logger.warning("Resynced stuck modifiers %s (lost key release)",
                                   sorted(self._held_mods - real))
                self._held_mods = set(real)
            started = False
            mode = shortcuts.ptt_mode(self._held_mods, ptt)
            if getattr(self, "_reviewing", False):
                mode = None   # never paste a dictation into the review window
            if mode == "correct" and shortcuts.match_action(
                    shortcuts.event_spec(key, self._held_mods), self.shortcuts):
                mode = None   # ⇧+key is a user shortcut: let the combo handler take it
            if not self.recording and mode:
                # Block hold-to-record during an active meeting and its final
                # pass: both use the single Qwen3 engine (2026-10-29)
                if self._meeting_session and self._meeting_session.is_recording:
                    pass
                elif getattr(self, "_meeting_finalizing", None):
                    self._notify_finalizing("Push to Talk")
                elif getattr(self, "_mic_stuck", False):
                    # A new stream records 0 frames until the app restarts
                    logger.warning("Push to Talk blocked: microphone stuck since a hung close")
                    self._notify("MacWhisper — microphone stuck",
                                 "Please restart MacWhisper (menu → Quit, then open it)",
                                 "Push to Talk is paused until then")
                else:
                    self._ptt_cancelled = False
                    self._ptt_mode = mode
                    started = True
                    gen = self._rec_gen + 1    # _start_recording takes this generation
                    threading.Thread(target=self._start_recording, daemon=True).start()
                    threading.Thread(target=self._ptt_watchdog, args=(gen,), daemon=True).start()
            if mod:
                self._held_mods.add(mod)
                return
            if started or self.recording:
                return
            # Not dictation (e.g. ⌃⇧F8 with PTT = F8): match it as a combo below

        if mod:
            self._held_mods.add(mod)
            return

        if (self.recording and not self._ptt_cancelled and ptt in ("cmd_r", "ctrl_r", "shift_r")
                and shortcuts.modifier_name(ptt) in self._held_mods):
            # e.g. PTT = Right ⌘ and the user typed ⌘C: not dictation
            logger.info("Key pressed while holding %s — cancelling recording", ptt)
            self._ptt_cancelled = True
            threading.Thread(target=self._cancel_recording, daemon=True).start()

        real = self._take_event_mods()
        if real is not None and real != self._held_mods:
            # A lost release must not turn plain typing (⇧S) into a combo (⌃⇧S)
            logger.warning("Resynced modifiers %s -> %s before shortcut match",
                           sorted(self._held_mods), sorted(real))
            self._held_mods = set(real)
        spec = shortcuts.event_spec(key, self._held_mods)
        action = shortcuts.match_action(spec, self.shortcuts)
        if not action:
            return
        now = time.monotonic()
        down = getattr(self, "_combo_down", None)
        if down is None:
            down = self._combo_down = {}
        last = down.get(spec)
        down[spec] = now
        if last is not None and now - last < COMBO_REPEAT_WINDOW_S:
            logger.debug("shortcut %s auto-repeat ignored", spec)
            return
        if self.recording and shortcuts.combo_uses_ptt_key(spec, ptt):
            # e.g. ⌃⌥M pressed with Right ⌥ first: that "recording" was not speech
            logger.info("Shortcut %s uses the Push to Talk key — cancelling recording", spec)
            self._ptt_cancelled = True
            threading.Thread(target=self._cancel_recording, daemon=True).start()
        logger.debug("shortcut %s -> %s (main thread)", spec, action)
        handler = self._combo_handlers()[action]

        def run():
            handler()
            self._refresh_settings()   # keep an open Settings window in sync
        self._on_main(self._guarded(run, f"shortcut {shortcuts.display(spec)}"))

    def _on_release(self, key):
        mod = shortcuts.modifier_of(key)
        tok = shortcuts.key_token(key)
        down = getattr(self, "_combo_down", None)
        if down and tok and not mod:
            for spec in [s for s in down if s.rsplit("+", 1)[-1] == tok]:
                del down[spec]   # key released: the next press is a new press
        if getattr(self, "_shortcuts_paused", False):
            if mod:
                self._held_mods.discard(mod)
            return
        if shortcuts.key_token(key) == self._ptt_spec():
            if self._ptt_cancelled:
                self._ptt_cancelled = False
            else:
                # Even if _start_recording has not flipped `recording` yet, the
                # watchdog sees the key is up and stops it (race: quick tap).
                self._request_stop(self._rec_gen, "key release")
        if mod:
            self._held_mods.discard(mod)

    def _request_stop(self, gen: int, why: str) -> None:
        """Stop + transcribe recording `gen` exactly once (release event or watchdog)."""
        lock = getattr(self, "_stop_lock", None)
        if lock is None:
            lock = self._stop_lock = threading.Lock()
        with lock:
            if not self.recording or self._rec_gen != gen:
                return
            self.recording = False     # claim the stop; later callers return above
        if why != "key release":
            logger.warning("Push to Talk key is up but no release arrived (%s) — stopping", why)
        threading.Thread(target=self._stop_and_transcribe, daemon=True).start()

    def _ptt_watchdog(self, gen: int, sleep=time.sleep, interval: float = 0.25) -> None:
        """Safety net for lost/raced key releases: poll the real key state while recording."""
        tok = self._ptt_spec()
        if shortcuts.key_is_down(tok) is None:
            return                      # not a side modifier: rely on release events
        for _ in range(int(2.0 / 0.05)):   # wait for _start_recording to begin
            if self.recording and self._rec_gen == gen:
                break
            sleep(0.05)
        up = 0
        while self.recording and self._rec_gen == gen:
            up = up + 1 if shortcuts.key_is_down(tok) is False else 0
            if up >= 2:                 # two readings ~0.25 s apart: really released
                self._request_stop(gen, "watchdog")
                return
            sleep(interval)

    def _cancel_recording(self):
        """Stop a Push to Talk recording and discard it (no transcription, no paste)."""
        if not self.recording:
            return
        self.recording = False
        if not self._close_mic_stream():
            self._restart_when_idle()
        self._end_talk_overlay()
        self.frames = []   # new list: the Qwen live loop exits on identity change
        self._set_title(self._idle_icon)
        self._set_status("Ready")
        logger.info("Recording cancelled (shortcut used the Push to Talk key)")

    # ── Hold-to-Record ────────────────────────────────────────

    def _start_recording(self):
        self._last_dictation = time.monotonic()
        self._rec_gen += 1
        gen = self._rec_gen
        self.frames    = []
        self.recording = True
        self._last_overlay_key = None
        self._set_title("🟠")
        self._set_status("Recording...")
        print("[INFO] Recording started")

        # ── 1. Show overlay IMMEDIATELY (before any blocking work) ──
        if self.live_mode:
            AppHelper.callAfter(lambda: self._create_overlay("talk", gen))

        # ── 2. Live subtitles: Qwen3 only (no Whisper preview behind it) ──
        self._qwen_live_text = ""
        if self.live_mode:
            self._live_loop_done.clear()
            loop = self._qwen_live_loop if self._qwen_live_ok() else self._loading_preview
            threading.Thread(target=loop, daemon=True).start()

        # ── 4. Start audio capture LAST ──
        # IMPORTANT: stream.start() must come AFTER processor creation and
        # live_loop launch. Previously it was step 2, before the blocking
        # backend_ready.wait(). This caused audio to accumulate in self.frames
        # during the wait, flooding the processor with 8s of audio on the
        # first iteration — pre-inference trim would discard the beginning,
        # and LocalAgreement couldn't confirm anything for 10+ seconds.
        self._open_mic_stream(gen)

    def _open_mic_stream(self, gen):
        """Open the mic stream unless the recording already ended.

        Hold-to-record start/stop run on separate threads. If Option is
        released before the stream exists, the old code left the stream
        running forever (leaked PortAudio callbacks). Under the lock we either
        hand the stream to self.stream or close it immediately.
        """
        def callback(indata, frame_count, time_info, status):
            # Runs on CoreAudio's real-time thread — must never raise.
            try:
                if self.recording:
                    self.frames.append(indata.copy())
            except Exception:
                pass

        stream = audio_capture.open_input_stream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16",
            blocksize=1024, callback=callback
        )
        with self._stream_lock:
            if not self.recording or gen != self._rec_gen:
                logger.warning("Mic stream opened after recording ended (gen %s/%s) — closing",
                               gen, self._rec_gen)
                stream.close()
                return
            self.stream = stream
            stream.start()
            logger.debug("Mic stream started (gen %s)", gen)

    MIC_CLOSE_TIMEOUT_S = 2.0

    def _close_mic_stream(self) -> bool:
        """Stop and close the mic stream (idempotent, thread-safe).

        Returns False if closing hung. 2026-10-29: stream.stop() never returned
        inside PortAudio/CoreAudio, so release never reached transcription and
        every later press recorded 0 frames. Closing now runs on its own thread
        and is abandoned after MIC_CLOSE_TIMEOUT_S; the recording goes on.
        """
        with self._stream_lock:
            stream, self.stream = self.stream, None
        if stream is None:
            return True

        def close():
            try:
                stream.stop()
                stream.close()
            except Exception as e:
                self._reporter.report("closing the microphone", e)
        t = threading.Thread(target=close, daemon=True, name="mic-close")
        t.start()
        t.join(self.MIC_CLOSE_TIMEOUT_S)
        if not t.is_alive():
            return True
        self._mic_stuck = True
        logger.error("Closing the microphone hung for %.0fs — abandoned it; "
                     "the audio layer is stuck until MacWhisper restarts",
                     self.MIC_CLOSE_TIMEOUT_S)
        self._log_thread_dump("mic close hung")
        self._notify("MacWhisper — microphone stuck",
                     "Please restart MacWhisper (menu → Quit, then open it)",
                     "This dictation is still being transcribed")
        return False

    def _log_thread_dump(self, why: str) -> None:
        """Write every thread's stack to the log: evidence for a hang."""
        names = {t.ident: t.name for t in threading.enumerate()}
        parts = [f"Thread dump ({why}):"]
        for ident, frame in sys._current_frames().items():
            parts.append(f"--- {names.get(ident, '?')} ({ident})")
            parts.append("".join(traceback.format_stack(frame)).rstrip())
        logger.warning("\n".join(parts))

    # ── Auto-restart after a stuck microphone ─────────────────
    # Only a restart clears a hung PortAudio/CoreAudio stream (2026-11-06:
    # Pa_StopStream never returned). Runs only after a hung close.

    RESTART_POLL_S = 5.0

    def _restart_when_idle(self) -> None:
        """Schedule one self-restart; it waits for meetings to finish."""
        if getattr(self, "_restart_started", False):
            return
        self._restart_started = True
        logger.warning("Microphone stuck — MacWhisper will restart itself when idle")
        threading.Thread(target=self._restart_worker, daemon=True,
                         name="mic-stuck-restart").start()

    def _restart_worker(self, title: str = "MacWhisper — microphone stuck",
                        status: str = "Microphone stuck — restarting…",
                        overlay: bool = True) -> None:
        def busy():
            session = getattr(self, "_meeting_session", None)
            return bool((session and session.is_recording)
                        or getattr(self, "_meeting_finalizing", None))
        while busy():
            logger.info("Restart waits for the meeting to finish")
            time.sleep(self.RESTART_POLL_S)
        app_path = self._app_bundle_path()
        if app_path is None:
            # ./run.sh: a terminal session cannot be reopened from here
            logger.warning("Not running as MacWhisper.app — no auto-restart")
            return
        self._set_status(status)
        if overlay:
            AppHelper.callAfter(self._show_restart_overlay)
        self._notify(title, "Restarting MacWhisper…", "It will be back in a few seconds")
        pid = os.getpid()
        logger.warning("Relaunching %s (old pid %d)", app_path, pid)
        subprocess.Popen(["/bin/sh", "-c", self._relaunch_script(pid, app_path)],
                         start_new_session=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        AppHelper.callAfter(rumps.quit_application)

    @staticmethod
    def _relaunch_script(pid: int, app_path: str) -> str:
        """Wait for this process to exit (kill it if a stuck stream blocks
        exit), reopen the app, and tell the user if it did not come back
        (Airlock can block a launch)."""
        app = shlex.quote(app_path)
        exe = shlex.quote(f"{app_path}/Contents/MacOS/")
        note = ("display notification \"The microphone was stuck and MacWhisper "
                "could not reopen itself. Please open it.\" with title \"MacWhisper\"")
        return (f"for i in $(seq 1 20); do kill -0 {pid} 2>/dev/null || break; sleep 0.5; done; "
                f"kill -9 {pid} 2>/dev/null; sleep 1; "
                f"open {app}; sleep 20; "
                f"pgrep -f {exe} >/dev/null || osascript -e {shlex.quote(note)}")

    def _app_bundle_path(self) -> str | None:
        """/Applications/MacWhisper.app when this process is the app's launcher."""
        try:
            exe = subprocess.run(["ps", "-o", "comm=", "-p", str(os.getpid())],
                                 capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            return None
        marker = ".app/Contents/MacOS/"
        return exe.split(marker)[0] + ".app" if marker in exe else None

    def _show_restart_overlay(self) -> None:
        panel, text_view = create_overlay(mode="talk", frame_path=OVERLAY_FRAME_PATH)
        if panel:
            update_overlay(panel, text_view, "Microphone stuck — restarting MacWhisper…", "")

    # ── Permission setup (main thread) ────────────────────────

    def _open_permission_wizard(self, from_menu: bool = False) -> None:
        """Open the floating permission guide (non-modal; never sleeps here)."""
        if getattr(self, "_wizard_open", False):
            return
        self._wizard_open = True
        bundle = self._app_bundle_path()
        try:
            self._permission_guide = permission_guide.open_guide(
                from_menu=from_menu, bundle_path=bundle,
                on_finish=lambda result: self._permission_guide_done(
                    result, from_menu=from_menu, can_restart=bundle is not None))
            if self._permission_guide.finished:      # nothing was missing
                self._permission_guide = None
        except Exception as e:
            self._wizard_open = False
            self._reporter.report("the permission setup", e)

    def _permission_guide_done(self, result, *, from_menu: bool, can_restart: bool) -> None:
        self._wizard_open = False
        self._permission_guide = None
        ui = setup_wizard.AlertUI()
        try:
            if from_menu and not result.granted and not result.skipped:
                ui.ask("All set ✅", "MacWhisper has every permission it needs.", ["OK"])
            restart = setup_wizard.ask_restart(ui, result, can_restart=can_restart)
        except Exception as e:
            self._reporter.report("the permission setup", e)
            return
        if restart:
            threading.Thread(target=self._restart_worker, daemon=True, name="permission-restart",
                             kwargs={"title": "MacWhisper — applying permissions",
                                     "status": "Applying permissions — restarting…",
                                     "overlay": False}).start()

    def _stop_and_transcribe(self):
        self.recording = False
        print(f"[INFO] Recording stopped, frames: {len(self.frames)}")

        # ── 1. Stop audio stream IMMEDIATELY (no more data for live loop) ──
        mic_ok = self._close_mic_stream()

        # ── 2. Destroy overlay IMMEDIATELY so user sees instant response ──
        self._end_talk_overlay()

        # ── 3. Wait briefly for live loop to finish current inference ──
        # If it's stuck in a long hallucination inference, don't block forever.
        # The live loop checks self.recording and will exit after its current
        # inference completes; the final transcription runs in a queue anyway.
        if not self._live_loop_done.wait(timeout=3):
            logger.warning("Live loop still running (mid-inference) — proceeding")

        # The complete real-time text (concrete evidence of what the
        # subtitle window displayed during this session).
        realtime_text = getattr(self, "_qwen_live_text", "")

        # Log session_end with complete real-time text to subtitles.jsonl
        if realtime_text:
            self._log_subtitle_session_end(realtime_text)

        if not self.frames:
            self._set_title(self._idle_icon)
            self._set_status("Ready")
            if not mic_ok:
                self._restart_when_idle()
            return

        self._set_title("💬")
        self._set_status("Transcribing...")
        if not mic_ok:
            # Restart only after this dictation is transcribed and pasted
            self._restart_pending = True
        self.transcribe_queue.put((list(self.frames), realtime_text,
                                   getattr(self, "_ptt_mode", "dictate")))
        self.frames = []  # release memory immediately

    # ── Live Subtitles — unified loop (replaces old chunk + worker) ──

    def _loading_preview(self):
        """Qwen3 not ready yet (just launched / restarting): say so in the window.
        The recording is transcribed when Qwen3 is ready (see _final_text)."""
        try:
            for _ in range(40):                     # the overlay is created on the main thread
                panel = self._overlay_panel
                if panel:
                    AppHelper.callAfter(lambda p=panel: update_overlay(
                        p, self._overlay_text, "", "Qwen3 loading… keep talking"))
                    return
                time.sleep(0.05)
        finally:
            self._live_loop_done.set()

    def _qwen_live_loop(self):
        """Live subtitles with Qwen3: re-decode the whole utterance every 1 s.

        A failure here is logged only — the final pass (after release)
        falls back to Whisper and raises the alert if Qwen3 is really down.
        """
        frames_ref = self.frames  # list object for THIS recording

        flow = getattr(self, "correction", None)

        def update(confirmed, tail):
            shown = confirmed + " " + tail
            if flow is not None and (flow.is_hotword_echo(shown) or flow.only_terms(shown)):
                confirmed, tail = "", ""   # silence read back as the vocabulary list
            key = (confirmed, tail)
            if key == self._last_overlay_key or not self._overlay_panel:
                return
            self._last_overlay_key = key
            AppHelper.callAfter(
                lambda c=confirmed, u=tail: update_overlay(
                    self._overlay_panel, self._overlay_text, c, u
                )
            )
            if confirmed or tail:
                self._log_subtitle_live(confirmed, tail, {"engine": "qwen3"})

        try:
            self._qwen_live_text = qwen_engine.run_live_loop(
                self._qwen.backend,
                get_frames=lambda: list(frames_ref),
                is_recording=lambda: self.recording and self.frames is frames_ref,
                update=update,
                on_error=lambda e: logger.warning("Qwen3 live subtitles stopped: %s", e),
                use_timer=True,
                language=getattr(self, "language", UPGRADE_LANGUAGE),
            )
        except Exception as e:
            self._reporter.report("live subtitles (Qwen3)", e, while_recording=self.recording)
        finally:
            self._live_loop_done.set()

    def _log_subtitle(self, text, duration_s):
        """Log a committed segment to subtitle log."""
        _ensure_history_dirs()
        entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "type": "segment_commit",
            "audio_s": round(duration_s, 1),
            "text": text,
        }
        with open(SUBTITLE_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _log_subtitle_live(self, confirmed, unconfirmed, debug, mode="live"):
        """Log a live subtitle iteration to subtitle log."""
        _ensure_history_dirs()
        entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "type": f"{mode}_iter",
            "confirmed": confirmed or "",
            "unconfirmed": unconfirmed or "",
            "debug": debug,
        }
        with open(SUBTITLE_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _log_subtitle_session_end(self, realtime_text):
        """Log session_end with complete real-time text to subtitles.jsonl.

        This is the 'concrete evidence' — the full text that was displayed
        in the subtitle window across the entire Push-to-Talk session.
        """
        _ensure_history_dirs()
        entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "type": "session_end",
            "realtime_text": realtime_text,
            "char_count": len(realtime_text),
        }
        with open(SUBTITLE_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        logger.info("Session end logged: %d chars of real-time text", len(realtime_text))

    # ── Transcription (hold-to-record final pass) ──────────────

    def _transcription_worker(self):
        while True:
            item = self.transcribe_queue.get()
            # Unpack: (frames, realtime_text, mode); older producers send fewer fields
            mode = "dictate"
            if isinstance(item, tuple) and len(item) == 3:
                frames, realtime_text, mode = item
            elif isinstance(item, tuple) and len(item) == 2:
                frames, realtime_text = item
            else:
                frames, realtime_text = item, ""
            try:
                self._do_transcribe(frames, realtime_text=realtime_text, mode=mode)
            except Exception as e:
                self._reporter.report("final transcription — text was not pasted", e)
            finally:
                self.transcribe_queue.task_done()
                self._set_title(self._idle_icon)
                self._set_status("Ready")
                if (getattr(self, "_restart_pending", False)
                        and self.transcribe_queue.unfinished_tasks == 0):
                    self._restart_pending = False
                    self._restart_when_idle()

    def _final_text(self, audio_float, audio_int16, keep_on_fail=True, hotwords=True):
        """Final text for one utterance -> (text, model_used). Qwen3 only.

        Qwen3 still loading (right after launch): wait for it. A failed
        request: the engine restarts the sidecar and retries the same audio
        once. Still failing: the recording is saved to FAILED_DIR (menu:
        Retry Last Failed Recording), the user is alerted, nothing is pasted.
        hotwords=False: no vocabulary prompt (meeting recordings).
        """
        duration = len(audio_float) / SAMPLE_RATE
        qwen = getattr(self, "_qwen", None)
        model = getattr(qwen, "model_repo", None) or self.qwen_model
        try:
            if qwen is None:
                raise QwenUnavailable("Qwen3 engine is not set up (run: make qwen-setup)")
            if not qwen.started_ok:
                self._set_status("Qwen3 loading…")
                logger.warning("Dictation while Qwen3 is loading — waiting up to %.0fs", QWEN_WAIT_S)
                if not qwen.wait_ready(QWEN_WAIT_S):
                    # A start that just failed is not retried for every dictation
                    recent = time.monotonic() - getattr(self, "_qwen_start_failed_at", -1e9) < 60
                    if recent or not qwen.start(self._asr_model()):
                        self._qwen_start_failed_at = time.monotonic()
                        raise QwenUnavailable(qwen.last_error or "Qwen3 did not finish loading")
            t0 = time.time()
            language = getattr(self, "language", UPGRADE_LANGUAGE)
            text = (qwen.transcribe_final(audio_float, retry=True,
                                          lock_timeout=PTT_ENGINE_WAIT_S, language=language)
                    if hotwords else
                    qwen.transcribe_final(audio_float, retry=True, hotwords=False,
                                          language=language))
            self._qwen_recovered()
            self._note_empty_english(text, getattr(qwen, "model_repo", None) or model)
            print(f"[INFO] Final transcription (Qwen3): {time.time() - t0:.1f}s "
                  f"for {duration:.1f}s audio")
            print(f"[INFO] Result: {text}")
            return text, model
        except QwenBusy as e:
            # Engine healthy but held by another request: keep the dictation,
            # no outage alert (2026-10-29: one was lost waiting with no timeout)
            path = self._save_failed_audio(audio_int16) if keep_on_fail else None
            logger.warning("Dictation not transcribed (%s) — saved: %s", e, path)
            self._set_status("Not transcribed — engine busy, saved (menu: Retry Last Failed Recording)")
            self._notify("MacWhisper — not transcribed (engine busy)", "Recording saved",
                         "Menu → Retry Last Failed Recording")
            return "", model
        except QwenUnavailable as e:
            path = self._save_failed_audio(audio_int16) if keep_on_fail else None
            where = (f" Recording saved: {path} — menu → Retry Last Failed Recording." if path
                     else "" if keep_on_fail else " The recording is still saved — try again later.")
            self._qwen_failed(f"{e}.{where}", e)
            # The alert shows once per incident; every failed dictation still says so
            self._set_status("Not transcribed — saved (menu: Retry Last Failed Recording)")
            self._notify("MacWhisper — not transcribed", "Recording saved",
                         "Menu → Retry Last Failed Recording")
            return "", model

    def _save_failed_audio(self, audio_int16, name: str | None = None) -> str | None:
        """Keep a recording Qwen3 could not transcribe (never lose a dictation).
        Meeting audio lands here only when its final transcript failed."""
        try:
            os.makedirs(FAILED_DIR, exist_ok=True)
            base = os.path.join(FAILED_DIR, name or time.strftime("%Y%m%d_%H%M%S"))
            path, n = base + ".wav", 1
            while os.path.exists(path):          # never overwrite an earlier recording
                n += 1
                path = f"{base}_{n}.wav"
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(np.asarray(audio_int16, dtype=np.int16).tobytes())
            logger.warning("Untranscribed recording saved: %s", path)
            return path
        except Exception:
            logger.exception("Saving the failed recording failed")
            return None

    def _retry_failed_recording(self, _=None):
        """Menu: transcribe the newest saved recording. Dictation text goes to
        the clipboard; a meeting is written to a transcript file (path copied)."""
        lock = getattr(self, "_retry_lock", None)
        if lock is None:
            lock = self._retry_lock = threading.Lock()
        if not lock.acquire(blocking=False):
            self._notify("MacWhisper", "Retry already running", "Please wait")
            return

        def run():
            try:
                files = sorted(glob.glob(os.path.join(FAILED_DIR, "*.wav")), key=os.path.getmtime)
                if not files:
                    self._notify("MacWhisper", "No failed recordings", "Nothing to retry")
                    return
                path = files[-1]
                is_meeting = os.path.basename(path).startswith("meeting_")
                with wave.open(path, "rb") as wf:
                    pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
                text, _model = self._final_text(pcm.astype(np.float32) / 32768.0, pcm,
                                                keep_on_fail=False, hotwords=not is_meeting)
                if not text:
                    return                       # _final_text alerted; the WAV stays
                name = os.path.basename(path)[:-4]
                if name.startswith("meeting_"):
                    os.makedirs(MEETINGS_DIR, exist_ok=True)
                    out = os.path.join(MEETINGS_DIR, f"{name}_recovered.md")
                    with open(out, "w", encoding="utf-8") as f:
                        f.write(f"# Meeting {name[8:]} — recovered transcript (Qwen3)\n\n{text}\n")
                    pyperclip.copy(out)
                    what = f"Transcript saved: {out} (path copied)"
                else:
                    flow = getattr(self, "correction", None)
                    text = flow.process(text).text if flow is not None else text
                    pyperclip.copy(text)
                    what = "Text copied to clipboard"
                os.replace(path, path + ".done")
                logger.warning("Retried %s -> %d chars. %s", path, len(text), what)
                self._notify("MacWhisper — retried recording", what, text[:80])
            except Exception as e:
                self._reporter.report("Retry Last Failed Recording (the recording is kept)", e)
            finally:
                lock.release()
        threading.Thread(target=run, daemon=True).start()

    def _teach_correction(self, raw_text):
        """⇧ + Push to Talk: "CIC 应该是 CSE" teaches a correction; nothing is pasted."""
        learned = self.correction.teach(raw_text)
        if learned:
            wrong, right = learned
            msg = f"Learned: {wrong} → {right}"
            logger.warning("Correction taught by voice: %r -> %r", wrong, right)
        elif learn.is_same_sides(raw_text):
            msg = (f"Both sides were heard the same (“{raw_text[:40]}”). "
                   "Use menu → Add Correction… and type it, e.g. 哈什 = hash")
            logger.warning("Correction command heard both sides the same: %r", raw_text)
        else:
            msg = f"Didn't catch a correction in: {raw_text[:60]}"
            logger.warning("Correction command not understood: %r", raw_text)
        try:
            with open(TRANSCRIPT_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps({"timestamp": datetime.datetime.now().isoformat(), "type": "teach",
                                    "raw_text": raw_text, "learned": list(learned) if learned else None},
                                   ensure_ascii=False) + "\n")
        except OSError:
            logger.exception("Could not log correction command")
        self._set_status(msg)
        rumps.notification("MacWhisper", "Correction", msg)

    def _heard_speech(self, audio) -> bool | None:
        """Did the recording contain any speech? None when VAD is unavailable (= don't know)."""
        if not getattr(self, "_vad_available", False):
            return None
        try:
            ms = self._vad.speech_ms(audio)
        except Exception:
            logger.exception("VAD speech check failed")
            return None
        if ms is not None:
            logger.info("VAD: %d ms of speech in %.1f s", ms, len(audio) / SAMPLE_RATE)
        return None if ms is None else ms >= MIN_SPEECH_MS

    def _do_transcribe(self, frames, realtime_text="", mode="dictate"):
        """Final transcription pass using the ASR backend.

        This runs after recording stops. For short recordings or when
        live mode is off, this is the only transcription. For live mode,
        this provides a final high-quality pass over the full audio.

        Args:
            frames: List of audio frames (int16 numpy arrays).
            realtime_text: Complete text from real-time subtitle display
                (committed_history). Saved alongside offline text for
                comparison / concrete evidence.
        """
        # Ensure live loop has fully exited before starting Metal inference
        # (concurrent Metal inferences cause assertion failures / crashes)
        done_event = getattr(self, "_live_loop_done", None)
        if done_event and not done_event.wait(timeout=15):
            logger.warning("Live loop did not exit in time — proceeding anyway")

        audio = np.concatenate(frames, axis=0).squeeze()
        audio_float = audio.astype(np.float32) / 32768.0
        duration = len(audio_float) / SAMPLE_RATE

        # Save audio WAV (only when save_audio is enabled)
        _ensure_history_dirs()
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        wav_path = None
        if self.save_audio:
            wav_path = os.path.join(AUDIO_DIR, f"{timestamp}.wav")
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(audio.tobytes())
            print(f"[INFO] Saved audio: {wav_path}")

        raw_text, model_used = self._final_text(audio_float, audio)
        if mode == "correct":
            self._teach_correction(raw_text)
            return
        flow = getattr(self, "correction", None)
        heard = self._heard_speech(audio)
        processed = (flow.process(raw_text, heard_speech=heard) if flow is not None
                     else correction_flow.Processed(raw_text=raw_text, text=raw_text))
        text = processed.text
        collapsed = False
        if getattr(self, "collapse_repeats", True):   # "我我我们" -> "我们" (roadmap D)
            tidy = qwen_text.collapse_repeats(text)
            collapsed, text = tidy != text, tidy
        plain_text, style = text, getattr(self, "paste_style", "original")
        ai_text = self._beautify(text) if style != "original" else None
        if ai_text:
            text = ai_text
        elif style != "original" and plain_text:
            self._set_status("AI style unavailable — pasted the original")

        # English mode records what the model detected for this dictation
        record_lang = qwen_backend.record_language(
            getattr(self, "language", UPGRADE_LANGUAGE),
            getattr(getattr(self, "_qwen", None), "last_language", None))
        # Save enhanced history (Qwen3 returns no word timestamps)
        save_enhanced_history(
            history_dir=MEETINGS_DIR,
            audio_file=os.path.basename(wav_path) if wav_path else None,
            words=[],
            text=text,
            model=model_used,
            duration_s=duration,
            language=record_lang,
        )

        # Log transcription result with both offline and real-time text
        log_entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "audio_file": os.path.basename(wav_path) if wav_path else None,
            "model": model_used,
            "duration_s": round(duration, 1),
            "text": text,
            "language": record_lang,
        }
        if processed.corrections or processed.learned or collapsed:
            log_entry["raw_text"] = raw_text
        if processed.corrections or processed.learned:
            log_entry["corrections"] = processed.corrections
            log_entry["learned"] = processed.learned
        if collapsed:
            log_entry["collapsed"] = True
        if ai_text:
            log_entry["plain_text"] = plain_text
            log_entry["style"] = style
        elif style != "original" and plain_text:
            log_entry["style_failed"] = style
        if realtime_text:
            log_entry["realtime_text"] = realtime_text
        with open(TRANSCRIPT_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        print(f"[INFO] Logged transcript: {TRANSCRIPT_LOG}")

        if text:
            self._auto_paste(text + " ")

    # ── Live Subtitles — overlay ──────────────────────────────

    def _create_overlay(self, mode: str = "talk", gen: int | None = None):
        if mode == "talk" and not getattr(self, "recording", True):
            # Queued creation that lost the race with a fast release/cancel
            logger.info("Skipping talk overlay: recording already ended")
            return
        if mode == "talk" and gen is not None and gen != getattr(self, "_rec_gen", gen):
            # Queued for an earlier press that was already released; a new
            # press set recording=True again, so the check above lets it through.
            logger.info("Skipping talk overlay: stale recording %s (now %s)",
                        gen, self._rec_gen)
            return
        if self._overlay_panel:
            # Never overwrite the reference: an unreferenced panel stays on screen
            logger.warning("Overlay already open (%s) — closing it before a new one",
                           getattr(self, "_overlay_mode", "?"))
            self._destroy_overlay()
        on_stop = self._stop_meeting_from_overlay if mode == "meeting" else None
        panel, text_view = create_overlay(mode=mode, frame_path=OVERLAY_FRAME_PATH,
                                          on_stop=on_stop)
        if panel:
            self._overlay_panel = panel
            self._overlay_text = text_view
            self._overlay_mode = mode
            print("[INFO] Overlay panel created")
        else:
            print("[ERROR] Failed to create overlay panel")

    def _destroy_overlay(self):
        if self._overlay_panel:
            destroy_overlay(self._overlay_panel)
            self._overlay_panel = None
            self._overlay_text = None
            self._overlay_mode = None
            print("[INFO] Overlay panel destroyed")

    def _end_talk_overlay(self):
        """Queue closing the Push to Talk overlay, even if it is not built yet.

        Runs on the main thread after any queued creation, so it sees the panel
        that creation made. A meeting overlay is left alone.
        """
        def close():
            if self._overlay_panel and getattr(self, "_overlay_mode", "talk") != "meeting":
                self._destroy_overlay()
        AppHelper.callAfter(close)

    # ── Auto-paste ───────────────────────────────────────────

    PASTE_TIMEOUT_S = 5

    def _auto_paste(self, text) -> bool:
        """Copy the text and press ⌘V. Returns True when the paste keystroke was sent.

        Never loses a dictation: the text is already in transcripts.jsonl; on any
        failure it stays on the clipboard (or menu → Copy Last Transcript) and
        the user is told. A clipboard that did not take the text is never pasted
        (⌘V would insert whatever was there before)."""
        try:
            pyperclip.copy(text)
            if pyperclip.paste() != text:          # pasteboard busy: one more try
                logger.warning("Clipboard did not take the dictation — copying again")
                time.sleep(0.1)
                pyperclip.copy(text)
                if pyperclip.paste() != text:
                    raise RuntimeError("clipboard kept its old content")
        except Exception as e:
            logger.error("Copying the dictation to the clipboard failed: %s", e)
            self._notify("MacWhisper — not pasted", "Could not copy the text",
                         "Menu → Copy Last Transcript")
            return False
        time.sleep(0.2)
        try:
            r = subprocess.run(
                ["osascript", "-e",
                 'tell application "System Events" to keystroke "v" using command down'],
                capture_output=True, text=True, timeout=self.PASTE_TIMEOUT_S)
            ok, why = r.returncode == 0, (r.stderr or "").strip()
        except Exception as e:                     # timeout, osascript missing
            ok, why = False, f"{type(e).__name__}: {e}"
        if not ok:
            logger.error("Auto-paste failed (%s) — text left on the clipboard", why[:200])
            self._notify("MacWhisper — not pasted", "The text is on the clipboard",
                         "Press ⌘V to paste it")
        return ok

    def _copy_last_transcript(self, _=None):
        """Menu: put the newest dictation back on the clipboard."""
        text = ""
        try:
            with open(TRANSCRIPT_LOG, encoding="utf-8") as f:
                lines = f.readlines()
            for line in reversed(lines[-500:]):
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if entry.get("text"):
                    text = entry["text"]
                    break
        except OSError:
            pass
        if not text:
            self._notify("MacWhisper", "No dictation yet", "Nothing to copy")
            return
        pyperclip.copy(text)
        self._notify("MacWhisper — copied", "Last dictation is on the clipboard", text[:80])


def _check_audio_device():
    """Verify at least one audio input device is available."""
    try:
        devices = sd.query_devices()
        has_input = any(
            d.get("max_input_channels", 0) > 0
            for d in devices
        )
        if not has_input:
            rumps.alert(
                title="MacWhisper – No Microphone",
                message="No audio input device found. Please connect a microphone and restart MacWhisper.",
            )
            sys.exit(1)
    except Exception as e:
        print(f"[WARN] Audio device check failed: {e}")


if __name__ == "__main__":
    # Owner-only data (dictations, transcripts, audio, logs): first, before
    # any file or directory is created — new files 0600, dirs 0700.
    private_dirs.set_private_umask()

    # Read log_level from config (before app init, since basicConfig must be early)
    _cfg_log_level = "WARNING"
    try:
        with open(CONFIG_PATH) as _f:
            _cfg_log_level = json.load(_f).get("log_level", "WARNING")
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    _file_level = getattr(logging, _cfg_log_level.upper(), logging.WARNING)

    # Configure logging — configurable level to file, WARNING to console
    _log_file = os.path.join(LOG_DIR, "macwhisper.log")
    os.makedirs(LOG_DIR, exist_ok=True)
    _handlers = [logging.FileHandler(_log_file, encoding="utf-8")]
    # WARNING+ also to the console (./run.sh). Not when stderr IS the log
    # (double-clicked app: the launcher redirects it there) — every line
    # would be written twice.
    if not _stream_is_file(sys.stderr, _log_file):
        _console = logging.StreamHandler()
        _console.setLevel(logging.WARNING)
        _handlers.append(_console)
    logging.basicConfig(
        level=_file_level,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=_handlers,
    )
    # Older versions wrote ~/.macwhisper as 0755/0644; tighten it once.
    private_dirs.tighten_tree(_DATA_DIR)

    # One MacWhisper only (double-click + ./run.sh would fight over hotkeys
    # and the mic). Before the run marker, so a refused launch leaves the
    # running app's crash marker alone.
    if not _claim_single_instance():
        sys.exit(0)

    # ── Crash evidence: hard crashes (SIGABRT/SIGSEGV) bypass Python's
    #    exception handling entirely. faulthandler writes them to crash.log,
    #    and the run marker lets the next launch tell the user.
    import atexit
    crash_guard.enable_faulthandler(CRASH_LOG_PATH)
    _marker = crash_guard.RunMarker(RUN_MARKER_PATH)
    _PREVIOUS_CRASH_TAIL = _previous_crash_tail(_marker)
    _marker.create()
    atexit.register(_marker.clear)

    _check_audio_device()
    try:
        _app = TranscriberApp()

        # Menu Quit and SIGTERM (logout/shutdown, ./run.sh restart) share one
        # cleanup: save an active meeting, clear the run marker, close Qwen3.
        # SIGTERM first asks for a normal quit; if the main thread is stuck
        # (e.g. a modal alert), the guard cleans up and exits after 8 s.
        _guard = quit_guard.install(
            request_quit=lambda: AppHelper.callAfter(rumps.quit_application),
            cleanup=lambda: _app._quit_cleanup(_marker),
            deadline_s=8.0,
        )
        rumps.events.before_quit.register(_guard.run_cleanup)
        atexit.register(_guard.run_cleanup)
        _app.run()
    except Exception:
        import traceback
        crash_log = os.path.join(LOG_DIR, "crash.log")
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(crash_log, "a", encoding="utf-8") as f:
            f.write(f"\n{'='*60}\n")
            f.write(f"MacWhisper v{__version__} crash at {datetime.datetime.now().isoformat()}\n")
            f.write(f"{'='*60}\n")
            traceback.print_exc(file=f)
        print(f"[FATAL] Crash logged to {crash_log}")
        traceback.print_exc()
        sys.exit(1)
