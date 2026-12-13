"""Non-modal permission guide: a small floating window, one permission at a time.

Replaces the modal "still off → Check Again" dialogs of setup_wizard.run. The
window floats at the top-right of the screen (System Settings opens centered,
so it stays visible next to it) and never takes focus. A 1 s NSTimer polls the
current permission; when it turns on, the window shows "✅ Turned on" and moves
to the next one. Nothing sleeps on the main thread.

The logic lives in GuideController (pure Python, tested without AppKit); the
AppKit window in GuideWindow only draws the controller's texts and forwards
button clicks. Selection is by live status, so after a macOS "Quit & Reopen"
the guide starts again at the first permission that is still off.
"""

from __future__ import annotations

import logging
import platform
import time

import permissions
from setup_wizard import Result

logger = logging.getLogger(__name__)

DEFAULT_BUNDLE_PATH = "/Applications/MacWhisper.app"
DONE_SHOW_S = 0.8                 # how long "✅ Turned on" stays before advancing
POLL_S = 1.0
WAITING = "Waiting… closes by itself when it's on"
TURNED_ON = "✅ Turned on"
ASKING = "Waiting for your answer in the macOS prompt…"
HINT = "Click Open Settings to jump straight there (or scroll down the list)."
# macOS 27 renamed the Accessibility privacy list (seen 2026-12-12 on 27.2.1)
_RENAMED = {"accessibility": (27, "Device Control and Data Access")}


def macos_major() -> int | None:
    """Major macOS version (27 for 27.2.1), or None if unknown."""
    try:
        return int(platform.mac_ver()[0].split(".")[0])
    except (ValueError, IndexError):
        return None


def pane_name(perm, major: int | None) -> str:
    """Name of the permission's list in System Settings on this macOS."""
    renamed = _RENAMED.get(perm.key)
    if renamed and major is not None and major >= renamed[0]:
        return renamed[1]
    return perm.name


def select(perms=permissions, *, from_menu: bool = False) -> list:
    """Permissions to set up, in order: required ones (optional too from the menu) not granted."""
    return [perm for perm in perms.PERMISSIONS
            if (perm.required or from_menu) and perms.status(perm.key) != perms.GRANTED]


def texts(perm, index: int, total: int, bundle_path: str | None,
          prompting: bool = False, macos_major: int | None = None) -> dict:
    """Everything the window shows for one permission (index is 0-based).

    prompting: macOS is showing its own prompt (first microphone request)."""
    app_path = bundle_path or DEFAULT_BUNDLE_PATH
    name = pane_name(perm, macos_major)
    title = f"Turn on: {name}"
    if not perm.required:
        title += " (optional, Meeting Mode only)"
    first = ('1. macOS is asking now: click "Allow" in its prompt. No prompt? '
             'Find "MacWhisper" at the location above and turn its switch on.'
             if prompting else
             '1. Find "MacWhisper" in the list and turn its switch on.')
    return {
        "counter": f"Step {index + 1} of {total}",
        "title": title,
        "why": perm.why,
        "path": f"System Settings → Privacy & Security → {name}",
        "hint": HINT,
        "steps": [
            first,
            f'2. Not in the list? Click "+" and choose {app_path} '
            "(or drag it in from Finder).",
            '3. If macOS asks "Quit & Reopen", click it — MacWhisper restarts '
            "and setup continues.",
        ],
    }


class GuideController:
    """Walks through the missing permissions; tick() is called every POLL_S."""

    def __init__(self, *, perms=permissions, from_menu: bool = False,
                 bundle_path: str | None = None, on_finish=None, on_update=None,
                 clock=time.monotonic):
        self.perms = perms
        self.from_menu = from_menu
        self.bundle_path = bundle_path
        self.on_finish = on_finish
        self.on_update = on_update
        self.clock = clock
        self.todo = select(perms, from_menu=from_menu)
        self.index = 0
        self.result = Result()
        self.status_line = WAITING
        self.finished = False
        self._done_at: float | None = None
        self._prompting = False
        self.macos_major = macos_major()
        logger.info("Permission guide: missing %s (from_menu=%s)",
                    [p.key for p in self.todo], from_menu)

    @property
    def current(self):
        return self.todo[self.index] if not self.finished and self.index < len(self.todo) else None

    def texts(self) -> dict:
        perm = self.current
        if perm is None:
            return {}
        return {**texts(perm, self.index, len(self.todo), self.bundle_path, self._prompting,
                         self.macos_major),
                "status": self.status_line}

    def start(self) -> None:
        if not self.todo:
            self._finish()
            return
        self._begin()

    def tick(self) -> None:
        perm = self.current
        if perm is None:
            return
        now = self.clock()
        if self._done_at is not None:
            if now - self._done_at >= DONE_SHOW_S:
                self._advance()
            return
        state = self.perms.status(perm.key)
        if state == self.perms.GRANTED:
            logger.info("Permission %s granted", perm.key)
            self.result.granted.append(perm.key)
            self.status_line = TURNED_ON
            self._done_at = now
            self._changed()
        elif self._prompting and state != self.perms.NOT_DETERMINED:
            # Microphone prompt answered "Don't Allow": fall back to Settings.
            logger.info("Microphone prompt declined; opening System Settings")
            self._prompting = False
            self.status_line = WAITING
            self.perms.open_settings(perm.key)
            self._changed()

    def open_settings(self) -> None:
        perm = self.current
        if perm is not None:
            self.perms.open_settings(perm.key)

    def skip(self) -> None:
        perm = self.current
        if perm is None:
            return
        logger.info("Permission %s skipped", perm.key)
        self.result.skipped.append(perm.key)
        self._advance()

    def close(self) -> None:
        """Window closed: everything not yet granted is skipped."""
        if self.finished:
            return
        rest = [p.key for p in self.todo[self.index:] if p.key not in self.result.granted]
        logger.info("Permission guide closed; skipping %s", rest)
        self.result.skipped.extend(rest)
        self._finish()

    def _begin(self) -> None:
        perm = self.current
        self._done_at = None
        first = self.perms.status(perm.key)
        self._prompting = perm.key == "microphone" and first == self.perms.NOT_DETERMINED
        self.status_line = ASKING if self._prompting else WAITING
        self.perms.request(perm.key)          # prompt, or adds MacWhisper to the list
        if not self._prompting:
            self.perms.open_settings(perm.key)
        self._changed()

    def _advance(self) -> None:
        self.index += 1
        if self.index >= len(self.todo):
            self._finish()
        else:
            self._begin()

    def _finish(self) -> None:
        self.finished = True
        logger.info("Permission guide done: granted=%s skipped=%s",
                    self.result.granted, self.result.skipped)
        self._changed()
        if self.on_finish:
            self.on_finish(self.result)

    def _changed(self) -> None:
        if self.on_update:
            self.on_update()


def open_guide(*, perms=permissions, from_menu: bool = False, bundle_path: str | None = None,
               on_finish=None, window_factory=None) -> GuideController:
    """Create the controller and, if anything is missing, its window. Main thread."""
    controller = GuideController(perms=perms, from_menu=from_menu,
                                 bundle_path=bundle_path, on_finish=on_finish)
    if controller.todo:
        window = (window_factory or GuideWindow)(controller)
        controller.window = window
        controller.on_update = window.refresh
        controller.start()
        window.show()
    else:
        controller.start()
    return controller


# ── AppKit window ──────────────────────────────────────────

_Target = None


def _target_class():
    """NSObject subclass for button actions and the timer (defined once, lazily)."""
    global _Target
    if _Target is None:
        from Foundation import NSObject

        class PermissionGuideTarget(NSObject):
            def initWithWindow_(self, owner):
                self = self.init()
                if self is not None:
                    self.owner = owner
                return self

            def tick_(self, _timer):
                self.owner._on_tick()

            def skip_(self, _sender):
                self.owner.controller.skip()

            def openSettings_(self, _sender):
                self.owner.controller.open_settings()

            def showInFinder_(self, _sender):
                self.owner._show_in_finder()

            def windowWillClose_(self, _note):
                self.owner._on_closed()

        _Target = PermissionGuideTarget
    return _Target


class GuideWindow:
    """Floating, non-activating NSPanel at the top-right of the main screen."""

    WIDTH, HEIGHT, MARGIN = 440.0, 354.0, 20.0

    def __init__(self, controller: GuideController):
        from AppKit import (NSBackingStoreBuffered, NSFloatingWindowLevel, NSPanel,
                            NSScreen, NSWindowStyleMaskClosable,
                            NSWindowStyleMaskNonactivatingPanel, NSWindowStyleMaskTitled)
        from Foundation import NSMakeRect
        self.controller = controller
        self._timer = None
        self._closing = False
        self.target = _target_class().alloc().initWithWindow_(self)
        visible = NSScreen.mainScreen().visibleFrame()
        x = visible.origin.x + visible.size.width - self.WIDTH - self.MARGIN
        y = visible.origin.y + visible.size.height - self.HEIGHT - self.MARGIN
        style = (NSWindowStyleMaskTitled | NSWindowStyleMaskClosable
                 | NSWindowStyleMaskNonactivatingPanel)
        panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(x, y, self.WIDTH, self.HEIGHT), style, NSBackingStoreBuffered, False)
        panel.setTitle_("MacWhisper — Permissions")
        panel.setLevel_(NSFloatingWindowLevel)
        panel.setHidesOnDeactivate_(False)
        panel.setFloatingPanel_(True)
        panel.setReleasedWhenClosed_(False)
        panel.setDelegate_(self.target)
        self.panel = panel
        self.labels = {}
        content = panel.contentView()
        rows = (("counter", 314, 18, 11.0, False), ("title", 286, 24, 15.0, True),
                ("why", 244, 40, 12.0, False), ("path", 220, 20, 12.0, True),
                ("hint", 198, 20, 11.0, False),
                ("steps", 100, 92, 12.0, False), ("status", 70, 22, 12.0, True))
        for key, top, height, size, bold in rows:
            label = self._label(NSMakeRect(20, top, self.WIDTH - 40, height), size, bold)
            content.addSubview_(label)
            self.labels[key] = label
        buttons = (("Open Settings", "openSettings:", 20, 110),
                   ("Show MacWhisper.app in Finder", "showInFinder:", 136, 210),
                   ("Skip", "skip:", 352, 68))
        for title, action, left, width in buttons:
            content.addSubview_(self._button(NSMakeRect(left, 20, width, 30), title, action))
        self.refresh()

    def _label(self, frame, size, bold):
        from AppKit import NSFont, NSTextField
        label = NSTextField.alloc().initWithFrame_(frame)
        label.setEditable_(False)
        label.setSelectable_(True)
        label.setBezeled_(False)
        label.setDrawsBackground_(False)
        label.setFont_(NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size))
        label.cell().setWraps_(True)
        return label

    def _button(self, frame, title, action):
        from AppKit import NSButton
        button = NSButton.alloc().initWithFrame_(frame)
        button.setTitle_(title)
        button.setBezelStyle_(1)                   # NSBezelStyleRounded
        button.setTarget_(self.target)
        button.setAction_(action)
        return button

    def refresh(self) -> None:
        if self.controller.finished:
            self.close()
            return
        values = self.controller.texts()
        for key, label in self.labels.items():
            value = values.get(key, "")
            label.setStringValue_("\n".join(value) if isinstance(value, list) else value)

    def show(self) -> None:
        from Foundation import NSRunLoop, NSRunLoopCommonModes, NSTimer
        self.panel.orderFrontRegardless()          # visible without stealing focus
        self._timer = NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
            POLL_S, self.target, "tick:", None, True)
        NSRunLoop.mainRunLoop().addTimer_forMode_(self._timer, NSRunLoopCommonModes)

    def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._stop_timer()
        self.panel.close()

    def _on_tick(self) -> None:
        try:
            self.controller.tick()
        except Exception as e:
            logger.warning("Permission guide tick failed: %s", e)

    def _on_closed(self) -> None:
        self._stop_timer()
        if not self.controller.finished:
            self._closing = True
            self.controller.close()

    def _stop_timer(self) -> None:
        if self._timer is not None:
            self._timer.invalidate()
            self._timer = None

    def _show_in_finder(self) -> None:
        from AppKit import NSWorkspace
        from Foundation import NSURL
        path = self.controller.bundle_path or DEFAULT_BUNDLE_PATH
        logger.info("Showing %s in Finder", path)
        NSWorkspace.sharedWorkspace().activateFileViewerSelectingURLs_(
            [NSURL.fileURLWithPath_(path)])
