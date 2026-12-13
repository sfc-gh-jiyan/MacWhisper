"""Non-modal permission guide: controller logic (no AppKit) and a panel smoke test."""

import sys

import pytest

import permission_guide as g
import permissions as p


class FakePerms:
    GRANTED, NOT_DETERMINED, DENIED = p.GRANTED, p.NOT_DETERMINED, p.DENIED
    PERMISSIONS = p.PERMISSIONS

    def __init__(self, states):
        self.states = dict(states)
        self.calls = []

    def status(self, key):
        return self.states[key]

    def request(self, key):
        self.calls.append(("request", key))

    def open_settings(self, key):
        self.calls.append(("settings", key))
        return True


ALL_MISSING = {"microphone": p.DENIED, "accessibility": p.DENIED,
               "input_monitoring": p.DENIED, "screen_audio": p.DENIED}


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _guide(states, **kw):
    perms, clock, done = FakePerms(states), Clock(), []
    ctl = g.GuideController(perms=perms, clock=clock, on_finish=done.append, **kw)
    ctl.start()
    return ctl, perms, clock, done


def _grant_and_tick(ctl, perms, clock, key):
    perms.states[key] = p.GRANTED
    ctl.tick()
    clock.t += g.DONE_SHOW_S
    ctl.tick()


def test_startup_selects_required_missing_only_in_order():
    ctl, *_ = _guide({**ALL_MISSING, "microphone": p.GRANTED})
    assert [x.key for x in ctl.todo] == ["accessibility", "input_monitoring"]


def test_menu_includes_optional_screen_audio_with_label():
    ctl, *_ = _guide({**ALL_MISSING, "microphone": p.GRANTED, "accessibility": p.GRANTED,
                      "input_monitoring": p.GRANTED}, from_menu=True)
    assert [x.key for x in ctl.todo] == ["screen_audio"]
    assert ctl.texts()["title"] == ("Turn on: Screen & System Audio Recording "
                                    "(optional, Meeting Mode only)")


def test_after_quit_and_reopen_it_resumes_at_the_first_permission_still_off():
    ctl, *_ = _guide({**ALL_MISSING, "microphone": p.GRANTED, "accessibility": p.GRANTED})
    assert ctl.current.key == "input_monitoring"
    assert ctl.texts()["counter"] == "Step 1 of 1"


def test_texts_name_the_exact_pane_and_bundle_path():
    ctl, *_ = _guide(ALL_MISSING, bundle_path="/Users/me/Applications/MacWhisper.app")
    t = ctl.texts()
    assert t["title"] == "Turn on: Microphone" and t["counter"] == "Step 1 of 3"
    assert t["path"] == "System Settings → Privacy & Security → Microphone"
    assert t["why"] == p.get("microphone").why
    assert "/Users/me/Applications/MacWhisper.app" in t["steps"][1] and '"+"' in t["steps"][1]
    assert "Quit & Reopen" in t["steps"][2]
    assert t["status"] == g.WAITING


def test_texts_fall_back_to_the_generic_bundle_path():
    perm = p.get("input_monitoring")
    t = g.texts(perm, 1, 3, None)
    assert t["path"] == "System Settings → Privacy & Security → Input Monitoring"
    assert "/Applications/MacWhisper.app" in t["steps"][1]


def test_each_step_requests_and_opens_settings():
    ctl, perms, *_ = _guide({**ALL_MISSING, "microphone": p.GRANTED, "input_monitoring": p.GRANTED})
    assert perms.calls == [("request", "accessibility"), ("settings", "accessibility")]


def test_tick_shows_turned_on_then_advances():
    ctl, perms, clock, done = _guide(ALL_MISSING)
    ctl.tick()
    assert ctl.current.key == "microphone"            # still off: keep waiting
    perms.states["microphone"] = p.GRANTED
    ctl.tick()
    assert ctl.texts()["status"] == g.TURNED_ON and ctl.current.key == "microphone"
    clock.t += g.DONE_SHOW_S / 2
    ctl.tick()
    assert ctl.current.key == "microphone"
    clock.t += g.DONE_SHOW_S
    ctl.tick()
    assert ctl.current.key == "accessibility" and ctl.texts()["status"] == g.WAITING


def test_finish_reports_granted_and_skipped():
    ctl, perms, clock, done = _guide(ALL_MISSING)
    _grant_and_tick(ctl, perms, clock, "microphone")
    ctl.skip()
    _grant_and_tick(ctl, perms, clock, "input_monitoring")
    (result,) = done
    assert result.granted == ["microphone", "input_monitoring"]
    assert result.skipped == ["accessibility"] and result.restart is False
    assert ctl.finished and ctl.current is None and ctl.texts() == {}


def test_nothing_missing_finishes_at_once_with_an_empty_result():
    ctl, perms, _, done = _guide({k: p.GRANTED for k in ALL_MISSING})
    (result,) = done
    assert result.granted == [] and result.skipped == [] and perms.calls == []


def test_closing_the_window_skips_the_rest():
    ctl, perms, clock, done = _guide(ALL_MISSING)
    _grant_and_tick(ctl, perms, clock, "microphone")
    ctl.close()
    ctl.close()                                       # second close is a no-op
    (result,) = done
    assert result.granted == ["microphone"]
    assert result.skipped == ["accessibility", "input_monitoring"]


def test_close_while_turned_on_is_shown_keeps_it_granted():
    ctl, perms, clock, done = _guide(ALL_MISSING)
    perms.states["microphone"] = p.GRANTED
    ctl.tick()
    ctl.close()
    assert done[0].granted == ["microphone"] and "microphone" not in done[0].skipped


def test_microphone_not_determined_uses_the_system_prompt_without_settings():
    ctl, perms, clock, done = _guide({**ALL_MISSING, "microphone": p.NOT_DETERMINED})
    assert perms.calls == [("request", "microphone")]
    assert ctl.texts()["status"] == g.ASKING
    ctl.tick()                                        # still undecided: no Settings
    assert perms.calls == [("request", "microphone")]
    _grant_and_tick(ctl, perms, clock, "microphone")
    assert ctl.current.key == "accessibility"


def test_microphone_prompt_declined_falls_back_to_settings():
    ctl, perms, *_ = _guide({**ALL_MISSING, "microphone": p.NOT_DETERMINED})
    perms.states["microphone"] = p.DENIED
    ctl.tick()
    assert perms.calls[-1] == ("settings", "microphone")
    assert ctl.texts()["status"] == g.WAITING and ctl.current.key == "microphone"


def test_open_settings_button_reopens_the_current_pane():
    ctl, perms, *_ = _guide(ALL_MISSING)
    ctl.open_settings()
    assert perms.calls[-1] == ("settings", "microphone")


def test_open_guide_shows_a_window_only_when_something_is_missing():
    shown = []

    class FakeWindow:
        def __init__(self, controller):
            self.controller = controller

        def refresh(self):
            pass

        def show(self):
            shown.append(self.controller.current.key)

    done = []
    g.open_guide(perms=FakePerms(ALL_MISSING), on_finish=done.append, window_factory=FakeWindow)
    assert shown == ["microphone"] and done == []
    g.open_guide(perms=FakePerms({k: p.GRANTED for k in ALL_MISSING}),
                 on_finish=done.append, window_factory=FakeWindow)
    assert shown == ["microphone"] and len(done) == 1


def test_the_guide_never_sleeps(monkeypatch):
    import time
    monkeypatch.setattr(time, "sleep", lambda *_: pytest.fail("sleep on the main thread"))
    ctl, perms, clock, done = _guide({**ALL_MISSING, "microphone": p.NOT_DETERMINED})
    for key in ("microphone", "accessibility", "input_monitoring"):
        _grant_and_tick(ctl, perms, clock, key)
    assert done[0].granted == ["microphone", "accessibility", "input_monitoring"]


@pytest.mark.skipif(sys.platform != "darwin", reason="AppKit panel needs macOS")
def test_panel_builds_floating_non_activating_at_top_right_without_showing():
    AppKit = pytest.importorskip("AppKit")
    if AppKit.NSScreen.mainScreen() is None:
        pytest.skip("no screen (headless)")
    ctl = g.GuideController(perms=FakePerms(ALL_MISSING))
    window = g.GuideWindow(ctl)
    panel = window.panel
    assert panel.level() == AppKit.NSFloatingWindowLevel
    assert panel.styleMask() & AppKit.NSWindowStyleMaskNonactivatingPanel
    assert not panel.hidesOnDeactivate() and not panel.isVisible()
    visible = AppKit.NSScreen.mainScreen().visibleFrame()
    frame = panel.frame()
    assert frame.origin.x + frame.size.width <= visible.origin.x + visible.size.width
    assert frame.origin.x > visible.origin.x + visible.size.width / 2
    assert window.labels["title"].stringValue() == "Turn on: Microphone"
    window.close()


def test_texts_cover_every_permission_with_its_own_location():
    perms = p.PERMISSIONS
    for i, perm in enumerate(perms):
        t = g.texts(perm, i, len(perms), "/Applications/MacWhisper.app")
        assert t["path"] == f"System Settings → Privacy & Security → {perm.name}"
        assert t["counter"] == f"Step {i + 1} of {len(perms)}"
        assert any("/Applications/MacWhisper.app" in s for s in t["steps"])


def test_texts_microphone_prompt_says_click_allow():
    mic = p.get("microphone")
    t = g.texts(mic, 0, 4, None, prompting=True)
    assert 'click "Allow"' in t["steps"][0]
    assert 'click "Allow"' not in g.texts(mic, 0, 4, None)["steps"][0]


def test_accessibility_pane_renamed_on_macos_27():
    acc = p.get("accessibility")
    assert g.pane_name(acc, 27) == "Device Control and Data Access"
    assert g.pane_name(acc, 26) == "Accessibility"
    assert g.pane_name(acc, None) == "Accessibility"
    t = g.texts(acc, 1, 4, None, macos_major=27)
    assert t["path"] == "System Settings → Privacy & Security → Device Control and Data Access"
    assert t["title"] == "Turn on: Device Control and Data Access"


def test_other_panes_keep_their_names_on_macos_27():
    for key in ("microphone", "input_monitoring", "screen_audio"):
        perm = p.get(key)
        assert g.pane_name(perm, 27) == perm.name


def test_path_line_points_to_open_settings_and_scrolling():
    t = g.texts(p.get("input_monitoring"), 2, 4, None, macos_major=27)
    assert "Open Settings" in t["hint"] and "scroll" in t["hint"]
