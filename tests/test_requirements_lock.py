"""requirements.lock must pin every package the app imports at runtime.

Silero VAD's torch.hub code imports packaging and torchaudio; a lock without
them made every fresh install fall back to RMS VAD (2026-12-09).
"""

from pathlib import Path

REQUIRED_RUNTIME = ("packaging", "torch", "torchaudio")

_LOCK = Path(__file__).resolve().parent.parent / "requirements.lock"


def _locked_names():
    names = set()
    for line in _LOCK.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            names.add(line.split("==")[0].strip().lower())
    return names


def test_lock_pins_required_runtime_packages():
    missing = [name for name in REQUIRED_RUNTIME if name not in _locked_names()]
    assert not missing, f"requirements.lock lacks: {missing}"


def test_lock_entries_are_exact_pins():
    for line in _LOCK.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            assert "==" in line, line
