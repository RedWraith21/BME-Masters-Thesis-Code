"""Tests for drive_report.py: angle wrapping, target text, value formatting, session numbers and
the other drives shown, and the metric card bands (run: python -m pytest test_drive_report.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drive_report import Target, fmt, miss, status, target_text, wrap  # noqa: E402


def test_wrap():
    assert wrap(190) == -170 and wrap(-190) == 170 and wrap(45) == 45


def test_closed_target():
    t = Target(40, 50, 10)
    assert status(45, t, "deg") == "good" and status(50.4, t, "deg") == "good"   # prints 50
    assert status(50.6, t, "deg") == "warn" and miss(50.6, t, "deg") == 1
    assert status(30, t, "deg") == "warn" and miss(30, t, "deg") == -10
    assert status(29.4, t, "deg") == "alert"


def test_open_target():
    t = Target(0, None, 50)
    assert status(250, t, "ms") == "good" and status(-50, t, "ms") == "warn"
    assert status(-67, t, "ms") == "alert"
    assert target_text(t, "ms") == "≥ 0 ms"


def test_fmt():
    assert fmt(-238.8, "ms") == "−239 ms" and fmt(26.4, "deg") == "26°"
    assert target_text(Target(-5, 5, 10), "deg") == "−5° to 5°"


def test_session_and_others():
    from drive_report import MAP_X, MAP_Y, drive_list, other_drives, session_number
    assert session_number("T12") == 2 and session_number("T9") == 1
    assert drive_list([3, 1, 2]) == "Drives 1–3" and drive_list([1, 4]) == "Drives 1, 4"
    xs = {1: 10.0, 2: "BAD TRIAL", 3: 30.0, 4: 40.0, 5: 50.0, 6: 60.0, 7: 70.0, 8: 80.0}
    data = {"T9": {MAP_X[1]: xs, MAP_Y[1]: {d: 90.0 for d in xs}}}
    assert [d for d, _, _ in other_drives(data, "T9", 8)] == [3, 4, 5, 6, 7]
    assert [d for d, _, _ in other_drives(data, "T9", 3)] == [1]
    assert [d for d, _, _ in other_drives(data, "T9", 3, [2, 7])] == [7]


def test_card_bands():
    from drive_report import CARDS
    bands = {title: target for title, _, target, _ in CARDS}
    x, tilt, pull = bands["RB X-Factor"], bands["RB Spine Tilt"], bands["Plant to Pull Timing"]
    assert [status(v, x, "deg") for v in (24.4, 25, 39, 45, 65, 65.6)] == \
        ["alert", "warn", "warn", "good", "warn", "alert"]
    assert [status(v, tilt, "deg") for v in (-26, -25, -11, -10, 10, 25, 26)] == \
        ["alert", "warn", "warn", "good", "good", "warn", "alert"]
    assert [status(v, pull, "ms") for v in (-267, -250, -17, 0, 83)] == \
        ["alert", "warn", "warn", "good", "good"]
