import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
try:
    from PySide6.QtWidgets import QApplication
except ImportError as e:  # missing system GL libs on headless CI
    pytest.skip(f"Qt not usable here: {e}", allow_module_level=True)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings

    # keep the test's ticks out of the real user settings
    for fmt in (QSettings.Format.NativeFormat, QSettings.Format.IniFormat):
        QSettings.setPath(fmt, QSettings.Scope.UserScope, str(tmp_path))
    from ytsplit.gui.app import MainWindow

    w = MainWindow()
    yield w
    w.close()


def test_default_is_vocals_and_music_only(win):
    o = win.current_options()
    assert not (o.instruments or o.drum_kit or o.woodwinds or o.lead_backing or o.gender or o.speakers or o.dereverb)
    assert o.extra == []
    assert o.quality == "balanced" and o.output_format == "flac"


def test_toggles_map_to_options(win):
    win.cb_drums.setChecked(True)  # drum kit implies instruments
    assert win.cb_instruments.isChecked()
    win.cb_lead.setChecked(True)
    win.cb_gender.setChecked(True)
    o = win.current_options()
    assert o.instruments and o.drum_kit and o.lead_backing and o.gender
    win.cb_instruments.setChecked(False)  # turning instruments off also turns the kit off
    assert not win.cb_drums.isChecked()


def test_queue_add_remove(win):
    uid = win.add_to_queue("/music/a.mp3", "a", 61)
    assert win.items[uid].state == "queued"
    assert "1 waiting" in win.queue_count.text()
    win._update(uid, "Done", 1.0, "done")
    win.clear_finished()
    assert not win.items


def test_more_instruments(win):
    assert win.current_options().instruments_by_name == []  # off by default
    win.more_instruments = ["synth", "organ"]
    win.cb_more.setChecked(True)
    assert win.current_options().instruments_by_name == ["synth", "organ"]
    from ytsplit.gui.app import InstrumentPicker

    dlg = InstrumentPicker(win, ["piano"])
    assert dlg.selected() == ["piano"] and len(dlg.boxes) == 41
