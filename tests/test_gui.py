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


def _wait(app, worker, timeout=10.0):
    import time

    t = time.time()
    while worker.isRunning() and time.time() - t < timeout:
        app.processEvents()
        time.sleep(0.02)
    app.processEvents()


def test_project_tab_load_match_and_pick(win, app, tmp_path, monkeypatch, sample_project):
    from pathlib import Path

    from ytsplit import project as pj

    def fake_search(q, limit):
        if "Black Parade" in q:  # no upload with the same length -> needs a check
            return [{"title": "My Chemical Romance - Welcome To The Black Parade", "duration": 311,
                     "url": "https://youtu.be/mcr", "channel": "MCR"}]
        return []

    def fake_match(src, search=None, **kw):
        if "Black Parade" in src.name:
            return pj.match.__wrapped__(src, fake_search, pause=0)
        src.url, src.match_title, src.match_duration = "https://youtu.be/x", src.query, round(src.length)
        src.status, src.note = "matched", "length matches"
        return src

    real = pj.match
    fake_match.__wrapped__ = real
    monkeypatch.setattr(pj, "match", fake_match)
    monkeypatch.setattr(pj, "default_output_dir", lambda pl: tmp_path / "out")
    tab = win.project_tab
    assert tab.load(sample_project)
    assert tab.tree.topLevelItemCount() == 19
    _wait(app, tab.worker)
    st = {s.query: s.status for s in tab.plist.sources}
    assert st["Welcome to the Black Parade"] == "review"
    assert sum(v == "matched" for v in st.values()) == 18
    assert "1 to check" in tab.summary.text()
    assert (tmp_path / "out" / pj.MATCHES_FILE).exists()  # matches saved for the next run
    i = next(i for i, s in enumerate(tab.plist.sources) if s.status == "review")
    pj.choose_candidate(tab.plist.sources[i], 0)
    tab._refresh(i)
    assert tab.rows[i].text(5).startswith("✓")
    assert tab.make_btn.isEnabled()
