"""'Project / list' tab: rebuild a Mixcraft project's source files (or a list of file names)."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import project as pj
from .theme import BAD, GOOD, MUTED, WARN

log = logging.getLogger("ytsplit")

LIST_FILTER = "Projects and lists (*.mx9 *.mx8 *.mx7 *.txt *.json);;Mixcraft projects (*.mx9 *.mx8 *.mx7);;" \
              "Lists (*.txt *.json);;All files (*)"
PROJECT_EXTS = (".mx9", ".mx8", ".mx7", ".json", ".txt")

STATUS_TEXT = {
    "new": ("Not looked up yet", MUTED),
    "matched": ("✓ Ready", GOOD),
    "review": ("? Check the match", WARN),
    "done": ("✓ Done", GOOD),
    "failed": ("✗ Failed", BAD),
    "skipped": ("– Skipped", MUTED),
    "running": ("…", None),
}


def _delta_text(s: pj.Source) -> str:
    d = s.delta
    if d is None:
        return ""
    return "exact" if abs(d) < 0.05 else f"{d:+.1f}s"


# =============================================================================== workers
class MatchWorker(QThread):
    updated = Signal(int)
    finished_all = Signal()

    def __init__(self, plist: pj.ProjectList, indexes: list[int], force: bool = False):
        super().__init__()
        self.plist, self.indexes, self.force = plist, indexes, force
        self.cancel = threading.Event()

    def run(self):
        fails = 0
        for i in self.indexes:
            if self.cancel.is_set():
                break
            s = self.plist.sources[i]
            if self.force:
                s.pinned = False
                s.url = None
            if not s.url and fails >= 3:
                s.status, s.note = "review", "not searched: YouTube search kept failing (press Find videos to retry)"
            elif not s.url:
                s.status, s.note = "running", "Searching YouTube…"
                self.updated.emit(i)
                pj.match(s)
                fails = fails + 1 if s.note.startswith("Search failed") else 0
                log.info("%s %s -> %s (%s)", "✓" if s.status == "matched" else "?", s.name,
                         s.match_title or "-", _delta_text(s) or "length ?")
            self.updated.emit(i)
        self.finished_all.emit()


class ProjectWorker(QThread):
    progress = Signal(int, str, float)  # source index, text, 0..1
    updated = Signal(int)
    finished_all = Signal()

    def __init__(self, plist: pj.ProjectList, indexes: list[int], out_dir: Path, quality: str,
                 model_dir: Path, download_dir: Path, pipeline_cache: dict):
        super().__init__()
        self.plist, self.indexes, self.out_dir = plist, indexes, out_dir
        self.quality, self.model_dir, self.download_dir = quality, model_dir, download_dir
        self.cache = pipeline_cache
        self.cancel = threading.Event()

    def run(self):
        from ..pipeline import Cancelled

        current = {"i": -1}
        runner = pj.Runner(self.out_dir, self.model_dir, self.download_dir, quality=self.quality,
                           pipeline=self.cache.get("pipe"), cancel_event=self.cancel,
                           progress=lambda _s, text, frac: self.progress.emit(current["i"], text, frac))
        try:
            for i in self.indexes:
                if self.cancel.is_set():
                    break
                current["i"] = i
                s = self.plist.sources[i]
                s.status = "running"
                self.updated.emit(i)
                try:
                    runner.run(s)
                except Cancelled:
                    self.updated.emit(i)
                    break
                log.info("%s %s: %s", "✓" if s.status == "done" else "✗", s.name, s.note)
                self.updated.emit(i)
                try:
                    self.plist.save(self.out_dir / pj.MATCHES_FILE)
                except OSError:
                    pass
        finally:
            if runner._pipe is not None:
                self.cache["pipe"] = runner._pipe
            pj.write_report(self.plist, self.out_dir)
            self.finished_all.emit()


# =============================================================================== dialog
class MatchDialog(QDialog):
    """Pick another search result for a song, or paste a link."""

    def __init__(self, parent, src: pj.Source):
        super().__init__(parent)
        self.src = src
        self.setWindowTitle("Choose the video for this song")
        self.resize(860, 440)
        v = QVBoxLayout(self)
        want = f"Wanted: <b>{src.query or src.name}</b>"
        if src.length is not None:
            want += f" &nbsp;·&nbsp; exact length in your project: <b>{pj.fmt_len(src.length)}</b>"
        lab = QLabel(want)
        lab.setWordWrap(True)
        v.addWidget(lab)
        hint = QLabel("Pick the upload with the same length so your clips stay in time. "
                      "Length differences are shown in the Δ column.")
        hint.setObjectName("Muted")
        hint.setWordWrap(True)
        v.addWidget(hint)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Title", "Channel", "Length", "Δ"])
        self.tree.setRootIsDecorated(False)
        hdr = self.tree.header()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2, 3):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        for i, c in enumerate(src.candidates):
            d = c.get("delta")
            row = QTreeWidgetItem([c.get("title") or "", c.get("channel") or "", pj.fmt_len(c.get("duration")),
                                   "" if d is None else ("exact" if abs(d) < 0.5 else f"{d:+.0f}s")])
            row.setData(0, Qt.ItemDataRole.UserRole, i)
            row.setToolTip(0, c.get("url") or "")
            if d is not None:
                row.setForeground(3, QBrush(QColor(GOOD if abs(d) <= pj.LENGTH_TOLERANCE else WARN)))
            self.tree.addTopLevelItem(row)
            if c.get("url") == src.url:
                self.tree.setCurrentItem(row)
        self.tree.itemDoubleClicked.connect(lambda *_: self.accept())
        v.addWidget(self.tree, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel("…or paste a link:"))
        self.link = QLineEdit()
        self.link.setPlaceholderText("https://www.youtube.com/watch?v=…")
        row.addWidget(self.link, 1)
        v.addLayout(row)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def apply(self) -> bool:
        link = self.link.text().strip()
        if link:
            pj.pin_url(self.src, link)
            return True
        cur = self.tree.currentItem()
        if cur is None:
            return False
        pj.choose_candidate(self.src, cur.data(0, Qt.ItemDataRole.UserRole))
        return True


# =============================================================================== tab
class ProjectTab(QWidget):
    """Owned by MainWindow; uses its bottom bar (Stop / progress / status) and quality setting."""

    def __init__(self, window):
        super().__init__()
        self.win = window
        self.plist: pj.ProjectList | None = None
        self.rows: list[QTreeWidgetItem] = []
        self.worker: QThread | None = None

        v = QVBoxLayout(self)
        v.setContentsMargins(12, 12, 12, 12)
        top = QHBoxLayout()
        self.open_btn = QPushButton("Open project or list…")
        self.open_btn.setObjectName("Primary")
        self.open_btn.clicked.connect(self.open_dialog)
        self.info = QLabel("Open a Mixcraft project (.mx9) or a .txt list of file names, e.g.\n"
                           "1_The Weeknd - Blinding Lights (Lyrics)_(Vocals).wav")
        self.info.setObjectName("Muted")
        self.info.setWordWrap(True)
        top.addWidget(self.open_btn)
        top.addWidget(self.info, 1)
        v.addLayout(top)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Song", "Makes", "Length", "Video found", "Δ", "Status"])
        self.tree.setRootIsDecorated(False)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        hdr = self.tree.header()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        hdr.resizeSection(0, 260)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Interactive)
        hdr.resizeSection(5, 190)
        self.tree.itemDoubleClicked.connect(lambda item, _c: self.change_match(item))
        v.addWidget(self.tree, 1)

        out = QHBoxLayout()
        out.addWidget(QLabel("Save files to:"))
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("The project's own source folder")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse)
        out.addWidget(self.out_edit, 1)
        out.addWidget(browse)
        v.addLayout(out)

        row = QHBoxLayout()
        self.find_btn = QPushButton("Find videos")
        self.find_btn.setToolTip("Search YouTube for every song not matched yet")
        self.find_btn.clicked.connect(self.find_matches)
        self.change_btn = QPushButton("Change match…")
        self.change_btn.clicked.connect(lambda: self.change_match(self.tree.currentItem()))
        self.save_btn = QPushButton("Save list…")
        self.save_btn.setToolTip("Save songs and chosen links as .json (edit or share it, open it again later)")
        self.save_btn.clicked.connect(self.save_list)
        self.summary = QLabel("")
        self.summary.setObjectName("Muted")
        self.make_btn = QPushButton("Make files")
        self.make_btn.setObjectName("Primary")
        self.make_btn.setToolTip("Download, split and save every ready song under its exact file name")
        self.make_btn.clicked.connect(self.make_files)
        for b in (self.find_btn, self.change_btn, self.save_btn):
            row.addWidget(b)
        row.addWidget(self.summary, 1)
        row.addWidget(self.make_btn)
        v.addLayout(row)
        self._enable()

    # ---------------------------------------------------------------- loading
    def open_dialog(self):
        start = self.win.settings.value("project_dir", str(Path.home()))
        f, _ = QFileDialog.getOpenFileName(self, "Open Mixcraft project or list", start, LIST_FILTER)
        if f:
            self.load(Path(f))

    def load(self, path: Path) -> bool:
        try:
            plist = pj.load(path)
        except Exception as e:  # noqa: BLE001
            self.info.setText(f"Could not read {path.name}: {e}")
            return False
        self.win.settings.setValue("project_dir", str(path.parent))
        self.plist = plist
        out = pj.default_output_dir(plist)
        self.out_edit.setText(str(out))
        reused = pj.reuse_matches(plist, out)
        for s in plist.sources:
            if pj.outputs_exist(s, out):
                s.status, s.note = "done", "already there"
        text = f"<b>{path.name}</b>: {len(plist.files)} files from {len(plist.sources)} songs"
        if plist.output_dir and not Path(plist.output_dir).is_dir():
            text += f" · the project's folder {plist.output_dir} doesn't exist here, so files go next to it"
        if plist.skipped:
            text += f" · {len(plist.skipped)} not from YouTube (skipped)"
        if reused:
            text += f" · re-using {reused} earlier match(es)"
        text += "<br>Which splits to make comes from the file names; only <i>Quality</i> on the right is used."
        self.info.setText(text)
        self.info.setToolTip("\n".join(f"Skipped {f}: {w}" for f, w in plist.skipped))
        self._fill()
        if any(s.status == "new" for s in plist.sources):
            self.find_matches()
        return True

    def _fill(self):
        self.tree.clear()
        self.rows = []
        for i, s in enumerate(self.plist.sources):
            row = QTreeWidgetItem()
            row.setData(0, Qt.ItemDataRole.UserRole, i)
            self.tree.addTopLevelItem(row)
            self.rows.append(row)
            self._refresh(i)
        self._enable()

    def _refresh(self, i: int, text: str | None = None):
        s = self.plist.sources[i]
        row = self.rows[i]
        row.setText(0, s.query or s.name)
        row.setToolTip(0, "\n".join(o.filename for o in s.outputs))
        row.setText(1, " + ".join(o.stem for o in s.outputs))
        row.setText(2, pj.fmt_len(s.length) if s.length else "?")
        found = s.match_title or (s.url or "")
        if s.match_channel:
            found += f"  ·  {s.match_channel}"
        row.setText(3, found)
        row.setToolTip(3, s.url or "")
        row.setText(4, _delta_text(s))
        d = s.delta
        if d is not None:
            ok = abs(d) <= (pj.LENGTH_WARN if s.status == "done" else pj.LENGTH_TOLERANCE)
            row.setForeground(4, QBrush(QColor(GOOD if ok else WARN)))
        label, color = STATUS_TEXT.get(s.status, (s.status, None))
        if s.status == "running":
            label = text or s.note or "Working…"
        row.setText(5, label)
        row.setToolTip(5, s.note)
        if color:
            row.setForeground(5, QBrush(QColor(color)))
        self._summarise()

    def _summarise(self):
        if not self.plist:
            self.summary.setText("")
            return
        c = {k: 0 for k in STATUS_TEXT}
        for s in self.plist.sources:
            c[s.status] = c.get(s.status, 0) + 1
        parts = [f"{c['done']} done", f"{c['matched']} ready"]
        if c["review"]:
            parts.append(f"{c['review']} to check")
        if c["failed"]:
            parts.append(f"{c['failed']} failed")
        self.summary.setText(" · ".join(parts))

    def _busy(self) -> bool:
        return bool(self.worker and self.worker.isRunning()) or bool(self.win.worker and self.win.worker.isRunning())

    def _enable(self):
        has = self.plist is not None
        busy = self._busy()
        for b in (self.find_btn, self.change_btn, self.save_btn, self.make_btn):
            b.setEnabled(has and not busy)
        self.open_btn.setEnabled(not busy)

    # ---------------------------------------------------------------- actions
    def browse(self):
        d = QFileDialog.getExistingDirectory(self, "Save the files to", self.out_edit.text())
        if d:
            self.out_edit.setText(d)

    def find_matches(self, force: bool = False):
        if not self.plist or self._busy():
            return
        idx = [i for i, s in enumerate(self.plist.sources) if s.status != "done" and (force or not s.url)]
        if not idx:
            self.win.status.setText("Every song already has a video.")
            return
        self.worker = MatchWorker(self.plist, idx, force)
        self.worker.updated.connect(self._refresh)
        self.worker.finished_all.connect(self._matched)
        self.win.status.setText(f"Searching YouTube for {len(idx)} song(s)…")
        self.win.stop_btn.setEnabled(True)
        self.win.start_btn.setEnabled(False)
        self.worker.start()
        self._enable()

    def _matched(self):
        self.win.stop_btn.setEnabled(False)
        self.win.start_btn.setEnabled(True)
        n = sum(s.status == "review" for s in self.plist.sources)
        if n:
            self.win.status.setText(f"{n} song(s) need a check (marked ?): double-click one to pick the right video.")
        else:
            self.win.status.setText("All songs matched. Press Make files.")
        self._save_quietly()
        self._enable()

    def change_match(self, item: QTreeWidgetItem | None):
        if item is None or not self.plist or self._busy():
            return
        s = self.plist.sources[item.data(0, Qt.ItemDataRole.UserRole)]
        dlg = MatchDialog(self, s)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.apply():
            if s.status == "done":
                s.status = "matched"
            self._refresh(item.data(0, Qt.ItemDataRole.UserRole))
            self._save_quietly()

    def save_list(self):
        if not self.plist:
            return
        start = str(Path(self.out_edit.text() or ".") / pj.MATCHES_FILE)
        f, _ = QFileDialog.getSaveFileName(self, "Save list", start, "ytsplit list (*.json)")
        if f:
            self.plist.save(Path(f))
            self.win.status.setText(f"Saved {f}")

    def _save_quietly(self):
        try:
            out = Path(self.out_edit.text())
            out.mkdir(parents=True, exist_ok=True)
            self.plist.save(out / pj.MATCHES_FILE)
        except OSError:
            pass

    def make_files(self):
        if not self.plist or self._busy():
            return
        idx = [i for i, s in enumerate(self.plist.sources) if s.status in ("matched", "failed", "new") and s.url]
        review = [s for s in self.plist.sources if s.status == "review"]
        if not idx:
            self.win.status.setText("Nothing ready: find videos first, or check the songs marked ?."
                                    if review else "All files are already there.")
            return
        from .app import app_data_dir

        out = Path(self.out_edit.text()).expanduser()
        self.win.settings.setValue("project_out", str(out))
        self.worker = ProjectWorker(self.plist, idx, out, self.win.quality.currentData(),
                                    app_data_dir() / "models", app_data_dir() / "downloads",
                                    self.win._pipeline_cache)
        self.win.worker = self.worker
        self.worker.progress.connect(self._progress)
        self.worker.updated.connect(self._refresh)
        self.worker.finished_all.connect(self._made)
        self._total = len(idx)
        self._done_before = 0
        self.win.start_btn.setEnabled(False)
        self.win.stop_btn.setEnabled(True)
        msg = f"Making {len(idx)} song(s)"
        if review:
            msg += f" ({len(review)} marked ? are skipped until you check them)"
        self.win.status.setText(msg + "… the first run downloads the AI models, which can take a few minutes")
        self.worker.start()
        self._enable()

    def _progress(self, i: int, text: str, frac: float):
        if i < 0:
            return
        self._refresh(i, text)
        pos = self.worker.indexes.index(i) if i in self.worker.indexes else 0
        self.win.overall.setValue(int(1000 * (pos + frac) / max(1, self._total)))
        self.win.status.setText(f"{self.plist.sources[i].query}: {text}")

    def _made(self):
        self.win.start_btn.setEnabled(True)
        self.win.stop_btn.setEnabled(False)
        self.win.overall.setValue(1000)
        for i in range(len(self.plist.sources)):
            if self.plist.sources[i].status == "running":
                self.plist.sources[i].status = "matched"
            self._refresh(i)
        out = Path(self.out_edit.text())
        bad = [s for s in self.plist.sources if s.status != "done"]
        if bad:
            self.win.status.setText(f"Finished: {len(self.plist.sources) - len(bad)} of {len(self.plist.sources)} "
                                    f"songs done. What's missing is listed in {out / 'missing.txt'}")
        else:
            self.win.status.setText(f"All {len(self.plist.files)} files are in {out}. Open the project in Mixcraft.")
        self._enable()
