"""ytsplit desktop app (PySide6 / Qt).

Search YouTube or paste links / drop files, tick which splits you want, press Start.
"""

from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, QSize, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QIcon, QPixmap
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from .theme import STYLESHEET

log = logging.getLogger("ytsplit")

APP_NAME = "ytsplit"


def app_data_dir() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / APP_NAME


def default_output_dir() -> Path:
    music = Path.home() / "Music"
    return (music if music.exists() else Path.home()) / "ytsplit"


def fmt_duration(sec) -> str:
    if not sec:
        return ""
    sec = int(sec)
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


# =============================================================================== queue model
@dataclass
class QueueItem:
    uid: int
    source: str
    title: str
    duration: float | None = None
    status: str = "Waiting"
    state: str = "queued"  # queued | running | done | failed | cancelled
    progress: float = 0.0
    out_dir: Path | None = None
    extra: dict = field(default_factory=dict)


# =============================================================================== workers
class LogBridge(QObject, logging.Handler):
    message = Signal(str)

    def __init__(self):
        QObject.__init__(self)
        logging.Handler.__init__(self, level=logging.INFO)
        self.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))

    def emit(self, record):  # noqa: D401 - logging.Handler API
        try:
            self.message.emit(self.format(record))
        except RuntimeError:  # widget gone during shutdown
            pass


class SearchWorker(QThread):
    results = Signal(list)
    failed = Signal(str)

    def __init__(self, query: str, site: str, limit: int = 20):
        super().__init__()
        self.query, self.site, self.limit = query, site, limit

    def run(self):
        from ..download import friendly_error, search

        try:
            self.results.emit(search(self.query, limit=self.limit, site=self.site))
        except Exception as e:  # noqa: BLE001
            self.failed.emit(friendly_error(e))


class ResolveWorker(QThread):
    """Turns pasted links (incl. playlists) into individual queue entries."""

    resolved = Signal(list)  # list of (source, title, duration)
    failed = Signal(str, str)

    def __init__(self, inputs: list[str]):
        super().__init__()
        self.inputs = inputs

    def run(self):
        from ..download import Downloader

        dl = Downloader(download_dir=app_data_dir() / "downloads")
        tracks = dl.enumerate(self.inputs)
        self.resolved.emit([(t.source, t.display_name, t.duration) for t in tracks])
        for src, why in dl.errors:
            self.failed.emit(src, why)


class GpuProbe(QThread):
    found = Signal(str, bool)

    def run(self):
        try:
            import torch

            if torch.cuda.is_available():
                self.found.emit(f"GPU: {torch.cuda.get_device_name(0)}", True)
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self.found.emit("GPU: Apple Silicon (MPS)", True)
            else:
                self.found.emit("No GPU found — running on CPU (much slower)", False)
        except Exception as e:  # noqa: BLE001
            self.found.emit(f"PyTorch problem: {e}", False)


class JobWorker(QThread):
    item_update = Signal(int, str, float, str)  # uid, status text, 0..1 progress, state
    item_done = Signal(int, str)  # uid, output dir
    finished_all = Signal()

    def __init__(self, options, output_dir: Path, pipeline_cache: dict):
        super().__init__()
        self.options = options
        self.output_dir = output_dir
        self.jobs: queue.Queue = queue.Queue()
        self.cancel = threading.Event()
        self._cache = pipeline_cache  # keeps loaded models between runs

    def enqueue(self, item: QueueItem):
        self.jobs.put((item.uid, item.source, item.title))

    def _pipeline(self):
        from ..pipeline import Pipeline

        pipe = self._cache.get("pipe")
        if pipe is None:
            pipe = Pipeline(self.options, model_dir=app_data_dir() / "models")
            self._cache["pipe"] = pipe
        pipe.opt = self.options  # loaded models are kept; only the choice of splits changes
        pipe.cancel_event = self.cancel
        return pipe

    def run(self):
        from ..download import Downloader, Track, friendly_error, is_url
        from ..pipeline import Cancelled

        self.output_dir.mkdir(parents=True, exist_ok=True)
        current = {"uid": None}

        def dl_progress(_track, frac):
            self.item_update.emit(current["uid"], f"Downloading {frac:.0%}", 0.15 * frac, "running")

        def sep_progress(label, step, total):
            frac = 0.15 + 0.85 * (step - 1) / max(1, total)
            self.item_update.emit(current["uid"], f"{label} ({step}/{total})", frac, "running")

        dl = Downloader(download_dir=app_data_dir() / "downloads", progress=dl_progress)
        try:
            pipe = self._pipeline()
        except Exception as e:  # noqa: BLE001
            log.error("Could not start: %s", e)
            while not self.jobs.empty():
                uid, *_ = self.jobs.get()
                self.item_update.emit(uid, f"Failed: {e}", 0, "failed")
            self.finished_all.emit()
            return
        pipe.progress = sep_progress

        while not self.cancel.is_set():
            try:
                uid, source, title = self.jobs.get_nowait()
            except queue.Empty:
                break
            current["uid"] = uid
            t0 = time.time()
            try:
                self.item_update.emit(uid, "Downloading…" if is_url(source) else "Reading file…", 0.0, "running")
                track = Track(source=source, title=title)
                if not is_url(source):
                    p = Path(source)
                    track = Track(source=str(p), path=p, title=p.stem)
                else:
                    track = dl.download(track)
                if self.cancel.is_set():
                    raise Cancelled()
                res = pipe.process(track, self.output_dir)
                if res.skipped:
                    self.item_update.emit(uid, "Already done", 1.0, "done")
                else:
                    self.item_update.emit(uid, f"Done — {len(res.files)} tracks in {time.time() - t0:.0f}s", 1.0, "done")
                self.item_done.emit(uid, str(res.out_dir))
                log.info("✓ %s → %s", track.display_name, res.out_dir)
            except Cancelled:
                self.item_update.emit(uid, "Stopped", 0.0, "cancelled")
                break
            except Exception as e:  # noqa: BLE001
                msg = friendly_error(e)
                log.error("✗ %s: %s", title or source, msg)
                log.debug("details", exc_info=True)
                self.item_update.emit(uid, f"Failed: {msg}", 0.0, "failed")
        # anything left after Stop
        while not self.jobs.empty():
            uid, *_ = self.jobs.get()
            self.item_update.emit(uid, "Waiting", 0.0, "queued")
        self.finished_all.emit()


# =============================================================================== widgets
class ProgressCell(QProgressBar):
    def __init__(self):
        super().__init__()
        self.setRange(0, 1000)
        self.setTextVisible(False)
        self.setFixedHeight(8)


class InstrumentPicker(QDialog):
    """Grouped checkboxes for the 41 single-instrument models."""

    def __init__(self, parent, selected: list[str]):
        from ..models import MEGA53_GROUPS

        super().__init__(parent)
        self.setWindowTitle("Choose instruments")
        self.boxes: dict[str, QCheckBox] = {}
        v = QVBoxLayout(self)
        intro = QLabel("Each ticked instrument gets its own track. Each one adds a model download (~78 MB, "
                       "once) and roughly 10-20 s per song on a GPU.")
        intro.setWordWrap(True)
        intro.setObjectName("Muted")
        v.addWidget(intro)
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(10)
        for i, (group, stems) in enumerate(MEGA53_GROUPS.items()):
            box = QGroupBox(group.replace("&", "&&"))  # a single & would become a shortcut marker
            bl = QVBoxLayout(box)
            bl.setSpacing(2)
            for stem, label in stems.items():
                cb = QCheckBox(label)
                cb.setChecked(stem in selected)
                self.boxes[stem] = cb
                bl.addWidget(cb)
            bl.addStretch(1)
            grid.addWidget(box, i // 3, i % 3)
        v.addLayout(grid)
        row = QHBoxLayout()
        none = QPushButton("Clear all")
        none.clicked.connect(lambda: [b.setChecked(False) for b in self.boxes.values()])
        common = QPushButton("Common picks")
        common.setToolTip("Synth, piano, organ, strings, brass, saxophone")
        common.clicked.connect(lambda: [b.setChecked(k in ("synth", "piano", "organ", "strings", "brass", "saxophone"))
                                        for k, b in self.boxes.items()])
        row.addWidget(none)
        row.addWidget(common)
        row.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        row.addWidget(bb)
        v.addLayout(row)

    def selected(self) -> list[str]:
        return [k for k, b in self.boxes.items() if b.isChecked()]


class MainWindow(QMainWindow):
    THUMB = QSize(112, 63)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"ytsplit {__version__} — split songs into vocals, instruments and voices")
        self.resize(1280, 820)
        self.setAcceptDrops(True)
        self.settings = QSettings(APP_NAME, APP_NAME)
        self.items: dict[int, QueueItem] = {}
        self.rows: dict[int, QTreeWidgetItem] = {}
        self._next_uid = 1
        self.worker: JobWorker | None = None
        self._pipeline_cache: dict = {}
        self._threads: list[QThread] = []
        self.net = QNetworkAccessManager(self)

        self._build_ui()
        self._load_settings()
        self._wire_logging()

        probe = GpuProbe()
        probe.found.connect(self._on_gpu)
        self._keep(probe).start()

    # ------------------------------------------------------------------ layout
    def _build_ui(self):
        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(18, 14, 18, 14)
        outer.setSpacing(12)

        # header
        head = QHBoxLayout()
        title = QLabel("ytsplit")
        title.setObjectName("AppTitle")
        sub = QLabel("Download from YouTube & 1000+ sites and split into vocals, instruments and voices")
        sub.setObjectName("AppSubtitle")
        tbox = QVBoxLayout()
        tbox.setSpacing(0)
        tbox.addWidget(title)
        tbox.addWidget(sub)
        head.addLayout(tbox)
        head.addStretch(1)
        self.gpu_label = QLabel("Checking for GPU…")
        self.gpu_label.setObjectName("GpuLabel")
        head.addWidget(self.gpu_label, 0, Qt.AlignmentFlag.AlignVCenter)
        outer.addLayout(head)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        outer.addWidget(split, 1)

        # ---- left column: find + queue
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(12)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._search_tab(), "Search")
        self.tabs.addTab(self._links_tab(), "Links && files")
        from .project_tab import ProjectTab

        self.project_tab = ProjectTab(self)
        self.tabs.addTab(self.project_tab, "Project / list")
        lv.addWidget(self.tabs, 5)
        self.queue_box = self._queue_box()
        lv.addWidget(self.queue_box, 4)
        # the project tab has its own table; give it the room
        self.tabs.currentChanged.connect(lambda _i: self.queue_box.setVisible(self.tabs.currentWidget() is not self.project_tab))
        split.addWidget(left)

        # ---- right column: options
        split.addWidget(self._options_panel())
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([800, 440])

        # ---- bottom bar
        outer.addWidget(self._bottom_bar())
        self.setCentralWidget(root)

    def _search_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(12, 12, 12, 12)
        row = QHBoxLayout()
        self.site_combo = QComboBox()
        self.site_combo.addItem("YouTube", "youtube")
        self.site_combo.addItem("SoundCloud", "soundcloud")
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search for a song, artist, live set, podcast…")
        self.search_edit.returnPressed.connect(self.do_search)
        self.search_btn = QPushButton("Search")
        self.search_btn.setObjectName("Primary")
        self.search_btn.clicked.connect(self.do_search)
        row.addWidget(self.site_combo)
        row.addWidget(self.search_edit, 1)
        row.addWidget(self.search_btn)
        v.addLayout(row)

        self.results = QTreeWidget()
        self.results.setHeaderLabels(["", "Title", "Channel", "Length"])
        self.results.setIconSize(self.THUMB)
        self.results.setRootIsDecorated(False)
        self.results.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.results.setUniformRowHeights(True)
        hdr = self.results.header()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        hdr.resizeSection(0, self.THUMB.width() + 12)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.results.itemDoubleClicked.connect(lambda *_: self.add_selected_results())
        v.addWidget(self.results, 1)

        row = QHBoxLayout()
        self.search_status = QLabel("Double-click a result, or select several and press Add.")
        self.search_status.setObjectName("Muted")
        add = QPushButton("Add selected to queue")
        add.clicked.connect(self.add_selected_results)
        row.addWidget(self.search_status, 1)
        row.addWidget(add)
        v.addLayout(row)
        return w

    def _links_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(12, 12, 12, 12)
        self.links_edit = QPlainTextEdit()
        self.links_edit.setPlaceholderText(
            "Paste links here, one per line.\n\n"
            "YouTube, YouTube Music, SoundCloud, Bandcamp, Vimeo, TikTok, X, Twitch, Mixcloud…\n"
            "Playlists, albums and channels work too: every video in them is added."
        )
        v.addWidget(self.links_edit, 1)
        row = QHBoxLayout()
        files = QPushButton("Add files…")
        files.clicked.connect(self.add_files_dialog)
        tip = QLabel("…or drag audio/video files onto this window")
        tip.setObjectName("Muted")
        add = QPushButton("Add links to queue")
        add.setObjectName("Primary")
        add.clicked.connect(self.add_links)
        row.addWidget(files)
        row.addWidget(tip, 1)
        row.addWidget(add)
        v.addLayout(row)
        return w

    def _queue_box(self) -> QWidget:
        box = QGroupBox("Queue")
        v = QVBoxLayout(box)
        self.queue = QTreeWidget()
        self.queue.setHeaderLabels(["Title", "Status", "Progress"])
        self.queue.setRootIsDecorated(False)
        self.queue.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        hdr = self.queue.header()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        hdr.resizeSection(1, 300)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        hdr.resizeSection(2, 120)
        self.queue.itemDoubleClicked.connect(self._open_item)
        v.addWidget(self.queue, 1)
        row = QHBoxLayout()
        self.queue_count = QLabel("Nothing queued yet")
        self.queue_count.setObjectName("Muted")
        rm = QPushButton("Remove")
        rm.clicked.connect(self.remove_selected)
        clr = QPushButton("Clear finished")
        clr.clicked.connect(self.clear_finished)
        row.addWidget(self.queue_count, 1)
        row.addWidget(rm)
        row.addWidget(clr)
        v.addLayout(row)
        return box

    def _check(self, text: str, hint: str, checked: bool = False) -> QCheckBox:
        cb = QCheckBox(text)
        cb.setChecked(checked)
        cb.setToolTip(hint)
        cb.setProperty("hint", hint)
        return cb

    def _hint(self, text: str) -> QLabel:
        lab = QLabel(text)
        lab.setObjectName("Hint")
        lab.setWordWrap(True)
        return lab

    def _options_panel(self) -> QWidget:
        from ..backends import sam

        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(12)

        box = QGroupBox("What to split")
        g = QVBoxLayout(box)
        g.setSpacing(4)
        base = QCheckBox("Vocals + music (2 tracks)")
        base.setChecked(True)
        base.setEnabled(False)
        base.setObjectName("Always")
        g.addWidget(base)
        g.addWidget(self._hint("Always on: every song is split into all vocals and all music."))

        g.addWidget(self._section("Music"))
        self.cb_instruments = self._check("Instruments", "drums, bass, guitar, piano, other")
        self.cb_drums = self._check("Drum kit pieces", "kick, snare, toms, hi-hat, ride, crash")
        self.cb_winds = self._check("Woodwinds", "flute, sax, clarinet… with a dedicated model")
        for cb in (self.cb_instruments, self.cb_drums, self.cb_winds):
            g.addWidget(cb)
            g.addWidget(self._hint(cb.property("hint")))
        self.cb_drums.toggled.connect(lambda on: on and self.cb_instruments.setChecked(True))
        self.cb_instruments.toggled.connect(lambda on: (not on) and self.cb_drums.setChecked(False))

        self.more_instruments: list[str] = ["synth", "piano", "strings"]
        self.cb_more = self._check("More instruments", "synth, piano, organ, strings, brass, sax… (41 to choose from)")
        self.more_btn = QPushButton("Choose…")
        self.more_btn.clicked.connect(self.choose_instruments)
        row = QHBoxLayout()
        row.addWidget(self.cb_more)
        row.addStretch(1)
        row.addWidget(self.more_btn)
        g.addLayout(row)
        self.more_hint = self._hint("")
        g.addWidget(self.more_hint)
        self.cb_more.toggled.connect(lambda on: on and not self.more_instruments and self.choose_instruments())

        self.cb_extra = self._check("Describe a sound", "any instrument in words, via SAM-Audio")
        self.extra_edit = QLineEdit()
        self.extra_edit.setPlaceholderText("e.g. tabla, steel drums")
        if sam.available():
            row = QHBoxLayout()
            row.addWidget(self.cb_extra)
            row.addWidget(self.extra_edit, 1)
            g.addLayout(row)
            g.addWidget(self._hint("Uses SAM-Audio: describe any sound in a few words."))
        else:  # not in this build: keep the widgets but don't show them
            self.cb_extra.setEnabled(False)
            self.cb_extra.setToolTip("SAM-Audio is not installed in this build")

        g.addWidget(self._section("Voices"))
        self.cb_lead = self._check("Lead vs backing vocals", "main singer on one track, harmonies/choir on another")
        self.cb_gender = self._check("Male vs female voices", "useful for duets and mixed choirs")
        self.cb_speakers = self._check("Two overlapping voices", "pulls apart two people singing or talking at once")
        self.cb_dereverb = self._check("Clean vocal (remove reverb)", "an extra dry copy of the vocals")
        for cb in (self.cb_lead, self.cb_gender, self.cb_speakers, self.cb_dereverb):
            g.addWidget(cb)
            g.addWidget(self._hint(cb.property("hint")))
        try:
            import clearvoice  # noqa: F401
        except ImportError:
            self.cb_speakers.setEnabled(False)
            self.cb_speakers.setToolTip("ClearerVoice is not installed in this build")
        g.addStretch(1)
        v.addWidget(box, 1)

        out = QGroupBox("Output")
        grid = QGridLayout(out)
        grid.setColumnStretch(1, 1)
        self.quality = QComboBox()
        self.quality.addItem("Balanced — best single models (recommended)", "balanced")
        self.quality.addItem("Best — model ensembles, ~2-3× slower", "best")
        self.quality.addItem("Fast — lighter models", "fast")
        self.fmt = QComboBox()
        for label, val in (("FLAC (lossless)", "flac"), ("WAV", "wav"), ("MP3 320k", "mp3"), ("M4A / AAC", "m4a"), ("Opus", "opus")):
            self.fmt.addItem(label, val)
        self.out_edit = QLineEdit()
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse_output)
        opn = QPushButton("Open")
        opn.clicked.connect(lambda: self._open_path(Path(self.out_edit.text())))
        grid.addWidget(QLabel("Quality"), 0, 0)
        grid.addWidget(self.quality, 0, 1, 1, 3)
        grid.addWidget(QLabel("Format"), 1, 0)
        grid.addWidget(self.fmt, 1, 1, 1, 3)
        grid.addWidget(QLabel("Save to"), 2, 0)
        grid.addWidget(self.out_edit, 2, 1)
        grid.addWidget(browse, 2, 2)
        grid.addWidget(opn, 2, 3)
        v.addWidget(out)
        return w

    def _section(self, text: str) -> QLabel:
        lab = QLabel(text.upper())
        lab.setObjectName("Section")
        return lab

    def _bottom_bar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("BottomBar")
        v = QVBoxLayout(bar)
        v.setContentsMargins(14, 10, 14, 10)
        row = QHBoxLayout()
        self.start_btn = QPushButton("▶  Start")
        self.start_btn.setObjectName("Start")
        self.start_btn.clicked.connect(self.start)
        self.stop_btn = QPushButton("■  Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        self.overall = QProgressBar()
        self.overall.setRange(0, 1000)
        self.overall.setTextVisible(False)
        self.status = QLabel("Add something to the queue, then press Start.")
        self.status.setObjectName("Status")
        self.log_toggle = QPushButton("Show details")
        self.log_toggle.setCheckable(True)
        self.log_toggle.toggled.connect(self._toggle_log)
        col = QVBoxLayout()
        col.setSpacing(6)
        col.addWidget(self.status)
        col.addWidget(self.overall)
        row.addWidget(self.start_btn)
        row.addWidget(self.stop_btn)
        row.addSpacing(10)
        row.addLayout(col, 1)
        row.addSpacing(10)
        row.addWidget(self.log_toggle)
        v.addLayout(row)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        self.log_view.setFixedHeight(150)
        self.log_view.hide()
        v.addWidget(self.log_view)
        return bar

    # ------------------------------------------------------------------ settings
    def _load_settings(self):
        s = self.settings
        self.out_edit.setText(s.value("output", str(default_output_dir())))
        for combo, key in ((self.quality, "quality"), (self.fmt, "format")):
            i = combo.findData(s.value(key, combo.itemData(0)))
            combo.setCurrentIndex(max(0, i))
        self.extra_edit.setText(s.value("extra", ""))
        saved = s.value("more_instruments", None)
        if saved is not None:
            self.more_instruments = [x for x in str(saved).split(",") if x]
        self._refresh_more_hint()
        # Default is just vocals + music; remember what the user ticked last time.
        for name in ("instruments", "drums", "winds", "more", "lead", "gender", "speakers", "dereverb", "extra"):
            cb = getattr(self, f"cb_{name}")
            if cb.isEnabled():
                cb.setChecked(s.value(f"cb_{name}", False, type=bool))

    def _save_settings(self):
        s = self.settings
        s.setValue("output", self.out_edit.text())
        s.setValue("quality", self.quality.currentData())
        s.setValue("format", self.fmt.currentData())
        s.setValue("extra", self.extra_edit.text())
        s.setValue("more_instruments", ",".join(self.more_instruments))
        for name in ("instruments", "drums", "winds", "more", "lead", "gender", "speakers", "dereverb", "extra"):
            s.setValue(f"cb_{name}", getattr(self, f"cb_{name}").isChecked())

    def closeEvent(self, e):
        if self.worker and self.worker.isRunning():
            if QMessageBox.question(self, "Quit?", "A job is running. Stop it and quit?") != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
            self.worker.cancel.set()
            self.worker.wait(3000)
        self._save_settings()
        super().closeEvent(e)

    # ------------------------------------------------------------------ logging
    def _wire_logging(self):
        self.log_bridge = LogBridge()
        self.log_bridge.message.connect(self.log_view.appendPlainText)
        root = logging.getLogger()
        root.addHandler(self.log_bridge)
        root.setLevel(logging.INFO)
        for noisy in ("audio_separator", "urllib3", "httpx", "huggingface_hub", "numba", "matplotlib"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    def _toggle_log(self, on: bool):
        self.log_view.setVisible(on)
        self.log_toggle.setText("Hide details" if on else "Show details")

    def _on_gpu(self, text: str, ok: bool):
        self.gpu_label.setText(("●  " if ok else "▲  ") + text)
        self.gpu_label.setProperty("ok", ok)
        self.gpu_label.style().unpolish(self.gpu_label)
        self.gpu_label.style().polish(self.gpu_label)

    def _keep(self, t: QThread) -> QThread:
        self._threads.append(t)
        t.finished.connect(lambda: self._threads.remove(t) if t in self._threads else None)
        return t

    # ------------------------------------------------------------------ search
    def do_search(self):
        q = self.search_edit.text().strip()
        if not q:
            return
        from ..download import is_url

        if is_url(q):  # someone pasted a link into the search box: just queue it
            self.links_edit.setPlainText(q)
            self.add_links()
            self.search_edit.clear()
            return
        self.search_btn.setEnabled(False)
        self.search_status.setText(f"Searching {self.site_combo.currentText()} for “{q}”…")
        self.results.clear()
        w = SearchWorker(q, self.site_combo.currentData())
        w.results.connect(self._show_results)
        w.failed.connect(lambda msg: self.search_status.setText(f"Search failed: {msg}"))
        w.finished.connect(lambda: self.search_btn.setEnabled(True))
        self._keep(w).start()

    def _show_results(self, results: list):
        self.results.clear()
        placeholder = QPixmap(self.THUMB)
        placeholder.fill(Qt.GlobalColor.transparent)
        for r in results:
            it = QTreeWidgetItem(["", r["title"], r["channel"], "LIVE" if r.get("live") else fmt_duration(r["duration"])])
            it.setData(0, Qt.ItemDataRole.UserRole, r)
            it.setIcon(0, QIcon(placeholder))
            it.setSizeHint(0, QSize(self.THUMB.width(), self.THUMB.height() + 8))
            it.setToolTip(1, r["title"])
            self.results.addTopLevelItem(it)
            if r.get("thumbnail"):
                self._load_thumb(it, r["thumbnail"])
        n = len(results)
        self.search_status.setText(f"{n} result{'s' if n != 1 else ''}. Double-click to add, or select several and press Add.")

    def _load_thumb(self, item: QTreeWidgetItem, url: str):
        reply = self.net.get(QNetworkRequest(QUrl(url)))

        def done():
            if reply.error() == QNetworkReply.NetworkError.NoError:
                pm = QPixmap()
                if pm.loadFromData(reply.readAll()):
                    pm = pm.scaled(self.THUMB, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                                   Qt.TransformationMode.SmoothTransformation)
                    pm = pm.copy((pm.width() - self.THUMB.width()) // 2, (pm.height() - self.THUMB.height()) // 2,
                                 self.THUMB.width(), self.THUMB.height())
                    try:
                        item.setIcon(0, QIcon(pm))
                    except RuntimeError:
                        pass
            reply.deleteLater()

        reply.finished.connect(done)

    def add_selected_results(self):
        sel = self.results.selectedItems()
        for it in sel:
            r = it.data(0, Qt.ItemDataRole.UserRole)
            self.add_to_queue(r["url"], r["title"], r.get("duration"))
        if sel:
            self.status.setText(f"Added {len(sel)} to the queue.")

    # ------------------------------------------------------------------ adding
    def add_links(self):
        lines = [ln.strip() for ln in self.links_edit.toPlainText().splitlines() if ln.strip()]
        if not lines:
            return
        self.links_edit.clear()
        self.status.setText(f"Reading {len(lines)} link(s)…")
        w = ResolveWorker(lines)
        w.resolved.connect(self._on_resolved)
        w.failed.connect(lambda src, why: self._add_failed(src, why))
        self._keep(w).start()

    def _on_resolved(self, entries: list):
        for src, title, dur in entries:
            self.add_to_queue(src, title, dur)
        self.status.setText(f"Added {len(entries)} item(s) to the queue.")

    def _add_failed(self, src: str, why: str):
        uid = self.add_to_queue(src, src, None)
        self._update(uid, f"Can't use this link: {why}", 0.0, "failed")

    def add_files_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add audio or video files", str(Path.home()),
            "Media (*.mp3 *.wav *.flac *.m4a *.aac *.ogg *.opus *.wma *.aif *.aiff *.mp4 *.mkv *.webm *.mov *.avi);;All files (*)",
        )
        for p in paths:
            self.add_to_queue(p, Path(p).stem, None)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() or e.mimeData().hasText():
            e.acceptProposedAction()

    def dropEvent(self, e):
        md = e.mimeData()
        links = []
        for u in md.urls():
            if u.isLocalFile():
                p = Path(u.toLocalFile())
                if self._maybe_project(p):
                    continue
                if p.is_dir():
                    from ..download import expand_inputs

                    for f in expand_inputs([str(p)]):
                        self.add_to_queue(f, Path(f).stem, None)
                else:
                    self.add_to_queue(str(p), p.stem, None)
            else:
                links.append(u.toString())
        if not md.urls() and md.hasText():
            links += [ln for ln in md.text().splitlines() if ln.strip()]
        if links:
            self.links_edit.setPlainText("\n".join(links))
            self.add_links()

    def _maybe_project(self, p: Path) -> bool:
        """A dropped Mixcraft project / file-name list / saved list opens in the Project tab."""
        from .project_tab import PROJECT_EXTS

        if not p.is_file() or p.suffix.lower() not in PROJECT_EXTS:
            return False
        if p.suffix.lower() == ".txt":  # a .txt of links goes to the queue; one of file names is a list
            from .. import project as pj

            try:
                if not pj.load(p).sources:
                    return False
            except Exception:  # noqa: BLE001
                return False
        self.tabs.setCurrentWidget(self.project_tab)
        return self.project_tab.load(p)

    def add_to_queue(self, source: str, title: str, duration) -> int:
        uid = self._next_uid
        self._next_uid += 1
        item = QueueItem(uid=uid, source=source, title=title or source, duration=duration)
        self.items[uid] = item
        dur = f"  ·  {fmt_duration(duration)}" if duration else ""
        row = QTreeWidgetItem([item.title + dur, item.status, ""])
        row.setData(0, Qt.ItemDataRole.UserRole, uid)
        row.setToolTip(0, source)
        self.queue.addTopLevelItem(row)
        self.queue.setItemWidget(row, 2, ProgressCell())
        self.rows[uid] = row
        if self.worker and self.worker.isRunning():
            self.worker.enqueue(item)
        self._refresh_counts()
        return uid

    def remove_selected(self):
        for row in self.queue.selectedItems():
            uid = row.data(0, Qt.ItemDataRole.UserRole)
            if self.items[uid].state == "running":
                continue
            self.queue.takeTopLevelItem(self.queue.indexOfTopLevelItem(row))
            self.items.pop(uid, None)
            self.rows.pop(uid, None)
        self._refresh_counts()

    def clear_finished(self):
        for uid, it in list(self.items.items()):
            if it.state in ("done", "failed", "cancelled"):
                row = self.rows.pop(uid)
                self.queue.takeTopLevelItem(self.queue.indexOfTopLevelItem(row))
                self.items.pop(uid)
        self._refresh_counts()

    def _refresh_counts(self):
        states = [i.state for i in self.items.values()]
        if not states:
            self.queue_count.setText("Nothing queued yet")
            return
        parts = []
        for st, label in (("queued", "waiting"), ("running", "working"), ("done", "done"), ("failed", "failed")):
            n = states.count(st)
            if n:
                parts.append(f"{n} {label}")
        self.queue_count.setText(" · ".join(parts))

    def choose_instruments(self):
        dlg = InstrumentPicker(self, self.more_instruments)
        if dlg.exec():
            self.more_instruments = dlg.selected()
            self.cb_more.setChecked(bool(self.more_instruments))
        elif not self.more_instruments:
            self.cb_more.setChecked(False)
        self._refresh_more_hint()

    def _refresh_more_hint(self):
        from ..models import MEGA53_STEMS

        names = [MEGA53_STEMS.get(k, k) for k in self.more_instruments]
        if not names:
            self.more_hint.setText("None chosen yet — click Choose…")
        elif len(names) <= 5:
            self.more_hint.setText(", ".join(names))
        else:
            self.more_hint.setText(", ".join(names[:5]) + f" +{len(names) - 5} more")

    # ------------------------------------------------------------------ run
    def current_options(self):
        from ..pipeline import Options

        extra = [x.strip() for x in self.extra_edit.text().split(",") if x.strip()] if self.cb_extra.isChecked() else []
        inst = self.cb_instruments.isChecked() or self.cb_drums.isChecked()
        return Options(
            quality=self.quality.currentData(),
            instruments=inst,
            drum_kit=self.cb_drums.isChecked(),
            woodwinds=self.cb_winds.isChecked(),
            instruments_by_name=list(self.more_instruments) if self.cb_more.isChecked() else [],
            extra=extra,
            extra_source="other" if inst else "instrumental",
            lead_backing=self.cb_lead.isChecked(),
            gender=self.cb_gender.isChecked(),
            speakers=self.cb_speakers.isChecked(),
            dereverb=self.cb_dereverb.isChecked(),
            output_format=self.fmt.currentData(),
        )

    def start(self):
        waiting = [i for i in self.items.values() if i.state in ("queued", "cancelled")]
        if self.tabs.currentWidget() is self.project_tab or (not waiting and self.project_tab.plist):
            self.project_tab.make_files()
            return
        if not waiting:
            self.status.setText("The queue is empty: search for something or paste a link first.")
            return
        self._save_settings()
        out = Path(self.out_edit.text()).expanduser()
        self.worker = JobWorker(self.current_options(), out, self._pipeline_cache)
        for it in waiting:
            self.worker.enqueue(it)
            self._update(it.uid, "Waiting", 0.0, "queued")
        self.worker.item_update.connect(self._update)
        self.worker.item_done.connect(self._on_item_done)
        self.worker.finished_all.connect(self._on_finished)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._set_options_enabled(False)
        self.status.setText("Starting… (the first run downloads the AI models, which can take a few minutes)")
        self.worker.start()

    def stop(self):
        pw = self.project_tab.worker
        if pw is not None and pw.isRunning():
            pw.cancel.set()
            self.status.setText("Stopping after the current step…")
            self.stop_btn.setEnabled(False)
        if self.worker:
            self.worker.cancel.set()
            self.status.setText("Stopping after the current step…")
            self.stop_btn.setEnabled(False)

    def _set_options_enabled(self, on: bool):
        for w in (self.quality, self.fmt, self.out_edit, self.more_btn):
            w.setEnabled(on)
        for name in ("instruments", "drums", "winds", "more", "lead", "gender", "speakers", "dereverb", "extra"):
            cb = getattr(self, f"cb_{name}")
            if cb.toolTip() and "not installed" in cb.toolTip():
                continue
            cb.setEnabled(on)

    def _update(self, uid: int, text: str, frac: float, state: str):
        item = self.items.get(uid)
        row = self.rows.get(uid)
        if item is None or row is None:
            return
        item.status, item.progress, item.state = text, frac, state
        row.setText(1, text)
        row.setToolTip(1, text)
        bar = self.queue.itemWidget(row, 2)
        if bar:
            bar.setValue(int(frac * 1000))
            bar.setProperty("state", state)
            bar.style().unpolish(bar)
            bar.style().polish(bar)
        if state == "running":
            self.status.setText(f"{item.title}: {text}")
        self._refresh_counts()
        self._update_overall()

    def _update_overall(self):
        todo = [i for i in self.items.values() if i.state in ("queued", "running", "done", "failed")]
        if not todo:
            self.overall.setValue(0)
            return
        frac = sum(1.0 if i.state in ("done", "failed") else i.progress for i in todo) / len(todo)
        self.overall.setValue(int(frac * 1000))

    def _on_item_done(self, uid: int, out_dir: str):
        if uid in self.items:
            self.items[uid].out_dir = Path(out_dir)
            self.rows[uid].setToolTip(1, f"Double-click to open {out_dir}")

    def _on_finished(self):
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self._set_options_enabled(True)
        done = sum(i.state == "done" for i in self.items.values())
        failed = sum(i.state == "failed" for i in self.items.values())
        self.status.setText(f"Finished: {done} done, {failed} failed. Double-click a song in the queue to open its folder.")

    # ------------------------------------------------------------------ misc
    def browse_output(self):
        d = QFileDialog.getExistingDirectory(self, "Save split tracks to", self.out_edit.text())
        if d:
            self.out_edit.setText(d)

    def _open_item(self, row: QTreeWidgetItem, _col: int):
        item = self.items.get(row.data(0, Qt.ItemDataRole.UserRole))
        if item and item.out_dir:
            self._open_path(item.out_dir)

    @staticmethod
    def _open_path(p: Path):
        p.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))


# =============================================================================== entry point
def _fix_frozen_streams():
    """Windowed PyInstaller apps have no stdout/stderr; tqdm & friends crash without them."""
    log_dir = app_data_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    if sys.stdout is None or sys.stderr is None:
        f = open(log_dir / "ytsplit.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        sys.stdout = sys.stdout or f
        sys.stderr = sys.stderr or f


def _add_bundled_tools_to_path():
    roots = []
    if getattr(sys, "frozen", False):
        roots += [Path(sys.executable).parent, Path(getattr(sys, "_MEIPASS", ""))]
    for r in roots:
        for d in (r, r / "bin"):
            if d.is_dir():
                os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")


def main() -> int:
    import multiprocessing

    multiprocessing.freeze_support()
    _fix_frozen_streams()
    _add_bundled_tools_to_path()
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLESHEET)
    icon = Path(__file__).parent / "assets" / "icon.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    f = QFont()
    f.setPointSize(10)
    app.setFont(f)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
