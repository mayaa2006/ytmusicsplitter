"""Dark theme for the ytsplit window."""

BG = "#14161b"
PANEL = "#1c1f26"
PANEL_2 = "#232731"
BORDER = "#2e3340"
TEXT = "#e7e9ee"
MUTED = "#8e95a6"
ACCENT = "#7c5cff"
ACCENT_HOVER = "#8f74ff"
GOOD = "#3ecf8e"
BAD = "#ff6b6b"
WARN = "#f5b74f"

STYLESHEET = f"""
QWidget {{ background: {BG}; color: {TEXT}; font-size: 10pt; }}
QToolTip {{ background: {PANEL_2}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px; }}

#AppTitle {{ font-size: 20pt; font-weight: 700; letter-spacing: 0.5px; }}
#AppSubtitle, #Muted {{ color: {MUTED}; }}
#Hint {{ color: {MUTED}; font-size: 9pt; margin-left: 26px; margin-bottom: 4px; }}
#Section {{ color: {ACCENT_HOVER}; font-size: 8.5pt; font-weight: 700; letter-spacing: 1.2px;
            margin-top: 10px; margin-bottom: 2px; }}
#GpuLabel {{ color: {WARN}; padding: 6px 12px; border: 1px solid {BORDER}; border-radius: 14px; background: {PANEL}; }}
#GpuLabel[ok="true"] {{ color: {GOOD}; }}
#Status {{ color: {TEXT}; }}

QGroupBox {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 10px; margin-top: 14px;
             padding: 14px 12px 10px 12px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 4px; color: {TEXT}; background: transparent; }}
QGroupBox QWidget {{ background: transparent; }}

QTabWidget::pane {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 10px; top: -1px; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 8px 18px; margin-right: 4px;
                border: 1px solid transparent; border-top-left-radius: 8px; border-top-right-radius: 8px; }}
QTabBar::tab:selected {{ background: {PANEL}; color: {TEXT}; border-color: {BORDER}; border-bottom-color: {PANEL}; }}
QTabBar::tab:hover:!selected {{ color: {TEXT}; }}
QTabWidget QWidget {{ background: {PANEL}; }}

QLineEdit, QPlainTextEdit, QComboBox {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 7px;
    padding: 6px 9px; selection-background-color: {ACCENT}; }}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QLineEdit:disabled, QComboBox:disabled {{ color: {MUTED}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {PANEL_2}; border: 1px solid {BORDER}; selection-background-color: {ACCENT}; }}

QPushButton {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 7px; padding: 7px 14px; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: {BORDER}; }}
QPushButton:disabled {{ color: {MUTED}; border-color: {PANEL_2}; }}
QPushButton:checked {{ border-color: {ACCENT}; }}
QPushButton#Primary {{ background: {ACCENT}; border-color: {ACCENT}; color: white; font-weight: 600; }}
QPushButton#Primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#Start {{ background: {ACCENT}; border-color: {ACCENT}; color: white; font-weight: 700;
                     font-size: 11pt; padding: 9px 26px; }}
QPushButton#Start:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#Start:disabled {{ background: {PANEL_2}; color: {MUTED}; border-color: {BORDER}; }}

QCheckBox {{ spacing: 9px; padding: 3px 0; font-weight: 500; }}
QCheckBox::indicator {{ width: 17px; height: 17px; border-radius: 5px; border: 1px solid {BORDER}; background: {PANEL_2}; }}
QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT};
    image: url(none); }}
QCheckBox#Always::indicator:checked {{ background: {GOOD}; border-color: {GOOD}; }}
QCheckBox#Always {{ color: {TEXT}; }}
QCheckBox:disabled {{ color: {MUTED}; }}

QTreeWidget {{ background: {PANEL_2}; alternate-background-color: {PANEL}; border: 1px solid {BORDER};
               border-radius: 8px; padding: 2px; outline: 0; }}
QTreeWidget::item {{ padding: 4px 2px; border: none; }}
QTreeWidget::item:selected {{ background: #2f2a55; color: {TEXT}; }}
QTreeWidget::item:hover:!selected {{ background: #262a35; }}
QHeaderView::section {{ background: {PANEL}; color: {MUTED}; border: none; border-bottom: 1px solid {BORDER};
                        padding: 6px 6px; font-weight: 600; }}

QProgressBar {{ background: {PANEL_2}; border: none; border-radius: 4px; height: 8px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QProgressBar[state="done"]::chunk {{ background: {GOOD}; }}
QProgressBar[state="failed"]::chunk {{ background: {BAD}; }}

#BottomBar {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 10px; }}
#BottomBar QLabel, #BottomBar QProgressBar {{ background: transparent; }}
#BottomBar QProgressBar {{ background: {PANEL_2}; }}
#BottomBar QPlainTextEdit {{ background: {BG}; font-family: Consolas, "DejaVu Sans Mono", monospace; font-size: 9pt; }}

QSplitter::handle {{ background: transparent; width: 12px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar:horizontal {{ height: 0; }}
"""
