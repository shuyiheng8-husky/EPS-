"""通用界面组件：时间轴、配色、主题、后台任务。"""
import datetime as _dt
import json
import math
import os
import sys
import traceback
import weakref

import numpy as np
import pyqtgraph as pg
from PyQt5 import QtCore, QtGui, QtWidgets

# 浅蓝白：白底、水色页面、水蓝强调。三分量用三档能分开的蓝（湖蓝 / 青 / periwinkle）。
COLORS = {"Z": "#1F78C8", "N": "#2BB8D6", "E": "#6B8CDE"}
ACCENT = "#3D9AE3"
BG = "#E7F5FC"
PANEL = "#FFFFFF"
PLOT_BG = "#FFFFFF"
FG = "#1A4E78"
MUTED = "#6E97B5"
AXIS = "#5B93B8"
GRID_ALPHA = 0.28

pg.setConfigOptions(antialias=True, background=PLOT_BG, foreground=FG, useOpenGL=False)

QSS = f"""
* {{ font-family: "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI"; font-size: 10pt; color: {FG}; }}
QMainWindow, QWidget#central {{ background: {BG}; }}
QWidget {{ background: transparent; }}
QDialog, QMessageBox {{ background: {PANEL}; }}
QFrame#sidebar {{ background: {PANEL}; border-right: 1px solid #D3ECF8; }}
QFrame#masthead {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #F7FCFF, stop:0.42 #D9F2FC, stop:1 #B7E6F8);
    border: none; border-bottom: 2px solid #7EC8F0; }}
QFrame#masthead QLabel#appTitle {{ color: #1A6FBE; font-size: 16pt; font-weight: 600; background: transparent; }}
QFrame#masthead QLabel#appSub {{ color: #4E92C0; font-size: 9pt; background: transparent; }}
QLabel#appTitle {{ font-size: 16pt; font-weight: 600; color: #1A6FBE; }}
QLabel#appSub {{ color: {MUTED}; font-size: 9pt; }}
QLabel#sectionTitle {{ font-weight: 600; color: #1A6FBE; font-size: 10.5pt; padding-top: 6px; }}
QLabel#hint {{ color: {MUTED}; font-size: 9pt; }}
QGroupBox {{ border: 1px solid #D3ECF8; border-radius: 10px; margin-top: 14px; padding: 10px 8px 8px 8px;
             background: #FFFFFF; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 6px; color: #1A6FBE; font-weight: 600; background: #FFFFFF; }}
QPushButton {{ background: #FFFFFF; border: 1px solid #B7DDF3; border-radius: 8px; padding: 6px 12px; color: #1F6FB2; }}
QPushButton:hover {{ background: #F3FAFE; border-color: {ACCENT}; }}
QPushButton:pressed {{ background: #E3F4FC; }}
QPushButton:disabled {{ color: #A9C6D8; }}
QPushButton#primary {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #6EC4F2, stop:1 #2F8FD4);
    border: none; border-radius: 8px; color: #FFFFFF; font-weight: 600; padding: 8px 12px; }}
QPushButton#primary:hover {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #8ED3F7, stop:1 #45A4E4); }}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{ background: #FFFFFF; border: 1px solid #C5E4F6; border-radius: 7px;
    padding: 3px 6px; min-height: 20px; selection-background-color: #D4EFFB; selection-color: {FG}; }}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {ACCENT}; }}
QComboBox QAbstractItemView {{ background: #FFFFFF; border: 1px solid #C5E4F6; selection-background-color: #E5F6FD;
    selection-color: {FG}; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border-radius: 4px; border: 1px solid #9FCFEA; background: #FFFFFF; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QTabWidget::pane {{ border: none; background: {BG}; border-top: 1px solid #D3ECF8; }}
QTabBar {{ background: {BG}; }}
QTabBar::tab {{ background: transparent; padding: 10px 20px; margin-right: 2px; color: {MUTED};
    border-bottom: 2px solid transparent; font-size: 10.5pt; }}
QTabBar::tab:selected {{ color: #1A6FBE; font-weight: 600; border-bottom: 2px solid {ACCENT}; background: transparent; }}
QTabBar::tab:hover {{ color: #1F6FB2; }}
QTableWidget {{ background: #FFFFFF; alternate-background-color: #F5FBFE; gridline-color: #E3F2FA; border: 1px solid #D3ECF8;
    border-radius: 8px; selection-background-color: #D4EFFB; selection-color: {FG}; }}
QHeaderView::section {{ background: #E8F6FD; color: #1A6FBE; padding: 6px; border: none; border-bottom: 1px solid #D3ECF8;
    border-right: 1px solid #E3F2FA; font-weight: 600; }}
QTextBrowser {{ background: #FFFFFF; border: 1px solid #D3ECF8; border-radius: 10px; padding: 12px; color: {FG}; }}
QListWidget {{ background: #F7FCFF; border: 1px solid #D3ECF8; border-radius: 8px; font-size: 9pt; color: {FG}; }}
QScrollArea {{ border: none; background: {PANEL}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: #B7DDF0; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QStatusBar {{ background: #F7FCFF; color: {MUTED}; border-top: 1px solid #D3ECF8; }}
QProgressBar {{ background: #E3F4FC; border: none; border-radius: 3px; max-height: 8px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QFrame#card {{ background: #FFFFFF; border: 1px solid #D3ECF8; border-radius: 12px; }}
QLabel#cardTitle {{ color: {MUTED}; font-size: 8.5pt; background: transparent; }}
QLabel#cardValue {{ color: #1A6FBE; font-size: 15pt; font-weight: 600; background: transparent; }}
QLabel#cardSub {{ color: {MUTED}; font-size: 8.5pt; background: transparent; }}
QFrame#dropZone {{ border: 1.5px dashed #9FCFEA; border-radius: 16px; background: #F7FCFF; }}
QMenuBar {{ background: #F7FCFF; border-bottom: 1px solid #D3ECF8; color: {FG}; }}
QMenuBar::item:selected {{ background: #E3F4FC; }}
QMenu {{ background: #FFFFFF; border: 1px solid #C5E4F6; }}
QMenu::item:selected {{ background: {ACCENT}; color: #FFFFFF; }}
QToolTip {{ background: #F7FCFF; color: {FG}; border: 1px solid #C5E4F6; padding: 4px; }}
QSplitter::handle {{ background: #D3ECF8; }}
QDockWidget {{ color: #1A4E78; font-weight: 600; titlebar-close-icon: none; }}
QDockWidget::title {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #F7FCFF, stop:1 #D7F0FC);
    text-align: left; padding-left: 10px; padding-top: 5px; padding-bottom: 5px;
    border: 1px solid #C5E4F6; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 2px 8px; color: #1A6FBE; }}
QToolButton:hover {{ background: #E3F4FC; border-color: #B7DDF3; }}
"""


class TimeAxis(pg.AxisItem):
    """x 轴使用相对秒，按北京时间 / UTC / 相对秒格式化刻度，并按整点时钟对齐。"""
    t0 = 0.0          # x=0 对应的 UTC epoch 秒
    mode = "beijing"  # beijing / utc / rel
    _instances = []
    STEPS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600,
             7200, 10800, 21600, 43200, 86400, 172800, 604800]

    def __init__(self, **kw):
        super().__init__("bottom", **kw)
        self.t0 = None
        TimeAxis._instances.append(weakref.ref(self))

    @classmethod
    def refresh_all(cls):
        alive = []
        for r in cls._instances:
            a = r()
            if a is not None:
                a.picture = None
                a.update()
                a.setLabel(cls.label_text())
                alive.append(r)
        cls._instances = alive

    @classmethod
    def label_text(cls):
        return {"beijing": "北京时间", "utc": "UTC 时间", "rel": "相对时间 (s)"}[cls.mode]

    def offset(self):
        t0 = TimeAxis.t0 if self.t0 is None else self.t0
        return {"beijing": t0 + 8 * 3600, "utc": t0, "rel": 0.0}[self.mode]

    def tickValues(self, minVal, maxVal, size):
        span = maxVal - minVal
        if span <= 0 or not np.isfinite(span):
            return []
        target = span / max(2.0, size / 115.0)
        major = next((s for s in self.STEPS if s >= target), self.STEPS[-1])
        i = self.STEPS.index(major)
        minor = self.STEPS[max(0, i - 2)] if major > 0.01 else major
        off = self.offset()

        def gen(step):
            first = math.ceil((minVal + off) / step) * step - off
            n = int((maxVal - first) / step) + 1
            if n > 2000 or n < 0:
                return []
            return [first + k * step for k in range(n)]

        return [(major, gen(major)), (minor, gen(minor))]

    def tickStrings(self, values, scale, spacing):
        if self.mode == "rel":
            return [f"{v:.0f}" if spacing >= 1 else f"{v:.2f}" for v in values]
        off = self.offset()
        out = []
        for v in values:
            try:
                d = _dt.datetime(1970, 1, 1) + _dt.timedelta(seconds=off + v)
            except (OverflowError, ValueError):
                out.append("")
                continue
            if spacing >= 86400:
                out.append(d.strftime("%m-%d"))
            elif spacing >= 1:
                out.append(d.strftime("%H:%M:%S"))
            else:
                out.append(d.strftime("%H:%M:%S.%f")[:-4])
        return out


def fmt_rel(t):
    """相对秒 -> 当前时间模式字符串"""
    if TimeAxis.mode == "rel":
        return f"{t:.2f} s"
    t0 = TimeAxis.t0
    off = {"beijing": t0 + 8 * 3600, "utc": t0, "rel": 0.0}[TimeAxis.mode]
    d = _dt.datetime(1970, 1, 1) + _dt.timedelta(seconds=off + t)
    return d.strftime("%Y-%m-%d %H:%M:%S.%f")[:-4]


_LABEL = {"color": AXIS, "font-size": "9pt"}


def style_plot(p, ylabel=None, xlabel=None, grid=True):
    p.showGrid(x=grid, y=grid, alpha=GRID_ALPHA)
    p.getViewBox().setBackgroundColor(PLOT_BG)
    font = QtGui.QFont("Microsoft YaHei UI", 8)
    for ax in ("left", "bottom"):
        a = p.getAxis(ax)
        a.setTickFont(font)
        a.setPen(pg.mkPen(AXIS, width=1))
        a.setTextPen(pg.mkPen(FG))
        a.enableAutoSIPrefix(False)
    p.getAxis("left").setWidth(68)
    if ylabel:
        p.setLabel("left", ylabel, **_LABEL)
    if xlabel:
        p.setLabel("bottom", xlabel, **_LABEL)
    vb = p.getViewBox()
    vb.setMenuEnabled(True)
    vb.disableAutoRange()
    return p


def time_plot(layout, row, col=0, ylabel=None, **kw):
    ax = TimeAxis()
    p = layout.addPlot(row=row, col=col, axisItems={"bottom": ax}, **kw)
    style_plot(p, ylabel)
    p.setLabel("bottom", TimeAxis.label_text(), **_LABEL)
    return p


def add_title(p, text, color=FG):
    p.setTitle(f"<span style='color:{color};font-size:10.5pt;font-weight:600'>{text}</span>")


# ---------------------------------------------------------------------------
class _Sig(QtCore.QObject):
    done = QtCore.pyqtSignal(object)
    fail = QtCore.pyqtSignal(str)
    progress = QtCore.pyqtSignal(str)


class Task(QtCore.QRunnable):
    listener = None

    def __init__(self, fn, *a, **k):
        super().__init__()
        self.fn, self.a, self.k = fn, a, k
        self.sig = _Sig()
        self.setAutoDelete(False)
        if Task.listener is not None:
            self.sig.progress.connect(Task.listener)

    def run(self):
        from . import archive
        prev = archive.bind_progress(self.sig.progress.emit)
        try:
            r = self.fn(*self.a, **self.k)
        except Exception as e:  # noqa: BLE001
            msg = str(e) if isinstance(e, ValueError) else traceback.format_exc()
            self.sig.fail.emit(msg)
            return
        finally:
            archive.bind_progress(prev)
        self.sig.done.emit(r)


# ---------------------------------------------------------------------------
def dspin(val, lo, hi, step=0.1, dec=2, suffix="", tip=None, width=None):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    if suffix:
        s.setSuffix(" " + suffix)
    if tip:
        s.setToolTip(tip)
    if width:
        s.setFixedWidth(width)
    s.setKeyboardTracking(False)
    return s


def ispin(val, lo, hi, suffix="", tip=None, width=None):
    s = QtWidgets.QSpinBox()
    s.setRange(lo, hi)
    s.setValue(val)
    if suffix:
        s.setSuffix(" " + suffix)
    if tip:
        s.setToolTip(tip)
    if width:
        s.setFixedWidth(width)
    s.setKeyboardTracking(False)
    return s


def combo(items, tip=None, current=0):
    c = QtWidgets.QComboBox()
    for it in items:
        if isinstance(it, tuple):
            c.addItem(it[0], it[1])
        else:
            c.addItem(it, it)
    c.setCurrentIndex(current)
    if tip:
        c.setToolTip(tip)
    return c


def labeled(text, w, tip=None):
    box = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(4)
    lb = QtWidgets.QLabel(text)
    lb.setObjectName("hint")
    if tip:
        lb.setToolTip(tip)
        w.setToolTip(tip)
    lay.addWidget(lb)
    lay.addWidget(w)
    return box


class Card(QtWidgets.QFrame):
    def __init__(self, title, value="—", sub=""):
        super().__init__()
        self.setObjectName("card")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(2)
        self.t = QtWidgets.QLabel(title)
        self.t.setObjectName("cardTitle")
        self.v = QtWidgets.QLabel(value)
        self.v.setObjectName("cardValue")
        self.s = QtWidgets.QLabel(sub)
        self.s.setObjectName("cardSub")
        self.s.setWordWrap(True)
        for w in (self.t, self.v, self.s):
            lay.addWidget(w)
        self.setMinimumHeight(86)

    def set(self, value, sub="", color=None):
        self.v.setText(value)
        self.s.setText(sub)
        self.v.setStyleSheet(
            f"color:{color or FG}; font-size:15pt; font-weight:600; background:transparent;")


def make_table(headers):
    t = QtWidgets.QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setAlternatingRowColors(True)
    t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
    t.horizontalHeader().setStretchLastSection(True)
    t.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
    return t


def fill_table(t, rows, colors=None):
    t.setRowCount(len(rows))
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            it = QtWidgets.QTableWidgetItem(str(v))
            it.setTextAlignment(QtCore.Qt.AlignCenter)
            if colors and colors.get((i, j)):
                it.setForeground(QtGui.QColor(colors[(i, j)]))
            t.setItem(i, j, it)


# ---------------------------------------------------------------------------
# 科研色标
# ---------------------------------------------------------------------------
def _stops(name, stops):
    pos = [p for p, _ in stops]
    cols = []
    for _, h in stops:
        c = QtGui.QColor(h)
        cols.append((c.red(), c.green(), c.blue()))
    return pg.ColorMap(pos, cols, name=name)


_EXTRA = {
    "gray": _stops("gray", [(0, "#000000"), (1, "#FFFFFF")]),
    "seismic": _stops("seismic", [(0, "#00004C"), (0.25, "#0000FF"), (0.5, "#FFFFFF"),
                                  (0.75, "#FF0000"), (1, "#4C0000")]),
    "coolwarm": _stops("coolwarm", [(0, "#3B4CC0"), (0.5, "#F7F7F7"), (1, "#B40426")]),
    "RdBu": _stops("RdBu", [(0, "#053061"), (0.25, "#4393C3"), (0.5, "#F7F7F7"),
                            (0.75, "#D6604D"), (1, "#67001F")]),
    "jet": _stops("jet", [(0, "#00007F"), (0.15, "#0000FF"), (0.35, "#00FFFF"),
                          (0.5, "#00FF00"), (0.65, "#FFFF00"), (0.85, "#FF0000"), (1, "#7F0000")]),
}

# (分组, 显示名, 键)。键在 _EXTRA 里或是 pyqtgraph 自带色标名。
CMAP_CHOICES = [
    ("感知均匀", "viridis", "viridis"),
    ("感知均匀", "plasma", "plasma"),
    ("感知均匀", "inferno", "inferno"),
    ("感知均匀", "magma", "magma"),
    ("感知均匀", "cividis", "cividis"),
    ("感知均匀", "turbo", "turbo"),
    ("顺序", "gray 灰阶", "gray"),
    ("顺序", "CET-L1", "CET-L1"),
    ("顺序", "CET-L4", "CET-L4"),
    ("顺序", "CET-L9", "CET-L9"),
    ("顺序", "CET-L16", "CET-L16"),
    ("顺序", "CET-L17", "CET-L17"),
    ("顺序", "CET-L19", "CET-L19"),
    ("发散", "seismic 地震", "seismic"),
    ("发散", "coolwarm", "coolwarm"),
    ("发散", "RdBu", "RdBu"),
    ("发散", "CET-D1", "CET-D1"),
    ("发散", "CET-D3", "CET-D3"),
    ("发散", "CET-D4", "CET-D4"),
    ("发散", "CET-D13", "CET-D13"),
    ("发散", "CET-CBD1 色盲友好", "CET-CBD1"),
    ("彩虹", "jet", "jet"),
    ("彩虹", "CET-R1", "CET-R1"),
    ("彩虹", "CET-R4", "CET-R4"),
    ("循环", "CET-C2", "CET-C2"),
    ("循环", "CET-C6", "CET-C6"),
]
DIVERGING = {"seismic", "coolwarm", "RdBu", "CET-D1", "CET-D3", "CET-D4", "CET-D13", "CET-CBD1"}


def cmap_from_colors(colors, name=""):
    cols = []
    for h in colors:
        c = QtGui.QColor(h)
        cols.append((c.red(), c.green(), c.blue()))
    if len(cols) == 0:
        cols = [(255, 255, 255), (0, 0, 0)]
    if len(cols) == 1:
        cols = cols * 2
    pos = np.linspace(0, 1, len(cols))
    return pg.ColorMap(pos, cols, name=name)


def bundled_cmap_dir():
    if getattr(sys, "frozen", False):
        return os.path.join(sys._MEIPASS, "cmaps")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmaps")


def user_cmap_dir():
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    path = os.path.join(base, "EPS数据分析", "cmaps")
    os.makedirs(path, exist_ok=True)
    return path


def _read_cmap_file(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    colors = [str(c) for c in data.get("colors", []) if str(c).startswith("#")]
    if len(colors) < 2:
        return None
    group = data.get("group") or os.path.basename(os.path.dirname(path))
    return dict(name=data.get("name") or os.path.splitext(os.path.basename(path))[0],
                group=group, diverging=bool(data.get("diverging")), colors=colors, path=path)


def load_cmap_library():
    """按文件夹（颜色组）读取色标文件。同名时用户目录覆盖内置文件。"""
    found = {}
    for root in (bundled_cmap_dir(), user_cmap_dir()):
        if not os.path.isdir(root):
            continue
        for dirpath, _, files in os.walk(root):
            for fn in files:
                if not fn.lower().endswith(".json"):
                    continue
                try:
                    rec = _read_cmap_file(os.path.join(dirpath, fn))
                except (OSError, ValueError, json.JSONDecodeError):
                    continue
                if rec:
                    found[(rec["group"], rec["name"])] = rec
    groups = {}
    for rec in found.values():
        groups.setdefault(rec["group"], []).append(rec)
    for items in groups.values():
        items.sort(key=lambda r: r["name"].lower())
    return groups


def parse_cpt(text):
    """读取 GMT/CPT 色标文件，返回 #RRGGBB 列表。"""
    colors = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line[0] in "BFN":
            continue
        parts = line.replace("/", " ").replace(",", " ").split()
        nums = []
        for p in parts:
            try:
                nums.append(float(p))
            except ValueError:
                nums = []
                break
        if len(nums) >= 4:
            colors.append(_cpt_rgb(nums[1], nums[2], nums[3]))
        if len(nums) >= 8:
            colors.append(_cpt_rgb(nums[5], nums[6], nums[7]))
    out = []
    for c in colors:
        if not out or out[-1] != c:
            out.append(c)
    return out


def _cpt_rgb(r, g, b):
    if max(r, g, b) <= 1.0:
        r, g, b = r * 255, g * 255, b * 255
    return "#{:02X}{:02X}{:02X}".format(int(np.clip(r, 0, 255)), int(np.clip(g, 0, 255)), int(np.clip(b, 0, 255)))


def save_cmap_file(group, name, colors, diverging=False):
    folder = os.path.join(user_cmap_dir(), group)
    os.makedirs(folder, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name) or "custom"
    path = os.path.join(folder, safe + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"name": name, "group": group, "diverging": diverging, "colors": colors}, f,
                  ensure_ascii=False, indent=2)
    return path


def get_cmap(key):
    if key in _EXTRA:
        return _EXTRA[key]
    lib = load_cmap_library()
    for items in lib.values():
        for rec in items:
            if rec["name"] == key:
                return cmap_from_colors(rec["colors"], rec["name"])
    return pg.colormap.get(key)


def colors_of(cm, n=8):
    lut = np.asarray(cm.getLookupTable(nPts=n, alpha=False))
    return ["#{:02X}{:02X}{:02X}".format(int(r[0]), int(r[1]), int(r[2])) for r in lut]


def gradient_icon(colors, w=132, h=18):
    pix = QtGui.QPixmap(w, h)
    pix.fill(QtCore.Qt.white)
    p = QtGui.QPainter(pix)
    g = QtGui.QLinearGradient(0, 0, w, 0)
    if len(colors) == 1:
        colors = colors * 2
    for i, hxs in enumerate(colors):
        g.setColorAt(i / (len(colors) - 1), QtGui.QColor(hxs))
    p.fillRect(pix.rect(), QtGui.QBrush(g))
    p.end()
    return QtGui.QIcon(pix)


def flip_cmap(cm):
    lut = np.asarray(cm.getLookupTable(nPts=256, alpha=True))
    pos = np.linspace(0, 1, len(lut))
    return pg.ColorMap(pos, lut[::-1])


def cmap_qcolor(cm, t):
    rgba = np.asarray(cm.map(np.array([float(np.clip(t, 0, 1))]), mode=pg.colormap.ColorMap.BYTE))[0]
    return QtGui.QColor(int(rgba[0]), int(rgba[1]), int(rgba[2]))


class CmapLibraryDialog(QtWidgets.QDialog):
    """色标库：左侧颜色组，右侧是该组的色标文件和组内色块。"""

    def __init__(self, current=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("色标库")
        self.resize(760, 520)
        self._chosen = None
        self._selected = []
        v = QtWidgets.QVBoxLayout(self)
        tip = QtWidgets.QLabel("点一条色标文件直接使用。也可以勾选组里的颜色，或点「用整组颜色」，按这些颜色生成色标。")
        tip.setObjectName("hint")
        tip.setWordWrap(True)
        v.addWidget(tip)
        split = QtWidgets.QSplitter()
        v.addWidget(split, 1)
        self.groups = QtWidgets.QListWidget()
        self.groups.setFixedWidth(150)
        split.addWidget(self.groups)
        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.setContentsMargins(8, 0, 0, 0)
        rv.addWidget(QtWidgets.QLabel("色标文件"))
        self.files = QtWidgets.QListWidget()
        self.files.setIconSize(QtCore.QSize(220, 18))
        self.files.setSpacing(2)
        rv.addWidget(self.files, 2)
        rv.addWidget(QtWidgets.QLabel("组内颜色（可多选，按点选顺序生成）"))
        self.swatch_area = QtWidgets.QScrollArea()
        self.swatch_area.setWidgetResizable(True)
        self.swatch_area.setMinimumHeight(120)
        self.swatch_box = QtWidgets.QWidget()
        self.swatch_lay = QtWidgets.QGridLayout(self.swatch_box)
        self.swatch_lay.setContentsMargins(4, 4, 4, 4)
        self.swatch_area.setWidget(self.swatch_box)
        rv.addWidget(self.swatch_area, 1)
        split.addWidget(right)
        row = QtWidgets.QHBoxLayout()
        self.btn_sel = QtWidgets.QPushButton("用所选颜色")
        self.btn_group = QtWidgets.QPushButton("用整组颜色")
        self.btn_add = QtWidgets.QPushButton("添加颜色…")
        self.btn_import = QtWidgets.QPushButton("导入色标文件…")
        self.btn_save = QtWidgets.QPushButton("保存到自定义")
        for b in (self.btn_sel, self.btn_group, self.btn_add, self.btn_import, self.btn_save):
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        box.rejected.connect(self.reject)
        box.button(QtWidgets.QDialogButtonBox.Close).clicked.connect(self.reject)
        v.addWidget(box)
        self._lib = {}
        self._reload()
        self.groups.currentTextChanged.connect(self._show_group)
        self.files.itemClicked.connect(self._use_file)
        self.btn_sel.clicked.connect(self._use_selected)
        self.btn_group.clicked.connect(self._use_group)
        self.btn_add.clicked.connect(self._add_color)
        self.btn_import.clicked.connect(self._import)
        self.btn_save.clicked.connect(self._save_placeholder)
        self._save_colors = current
        if self.groups.count():
            self.groups.setCurrentRow(0)

    def chosen(self):
        return self._chosen

    def _reload(self, select=None):
        self._lib = load_cmap_library()
        self.groups.clear()
        order = ["感知均匀", "顺序", "发散", "彩虹", "循环", "其他", "自定义"]
        names = [g for g in order if g in self._lib] + [g for g in self._lib if g not in order]
        if "自定义" not in names:
            names.append("自定义")
            self._lib.setdefault("自定义", [])
        for g in names:
            self.groups.addItem(g)
        if select:
            items = self.groups.findItems(select, QtCore.Qt.MatchExactly)
            if items:
                self.groups.setCurrentItem(items[0])

    def _show_group(self, group):
        self.files.clear()
        self._selected = []
        while self.swatch_lay.count():
            it = self.swatch_lay.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        recs = self._lib.get(group, [])
        for rec in recs:
            item = QtWidgets.QListWidgetItem(gradient_icon(rec["colors"], 220, 18), "  " + rec["name"])
            item.setData(QtCore.Qt.UserRole, rec)
            item.setSizeHint(QtCore.QSize(240, 28))
            self.files.addItem(item)
        seen = []
        for rec in recs:
            for c in rec["colors"]:
                if c.upper() not in seen:
                    seen.append(c.upper())
        swatch_path = os.path.join(user_cmap_dir(), group, "_swatches.json")
        if os.path.isfile(swatch_path):
            try:
                extra = json.load(open(swatch_path, encoding="utf-8")).get("colors", [])
                for c in extra:
                    if str(c).upper() not in seen:
                        seen.append(str(c).upper())
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        for i, col in enumerate(seen):
            b = QtWidgets.QToolButton()
            b.setCheckable(True)
            b.setFixedSize(28, 28)
            b.setStyleSheet(f"background:{col}; border:1px solid #9FCFEA; border-radius:4px;")
            b.setToolTip(col)
            b.toggled.connect(lambda on, c=col, btn=b: self._toggle(on, c, btn))
            self.swatch_lay.addWidget(b, i // 12, i % 12)
        if not seen:
            lab = QtWidgets.QLabel("这个组还没有颜色。可以添加颜色，或导入一个色标文件。")
            lab.setObjectName("hint")
            self.swatch_lay.addWidget(lab, 0, 0)

    def _toggle(self, on, color, btn):
        if on:
            if color not in self._selected:
                self._selected.append(color)
            btn.setStyleSheet(f"background:{color}; border:2px solid #1A4E78; border-radius:4px;")
        else:
            self._selected = [c for c in self._selected if c != color]
            btn.setStyleSheet(f"background:{color}; border:1px solid #9FCFEA; border-radius:4px;")

    def _accept(self, name, colors, diverging=False, group=""):
        if len(colors) < 1:
            return
        self._chosen = dict(name=name, group=group, diverging=diverging, colors=list(colors))
        self.accept()

    def _use_file(self, item):
        rec = item.data(QtCore.Qt.UserRole)
        self._accept(rec["name"], rec["colors"], rec["diverging"], rec["group"])

    def _use_selected(self):
        if len(self._selected) < 1:
            QtWidgets.QMessageBox.information(self, "色标", "先在下面点选一个或几个颜色。")
            return
        self._accept("所选颜色", self._selected, False, self.groups.currentItem().text() if self.groups.currentItem() else "")

    def _use_group(self):
        item = self.groups.currentItem()
        if item is None:
            return
        colors = []
        for i in range(self.swatch_lay.count()):
            w = self.swatch_lay.itemAt(i).widget()
            if isinstance(w, QtWidgets.QToolButton):
                colors.append(w.toolTip())
        if len(colors) < 1:
            QtWidgets.QMessageBox.information(self, "色标", "这个颜色组里还没有颜色。")
            return
        step = max(1, len(colors) // 12)
        picked = colors[::step][:12]
        if colors[-1] not in picked:
            picked.append(colors[-1])
        self._accept(item.text() + " 颜色组", picked, item.text() == "发散", item.text())

    def _add_color(self):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor("#3D9AE3"), self, "添加颜色")
        if not c.isValid():
            return
        group = self.groups.currentItem().text() if self.groups.currentItem() else "自定义"
        path = os.path.join(user_cmap_dir(), group, "_swatches.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {"colors": []}
        if os.path.isfile(path):
            try:
                data = json.load(open(path, encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                data = {"colors": []}
        hx = c.name().upper()
        if hx not in [x.upper() for x in data.get("colors", [])]:
            data.setdefault("colors", []).append(hx)
        json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        self._reload(group)

    def _import(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "导入色标文件", "", "色标 (*.json *.cpt *.CPT);;所有文件 (*.*)")
        if not path:
            return
        try:
            if path.lower().endswith(".json"):
                rec = _read_cmap_file(path)
                colors = rec["colors"] if rec else []
                name = rec["name"] if rec else os.path.splitext(os.path.basename(path))[0]
                diverging = rec["diverging"] if rec else False
            else:
                colors = parse_cpt(open(path, encoding="utf-8", errors="ignore").read())
                name = os.path.splitext(os.path.basename(path))[0]
                diverging = False
        except (OSError, ValueError, json.JSONDecodeError) as e:
            QtWidgets.QMessageBox.warning(self, "导入失败", str(e))
            return
        if len(colors) < 2:
            QtWidgets.QMessageBox.warning(self, "导入失败", "文件里没有读出至少两种颜色。")
            return
        save_cmap_file("自定义", name, colors, diverging)
        self._reload("自定义")
        self._accept(name, colors, diverging, "自定义")

    def _save_placeholder(self):
        if not self._save_colors:
            QtWidgets.QMessageBox.information(self, "色标", "当前没有可保存的色标。")
            return
        name, ok = QtWidgets.QInputDialog.getText(self, "保存色标", "名称", text="我的色标")
        if not ok or not name.strip():
            return
        save_cmap_file("自定义", name.strip(), self._save_colors, False)
        self._reload("自定义")


class CmapControl(QtWidgets.QWidget):
    """色标：从色标库选文件、选颜色或选颜色组，并可反转和锁定范围。"""
    changed = QtCore.pyqtSignal()

    def __init__(self, series=(), by_value=False, by_value_text="按数值着色"):
        super().__init__()
        self._custom = None
        self._entry = None
        self._overrides = {}
        self._block = False
        lib = load_cmap_library()
        for items in lib.values():
            for rec in items:
                if rec["name"] == "viridis":
                    self._entry = rec
                    break
            if self._entry:
                break
        if self._entry is None:
            for items in lib.values():
                if items:
                    self._entry = items[0]
                    break
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(QtWidgets.QLabel("色标"))
        self.preview = QtWidgets.QPushButton("色标库")
        self.preview.setToolTip("打开色标库：选择色标文件、单个颜色，或一整个颜色组")
        self.preview.clicked.connect(self._open_library)
        lay.addWidget(self.preview)
        self.invert = QtWidgets.QCheckBox("反转")
        lay.addWidget(self.invert)
        self.by_value = QtWidgets.QCheckBox(by_value_text)
        self.by_value.setChecked(by_value)
        self.by_value.setToolTip("勾选后按数值给曲线填色；取消则每条曲线用色标上的一个固定颜色")
        lay.addWidget(self.by_value)
        self.lock = QtWidgets.QCheckBox("锁定范围")
        self.lock.setToolTip("锁定后，下限和上限不再随数据自动变化，也可直接拖色条上的手柄")
        lay.addWidget(self.lock)
        self.vmin = dspin(0, -1e12, 1e12, step=0.1, dec=4)
        self.vmax = dspin(1, -1e12, 1e12, step=0.1, dec=4)
        lay.addWidget(QtWidgets.QLabel("下限"))
        lay.addWidget(self.vmin)
        lay.addWidget(QtWidgets.QLabel("上限"))
        lay.addWidget(self.vmax)
        edit = QtWidgets.QPushButton("编辑色标…")
        edit.setToolTip("打开渐变编辑器，自行增删、拖动色标上的颜色")
        edit.clicked.connect(self._edit)
        lay.addWidget(edit)
        follow = QtWidgets.QPushButton("跟随色标")
        follow.setToolTip("取消单独指定的曲线颜色，改回从当前色标取样")
        follow.clicked.connect(self._clear_overrides)
        self._chips = []
        for i, name in enumerate(series):
            b = QtWidgets.QPushButton(name)
            b.setToolTip(f"为{name}单独指定颜色")
            b.setFixedHeight(24)
            b.clicked.connect(lambda _, k=i: self._pick(k))
            self._chips.append(b)
            lay.addWidget(b)
        if series:
            lay.addWidget(follow)
        else:
            follow.hide()
        self.invert.stateChanged.connect(self._emit)
        self.by_value.stateChanged.connect(self._emit)
        self.lock.stateChanged.connect(self._emit)
        self.vmin.valueChanged.connect(self._spin)
        self.vmax.valueChanged.connect(self._spin)
        self._refresh_preview()
        self._paint_chips()

    def key(self):
        if self._custom is not None:
            return "custom"
        return self._entry["name"] if self._entry else ""

    def is_diverging(self):
        return bool(self._entry and self._entry.get("diverging") and self._custom is None)

    def colormap(self):
        if self._custom is not None:
            cm = self._custom
        elif self._entry:
            cm = cmap_from_colors(self._entry["colors"], self._entry["name"])
        else:
            cm = get_cmap("viridis")
        return flip_cmap(cm) if self.invert.isChecked() else cm

    def series_color(self, index, count):
        if index in self._overrides:
            return self._overrides[index]
        t = (index + 0.5) / max(count, 1)
        return cmap_qcolor(self.colormap(), t)

    def levels_or(self, lo, hi, symmetric=False):
        if self.lock.isChecked():
            a, b = self.vmin.value(), self.vmax.value()
            if a == b:
                b = a + 1e-6
            return (a, b) if a < b else (b, a)
        if symmetric:
            m = max(abs(lo), abs(hi), 1e-12)
            return -m, m
        if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
            return 0.0, 1.0
        return float(lo), float(hi)

    def show_levels(self, lo, hi):
        self._block = True
        if not self.lock.isChecked():
            self.vmin.setValue(float(lo))
            self.vmax.setValue(float(hi))
        self._block = False

    def note_levels(self, lo, hi):
        """色条手柄拖动后，把范围写回并锁定。"""
        self._block = True
        self.lock.setChecked(True)
        self.vmin.setValue(float(lo))
        self.vmax.setValue(float(hi))
        self._block = False

    def _spin(self):
        if self._block:
            return
        self.lock.setChecked(True)
        self.changed.emit()

    def _emit(self):
        self._paint_chips()
        self.changed.emit()

    def _refresh_preview(self):
        colors = self._entry["colors"] if self._entry else ["#1F78C8", "#FFFFFF"]
        if self._custom is not None:
            colors = colors_of(self._custom, 8)
        name = self.key() or "色标库"
        self.preview.setIcon(gradient_icon(colors))
        self.preview.setIconSize(QtCore.QSize(120, 16))
        self.preview.setText("  " + name)

    def _open_library(self):
        colors = self._entry["colors"] if self._entry else None
        if self._custom is not None:
            colors = colors_of(self._custom, 8)
        dlg = CmapLibraryDialog(colors, self)
        if self._entry and self._entry.get("group"):
            items = dlg.groups.findItems(self._entry["group"], QtCore.Qt.MatchExactly)
            if items:
                dlg.groups.setCurrentItem(items[0])
        if dlg.exec_() == QtWidgets.QDialog.Accepted and dlg.chosen():
            self._entry = dlg.chosen()
            self._custom = None
            self._refresh_preview()
            self._paint_chips()
            self.changed.emit()

    def _paint_chips(self):
        n = len(self._chips)
        for i, b in enumerate(self._chips):
            c = self.series_color(i, n)
            b.setStyleSheet(
                f"background:{c.name()}; color:#FFFFFF; border:1px solid #9FCFEA; border-radius:6px; font-weight:600;")

    def _pick(self, index):
        c = QtWidgets.QColorDialog.getColor(self.series_color(index, len(self._chips)), self, "选择颜色")
        if c.isValid():
            self._overrides[index] = c
            self._paint_chips()
            self.changed.emit()

    def _clear_overrides(self):
        self._overrides.clear()
        self._paint_chips()
        self.changed.emit()

    def _edit(self):
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("编辑色标")
        dlg.resize(560, 180)
        v = QtWidgets.QVBoxLayout(dlg)
        tip = QtWidgets.QLabel("在色条上点击可增加颜色，拖动色块改变位置，双击色块改颜色，右键删除。")
        tip.setObjectName("hint")
        tip.setWordWrap(True)
        v.addWidget(tip)
        gw = pg.GradientWidget(orientation="bottom")
        gw.setMaxDim(70)
        src = self.colormap()
        if len(np.atleast_1d(src.pos)) > 12:
            lut = np.asarray(src.getLookupTable(nPts=8, alpha=True))
            src = pg.ColorMap(np.linspace(0, 1, len(lut)), lut)
        gw.setColorMap(src)
        v.addWidget(gw)
        box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        box.accepted.connect(dlg.accept)
        box.rejected.connect(dlg.reject)
        v.addWidget(box)
        if dlg.exec_() == QtWidgets.QDialog.Accepted:
            self._custom = gw.colorMap()
            self._entry = dict(name="编辑结果", group="自定义", diverging=False, colors=colors_of(self._custom, 8))
            self._custom = None
            self._refresh_preview()
            self._paint_chips()
            self.changed.emit()


def make_plot(time_axis=False):
    if time_axis:
        pw = pg.PlotWidget(axisItems={"bottom": TimeAxis()})
    else:
        pw = pg.PlotWidget()
    style_plot(pw.getPlotItem())
    if time_axis:
        pw.setLabel("bottom", TimeAxis.label_text(), **_LABEL)
    return pw


def attach_colorbar(plot_item, label=""):
    bar = pg.ColorBarItem(values=(0, 1), width=14, colorMap="viridis", label=label,
                          interactive=True, rounding=1e-9, colorMapMenu=False, pen="#1A4E78")
    plot_item.layout.addItem(bar, 2, 5)
    plot_item.layout.setColumnFixedWidth(4, 6)
    bar.getAxis("right").setTextPen(pg.mkPen(FG))
    return bar


def paint_curve(plot, store, segments, downsample=True, antialias=None):
    """segments: [(x, y, pen), ...]。store 是可复用的曲线列表。

    点数很多时关掉抗锯齿。抗锯齿要沿整条折线逐点计算，
    波形一长，拖动和滚轮就会明显卡顿。
    """
    def _tune(it, n):
        it.setDownsampling(auto=downsample, method="peak")
        it.setClipToView(True)
        smooth = antialias if antialias is not None else n < 2500
        it.opts["antialias"] = bool(smooth)

    if len(store) != len(segments):
        for it in store:
            plot.removeItem(it)
        store.clear()
        for x, y, pen in segments:
            curve = plot.plot(x, y, pen=pen, antialias=False)
            _tune(curve, len(x))
            store.append(curve)
        return
    for it, (x, y, pen) in zip(store, segments):
        it.setData(x, y)
        it.setPen(pen)
        _tune(it, len(x))


def value_segments(x, y, cm, lo, hi, width=1.15, nseg=160):
    x = np.asarray(x)
    y = np.asarray(y)
    if len(x) < 2:
        return [(x, y, pg.mkPen(cmap_qcolor(cm, 0.5), width=width))]
    nseg = int(min(nseg, max(1, len(x) // 2)))
    edges = np.linspace(0, len(x) - 1, nseg + 1).astype(int)
    span = hi - lo if hi != lo else 1.0
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        b = max(b, a + 1)
        xs, ys = x[a:b + 1], y[a:b + 1]
        if len(xs) < 2:
            continue
        t = (float(np.median(ys)) - lo) / span
        out.append((xs, ys, pg.mkPen(cmap_qcolor(cm, t), width=width)))
    return out or [(x, y, pg.mkPen(cmap_qcolor(cm, 0.5), width=width))]


def _hook_nav(plot_item):
    if getattr(plot_item, "_nav_hooked", False):
        return
    plot_item._nav_hooked = True
    plot_item._user_navigated = False

    def _mark(*_a, p=plot_item):
        p._user_navigated = True
        vb = p.getViewBox()
        scene = p.scene()
        if scene is None:
            return
        for item in scene.items():
            if not isinstance(item, pg.PlotItem) or item is p:
                continue
            other = item.getViewBox()
            linked = False
            for axis in (0, 1):
                if other.linkedView(axis) is vb or vb.linkedView(axis) is other:
                    linked = True
            if linked:
                item._user_navigated = True

    plot_item.getViewBox().sigRangeChangedManually.connect(_mark)


def _original_xy(item):
    if hasattr(item, "getOriginalDataset"):
        x, y = item.getOriginalDataset()
    else:
        x, y = item.getData()
    if x is None or y is None or len(x) == 0:
        return None
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def _log_flags(plot_item):
    try:
        return (bool(plot_item.ctrl.logXCheck.isChecked()),
                bool(plot_item.ctrl.logYCheck.isChecked()))
    except Exception:
        return False, False


def _is_sample_time(x):
    return hasattr(x, "locate") and not isinstance(x, np.ndarray)


def _edges(x):
    """时间轴是递增的，直接取首尾，避免对整段记录做一遍扫描。"""
    if _is_sample_time(x):
        if len(x) < 2:
            return 0.0, 0.0
        return float(x[0]), float(x[len(x) - 1])
    x = np.asarray(x, dtype=float)
    if len(x) >= 2 and x[0] <= x[-1]:
        return float(x[0]), float(x[-1])
    return float(np.min(x)), float(np.max(x))


def _y_between(x, y, x0, x1):
    if _is_sample_time(x):
        i0 = max(0, int(x.locate(x0)) - 1)
        i1 = min(len(x), int(x.locate(x1, side="right")) + 1)
        if getattr(y, "is_series", False):
            if y.envelope is not None and i1 - i0 > 1_500_000:
                bucket, ymin, ymax = y.envelope
                b0 = min(len(ymin) - 1, max(0, i0 // bucket))
                b1 = min(len(ymin), max(b0 + 1, (i1 + bucket - 1) // bucket))
                return np.concatenate([ymin[b0:b1], ymax[b0:b1]]).astype(np.float64)
            return np.asarray(y.data[i0:i1], dtype=np.float64)
        return np.asarray(y[i0:i1], dtype=np.float64)
    x = np.asarray(x)
    y = np.asarray(y)
    if len(x) >= 2 and x[0] <= x[-1]:
        i0 = int(np.searchsorted(x, x0))
        i1 = int(np.searchsorted(x, x1, side="right"))
        i0 = max(0, min(i0, len(x) - 1))
        i1 = max(i0 + 1, min(len(x), i1))
        if i1 - i0 >= 8:
            return y[i0:i1]
    finite = y[np.isfinite(y)]
    return finite if len(finite) else y


def _readable_window(x, width, height):
    """按窗口像素决定该看多长的波形，避免整段记录挤成一团。"""
    xmin, xmax = _edges(x)
    span = xmax - xmin
    if span <= 0:
        return xmin, xmax
    px_per_sec = float(np.clip(height / 12.0, 12.0, 16.0))
    duration = max(width / px_per_sec, span * 0.002)
    if duration >= span * 0.9:
        return xmin, xmax
    start = xmin + min(0.5, span * 0.005)
    end = start + duration
    if end > xmax:
        end = xmax
        start = max(xmin, end - duration)
    pad = 0.02 * (end - start)
    return start - pad, end + pad


def _full_limits(y, logy=False):
    """坐标轴包住整条曲线，只留一点边，不把高峰裁到画面外面。"""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if logy:
        y = y[y > 0]
    if len(y) == 0:
        return (0.1, 1.0) if logy else (-1.0, 1.0)
    lo, hi = float(np.min(y)), float(np.max(y))
    if logy:
        if hi <= lo:
            hi = lo * 10.0
        llo, lhi = np.log10(lo), np.log10(hi)
        pad = max(0.03, 0.04 * (lhi - llo))
        return 10 ** (llo - pad), 10 ** (lhi + pad)
    if hi <= lo:
        hi = lo + 1.0
    pad = 0.06 * (hi - lo)
    return lo - pad, hi + pad


def _ylim(y, logy=False):
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if logy:
        y = y[y > 0]
    if len(y) == 0:
        return -1.0, 1.0
    if logy:
        ly = np.log10(y)
        lo, hi = np.percentile(ly, [1.0, 99.5])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = float(np.min(ly)), float(np.max(ly))
        pad = 0.12 * (hi - lo if hi > lo else 1.0)
        return 10 ** (lo - pad), 10 ** (hi + pad)
    lo, hi = np.percentile(y, [5.0, 95.0])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.min(y)), float(np.max(y))
    if hi <= lo:
        hi = lo + 1.0
    pad = 0.08 * (hi - lo)
    return lo - pad, hi + pad


def _view_pixels(vb):
    """窗口还没排好时，按一张正常图的大小来取时间长度，避免先缩成一条线。"""
    w, h = float(vb.width()), float(vb.height())
    return (w if w >= 80 else 1280.0), (h if h >= 80 else 190.0)


def frame_linked_time(plots, series):
    """几个分量共用一段能看清的时间，各自按这段波形的振幅撑满窗口。"""
    plots = [p for p in plots if p is not None]
    if not plots or not series or any(getattr(p, "_user_navigated", False) for p in plots):
        return
    x_ref = series[0][0]
    if not _is_sample_time(x_ref):
        x_ref = np.asarray(x_ref, dtype=float)
    if len(x_ref) < 2:
        return
    w, h = _view_pixels(plots[0].getViewBox())
    x0, x1 = _readable_window(x_ref, w, h)
    aw, ah = float(plots[0].getViewBox().width()), float(plots[0].getViewBox().height())
    for plot, (x, y) in zip(plots, series):
        _hook_nav(plot)
        yv = _y_between(x, y, x0, x1)
        y0, y1 = _ylim(yv, logy=False)
        plot.getViewBox().setRange(xRange=(float(x0), float(x1)), yRange=(float(y0), float(y1)),
                                   padding=0.0, disableAutoRange=True)
        plot._fit_size = (aw, ah)


def stick_fit(plots):
    """算完立刻按数据取范围，并在布局稳定后再校正一次。用户拖过之后就不再改。"""
    plots = [p for p in plots if p is not None]

    def run(force):
        if not force and any(getattr(p, "_user_navigated", False) for p in plots):
            return
        for p in plots:
            if force:
                p._user_navigated = False
                p._fit_size = None
            fit_plot(p, force=True if force else False)

    run(True)
    for delay in (40, 220, 700):
        QtCore.QTimer.singleShot(delay, lambda: run(False))


def _apply_range(vb, x0, x1, y0, y1, logx, logy):
    if logx:
        if x0 <= 0 or x1 <= 0:
            return False
        x0, x1 = np.log10(x0), np.log10(x1)
    if logy:
        if y0 <= 0 or y1 <= 0:
            return False
        y0, y1 = np.log10(y0), np.log10(y1)
    if not all(np.isfinite(v) for v in (x0, x1, y0, y1)):
        return False
    if x1 <= x0:
        x1 = x0 + 1.0
    if y1 <= y0:
        y1 = y0 + 1.0
    vb.setRange(xRange=(float(x0), float(x1)), yRange=(float(y0), float(y1)),
                padding=0.01, disableAutoRange=True)
    return True


def fit_plot(plot_item, force=False):
    """把图缩放到当前窗口里最清楚的范围。用户已经拖动或滚轮缩放后，不再改它。"""
    if plot_item is None:
        return True
    _hook_nav(plot_item)
    if getattr(plot_item, "_user_navigated", False) and not force:
        return True
    vb = plot_item.getViewBox()
    aw, ah = float(vb.width()), float(vb.height())
    w, h = _view_pixels(vb)
    imgs = [it for it in plot_item.items
            if isinstance(it, pg.ImageItem) and getattr(it, "image", None) is not None]
    if imgs:
        rect = imgs[0].mapRectToView(imgs[0].boundingRect())
        for it in imgs[1:]:
            rect = rect.united(it.mapRectToView(it.boundingRect()))
        if rect.width() <= 0 or rect.height() <= 0:
            return True
        vb.setRange(rect, padding=0.03, disableAutoRange=True)
        plot_item._fit_size = (aw, ah)
        return True

    logx, logy = _log_flags(plot_item)
    time_axis = isinstance(plot_item.getAxis("bottom"), TimeAxis)
    full_x = bool(getattr(plot_item, "_fit_full_x", False)) or (not time_axis) or logx
    framed = getattr(plot_item, "_frame_series", None)
    if framed is not None and not logx:
        x, y = framed
        if not _is_sample_time(x):
            x = np.asarray(x, dtype=float)
        if not getattr(y, "is_series", False):
            y = np.asarray(y, dtype=float)
        if len(x) >= 2:
            if full_x:
                x0, x1 = _edges(x)
                if getattr(y, "is_series", False) and y.envelope is not None:
                    yv = np.concatenate([y.envelope[1], y.envelope[2]]).astype(np.float64)
                else:
                    yv = y[np.isfinite(y)]
            else:
                x0, x1 = _readable_window(x, w, h)
                yv = _y_between(x, y, x0, x1)
            y0, y1 = _ylim(yv, logy=False)
            if _apply_range(vb, x0, x1, y0, y1, False, False):
                plot_item._fit_size = (aw, ah)
            return True

    series, guides = [], []
    for it in plot_item.listDataItems():
        if isinstance(it, pg.BarGraphItem):
            continue
        if not it.isVisible():
            continue
        xy = _original_xy(it)
        if xy is None:
            continue
        try:
            name = it.name() or ""
        except Exception:
            name = ""
        if name in ("NLNM", "NHNM"):
            guides.append(xy)
        else:
            series.append(xy)
    bars = [it for it in plot_item.items if isinstance(it, pg.BarGraphItem) and it.isVisible()]
    if not series and not bars:
        return True
    last = getattr(plot_item, "_fit_size", None)
    if last is not None and not force and abs(last[0] - w) < 24 and abs(last[1] - h) < 24:
        return True

    if not series and bars:
        # 柱状图的坐标已经是视图坐标。对数轴下再 mapRectToView 会把 log10 再取一次对数，柱子落到视野外面。
        xs, ys = [], []
        for it in bars:
            xmn, xmx = it.dataBounds(ax=0)
            ymn, ymx = it.dataBounds(ax=1)
            if xmn is None or ymx is None:
                continue
            xs.extend((float(xmn), float(xmx)))
            ys.extend((float(ymn), float(ymx)))
        if xs and max(xs) > min(xs):
            y0, y1 = min(ys), max(ys)
            if y1 <= y0:
                y0, y1 = 0.0, 1.0
            vb.setRange(xRange=(min(xs), max(xs)), yRange=(y0, y1),
                        padding=0.06, disableAutoRange=True)
            plot_item._fit_size = (aw, ah)
        return True

    x = np.concatenate([a for a, _b in series])
    y = np.concatenate([b for _a, b in series])
    mx = np.isfinite(x)
    if logx:
        mx &= x > 0
    if int(np.count_nonzero(mx)) < 2:
        return True
    x_all = x[mx]
    m = mx & np.isfinite(y)
    if logy:
        m &= y > 0
    if int(np.count_nonzero(m)) < 2:
        return True
    x, y = x[m], y[m]

    if not full_x:
        x0, x1 = _readable_window(x, w, h)
        sel = (x >= x0) & (x <= x1)
        yv = y[sel] if np.count_nonzero(sel) >= 8 else y
    else:
        x0, x1 = float(np.min(x_all)), float(np.max(x_all))
        yv = y
    if full_x and not time_axis:
        y0, y1 = _full_limits(yv, logy=logy)
    else:
        y0, y1 = _ylim(yv, logy=logy)
    if guides and full_x:
        for gx, gy in guides:
            gm = np.isfinite(gx) & np.isfinite(gy) & (gx >= x0) & (gx <= x1)
            if logy:
                gm &= gy > 0
            if not np.count_nonzero(gm):
                continue
            glo, ghi = np.percentile(gy[gm], [2, 98])
            y0 = min(y0, float(glo))
            y1 = max(y1, float(ghi))
    if full_x and time_axis:
        for it in plot_item.items:
            # 水平参考线参与纵轴范围；竖直 P/S 拾取线的值是时间（秒），
            # 绝不能混入振幅、STA/LTA 或概率的纵轴。
            if isinstance(it, pg.InfiniteLine) and abs(float(it.angle)) < 1 and it.isVisible():
                try:
                    val = float(it.value())
                except Exception:
                    continue
                y0 = min(y0, val)
                y1 = max(y1, val)
        pad = 0.15 * (y1 - y0 if y1 > y0 else 1.0)
        y0 -= pad
        y1 += pad
    if not _apply_range(vb, x0, x1, y0, y1, logx, logy):
        return True
    plot_item._fit_size = (aw, ah)
    return True


def zoom_plot(plot_item, factor):
    """factor < 1 放大，> 1 缩小。绕当前视图中心缩放。"""
    if plot_item is None:
        return
    _hook_nav(plot_item)
    plot_item._user_navigated = True
    vb = plot_item.getViewBox()
    vb.scaleBy((factor, factor))


def _tool_icon(kind, size=18, color="#1A6FBE"):
    pix = QtGui.QPixmap(size, size)
    pix.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    pen = QtGui.QPen(QtGui.QColor(color))
    pen.setWidthF(1.7)
    pen.setCapStyle(QtCore.Qt.RoundCap)
    pen.setJoinStyle(QtCore.Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(QtCore.Qt.NoBrush)
    s = size - 1
    if kind == "back":
        p.drawRoundedRect(1, 3, 9, s - 5, 1.5, 1.5)
        p.drawLine(s - 1, size // 2, 8, size // 2)
        p.drawLine(8, size // 2, 11, size // 2 - 3)
        p.drawLine(8, size // 2, 11, size // 2 + 3)
    elif kind == "fit":
        for x0, y0, x1, y1 in ((2, 2, 7, 2), (2, 2, 2, 7), (s - 1, 2, s - 6, 2), (s - 1, 2, s - 1, 7),
                               (2, s - 1, 7, s - 1), (2, s - 1, 2, s - 6),
                               (s - 1, s - 1, s - 6, s - 1), (s - 1, s - 1, s - 1, s - 6)):
            p.drawLine(x0, y0, x1, y1)
    elif kind == "zin":
        p.drawEllipse(1, 1, 10, 10)
        p.drawLine(10, 10, s - 1, s - 1)
        p.drawLine(4, 6, 8, 6)
        p.drawLine(6, 4, 6, 8)
    elif kind == "zout":
        p.drawEllipse(1, 1, 10, 10)
        p.drawLine(10, 10, s - 1, s - 1)
        p.drawLine(4, 6, 8, 6)
    elif kind == "full":
        p.drawLine(2, 6, 2, 2)
        p.drawLine(2, 2, 6, 2)
        p.drawLine(s - 1, 6, s - 1, 2)
        p.drawLine(s - 1, 2, s - 5, 2)
        p.drawLine(2, s - 5, 2, s - 1)
        p.drawLine(2, s - 1, 6, s - 1)
        p.drawLine(s - 1, s - 5, s - 1, s - 1)
        p.drawLine(s - 1, s - 1, s - 5, s - 1)
    p.end()
    return QtGui.QIcon(pix)


class DockHost(QtWidgets.QMainWindow):
    """图窗停靠区。窗口数量变化时自动均分，尺寸变化时把波形缩放到当前窗口的最佳范围。"""

    def __init__(self):
        super().__init__()
        self.setWindowFlags(QtCore.Qt.Widget)
        self.setDockNestingEnabled(True)
        self.setDockOptions(QtWidgets.QMainWindow.AllowNestedDocks
                            | QtWidgets.QMainWindow.AllowTabbedDocks
                            | QtWidgets.QMainWindow.AnimatedDocks
                            | QtWidgets.QMainWindow.GroupedDragging)
        dummy = QtWidgets.QWidget()
        dummy.setMinimumSize(0, 0)
        dummy.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.setCentralWidget(dummy)
        self.equal_mode = None
        self.order = []
        self._arranged = False
        self._guard = False
        self._full = None
        self._saved = []
        self.arrange = None
        self.on_laid_out = None
        self._fit_timer = QtCore.QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.timeout.connect(self.fit_all)
        self._balance_timer = QtCore.QTimer(self)
        self._balance_timer.setSingleShot(True)
        self._balance_timer.timeout.connect(self.balance)

    def showEvent(self, event):
        super().showEvent(event)
        if not self._arranged and self.arrange:
            self._arranged = True
            QtCore.QTimer.singleShot(0, self._initial)
        else:
            QtCore.QTimer.singleShot(0, self.schedule_fit)

    def _initial(self):
        self._guard = True
        if self.arrange:
            self.arrange()
        self._guard = False
        self.balance()

    def watch(self, dock):
        dock.topLevelChanged.connect(self._layout_changed)
        dock.dockLocationChanged.connect(self._layout_changed)
        dock.visibilityChanged.connect(self._layout_changed)

    def _layout_changed(self, *args):
        if self._guard or not self._arranged or self._full is not None:
            return
        self._balance_timer.start(80)

    def docked_visible(self):
        return [d for d in self.findChildren(QtWidgets.QDockWidget)
                if (not d.isFloating()) and d.isVisible()]

    def balance(self):
        """可见图窗按设定方向均分。三个就各三分之一，两个就各二分之一。"""
        if self.equal_mode != "vertical":
            self.schedule_fit()
            return
        docks = [d for d in self.order if not getattr(d, "_user_float", False)]
        if len(docks) < 2:
            self.schedule_fit()
            return
        if self.height() < 80:
            n = getattr(self, "_balance_tries", 0) + 1
            self._balance_tries = n
            if n <= 20:
                QtCore.QTimer.singleShot(120, self.balance)
            return
        self._balance_tries = 0
        self._guard = True
        for d in docks:
            d.setFloating(False)
            d.show()
            self.addDockWidget(QtCore.Qt.TopDockWidgetArea, d)
        for prev, nxt in zip(docks, docks[1:]):
            self.splitDockWidget(prev, nxt, QtCore.Qt.Vertical)
        each = max(1, self.height() // len(docks))
        self.resizeDocks(docks, [each] * len(docks), QtCore.Qt.Vertical)
        for sp in self.findChildren(QtWidgets.QSplitter):
            if sp.orientation() == QtCore.Qt.Vertical and sp.count() == len(docks):
                part = max(1, sp.height() // sp.count())
                sp.setSizes([part] * sp.count())
        self._guard = False
        self.schedule_fit()
        if self.on_laid_out:
            self.on_laid_out()

    def is_full(self):
        return self._full is not None

    def exit_full(self):
        if self._full is None:
            return
        dock = self._full
        self._full = None
        if getattr(dock, "_fs_btn", None):
            dock._fs_btn.setText("全屏")
        self._guard = True
        for d, vis in self._saved:
            d.setVisible(vis)
        self._guard = False
        self._saved = []
        if self.arrange:
            self._guard = True
            self.arrange()
            self._guard = False
        self.balance()

    def redock(self, dock):
        """把拖出去的图窗放回原来的页面，并重新均分。"""
        if dock.isFullScreen():
            dock.showNormal()
            if getattr(dock, "_fs_btn", None):
                dock._fs_btn.setText("全屏")
        if self._full is not None:
            self.exit_full()
        self._guard = True
        dock._user_float = False
        self.addDockWidget(QtCore.Qt.TopDockWidgetArea, dock)
        dock.setFloating(False)
        dock.show()
        others = [d for d in self.findChildren(QtWidgets.QDockWidget)
                  if d is not dock and (not d.isFloating()) and d.isVisible()]
        if others:
            self.splitDockWidget(others[0], dock, QtCore.Qt.Vertical)
        self._guard = False
        if getattr(dock, "_back_btn", None):
            dock._back_btn.setEnabled(False)
        self.balance()

    def invalidate_views(self):
        """新数据到来时，重新按窗口大小取最清楚的范围。"""
        for pw in self.findChildren(pg.PlotWidget):
            item = pw.getPlotItem()
            item._user_navigated = False
            item._fit_size = None
        self._fit_tries = 0
        self.schedule_fit()

    def fit_dock(self, dock):
        for pw in dock.findChildren(pg.PlotWidget):
            item = pw.getPlotItem()
            item._user_navigated = False
            item._fit_size = None
            fit_plot(item, force=True)

    def zoom_dock(self, dock, factor):
        self._fit_timer.stop()
        seen = set()
        for pw in dock.findChildren(pg.PlotWidget):
            item = pw.getPlotItem()
            if item in seen:
                continue
            seen.add(item)
            zoom_plot(item, factor)

    def toggle_full(self, dock):
        if dock.isFloating():
            if dock.isFullScreen():
                dock.showNormal()
                dock._fs_btn.setText("全屏")
            else:
                dock.showFullScreen()
                dock._fs_btn.setText("还原")
            self.schedule_fit()
            return
        if self._full is dock:
            self.exit_full()
            return
        if self._full is not None:
            self.exit_full()
        self._saved = [(d, d.isVisible()) for d in self.findChildren(QtWidgets.QDockWidget)]
        self._guard = True
        for d, _vis in self._saved:
            d.setVisible(d is dock)
        self._guard = False
        self._full = dock
        dock._fs_btn.setText("还原")
        self.schedule_fit()

    def schedule_fit(self):
        self._fit_timer.start(60)

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Resize and not self._guard:
            self.schedule_fit()
        return super().eventFilter(obj, event)

    def fit_all(self):
        retry = False
        for dock in self.findChildren(QtWidgets.QDockWidget):
            if not dock.isVisible():
                continue
            for pw in dock.findChildren(pg.PlotWidget):
                if fit_plot(pw.getPlotItem()) is False:
                    retry = True
        if retry:
            self._fit_tries = getattr(self, "_fit_tries", 0) + 1
            if self._fit_tries <= 15:
                QtCore.QTimer.singleShot(120, self.fit_all)
        else:
            self._fit_tries = 0

def make_dock(title, inner, icon_color="#3D9AE3", host=None):
    wrap = QtWidgets.QWidget()
    v = QtWidgets.QVBoxLayout(wrap)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(0)
    bar = QtWidgets.QHBoxLayout()
    bar.setContentsMargins(6, 2, 6, 2)
    btn_back = QtWidgets.QToolButton()
    btn_back.setText("放回")
    btn_back.setIcon(_tool_icon("back"))
    btn_back.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
    btn_back.setToolTip("把这个窗口放回页面里原来的位置")
    btn_back.setEnabled(False)
    btn_fit = QtWidgets.QToolButton()
    btn_fit.setText("最优")
    btn_fit.setIcon(_tool_icon("fit"))
    btn_fit.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
    btn_fit.setToolTip("按当前窗口的比例，把图缩放到最清楚的范围")
    btn_in = QtWidgets.QToolButton()
    btn_in.setText("放大")
    btn_in.setIcon(_tool_icon("zin"))
    btn_in.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
    btn_in.setToolTip("放大当前图，滚轮同样可以缩放")
    btn_out = QtWidgets.QToolButton()
    btn_out.setText("缩小")
    btn_out.setIcon(_tool_icon("zout"))
    btn_out.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
    btn_out.setToolTip("缩小当前图，滚轮同样可以缩放")
    btn_fs = QtWidgets.QToolButton()
    btn_fs.setText("全屏")
    btn_fs.setIcon(_tool_icon("full"))
    btn_fs.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
    btn_fs.setToolTip("这个图窗铺满当前页面；再点一次还原。拖出去之后再点，则铺满整个屏幕")
    for b in (btn_back, btn_fit, btn_in, btn_out, btn_fs):
        b.setIconSize(QtCore.QSize(16, 16))
        bar.addWidget(b)
    has_plot = isinstance(inner, pg.PlotWidget)
    btn_fit.setVisible(has_plot)
    btn_in.setVisible(has_plot)
    btn_out.setVisible(has_plot)
    bar.addStretch(1)
    more = QtWidgets.QToolButton()
    more.setText("窗口")
    more.setPopupMode(QtWidgets.QToolButton.InstantPopup)
    more.setToolTip("改名、换图标")
    menu = QtWidgets.QMenu(more)
    more.setMenu(menu)
    bar.addWidget(more)
    v.addLayout(bar)
    v.addWidget(inner, 1)
    dock = QtWidgets.QDockWidget(title)
    dock.setObjectName("dock_" + title)
    dock.setWidget(wrap)
    dock.setAllowedAreas(QtCore.Qt.AllDockWidgetAreas)
    dock.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
    dock.setMinimumHeight(72)
    inner.setMinimumSize(0, 0)
    inner.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
    dock._user_float = False
    dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFloatable)
    icon = _dot_icon(icon_color)
    dock.setWindowIcon(icon)
    dock._default_icon = icon
    dock._host = host
    dock._fs_btn = btn_fs
    dock._back_btn = btn_back
    if isinstance(inner, pg.PlotWidget) and host is not None:
        inner.installEventFilter(host)

    def rename():
        text, ok = QtWidgets.QInputDialog.getText(dock, "重命名窗口", "窗口标题", text=dock.windowTitle())
        if ok and text.strip():
            dock.setWindowTitle(text.strip())

    def pick_icon():
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            dock, "选择图标", "", "图片 (*.png *.jpg *.jpeg *.bmp *.ico *.svg)")
        if path:
            dock.setWindowIcon(QtGui.QIcon(path))

    def reset_icon():
        dock.setWindowIcon(dock._default_icon)

    def on_float(floating):
        if host is not None and not host._guard:
            dock._user_float = bool(floating)
        btn_back.setEnabled(bool(floating))
        if floating:
            btn_back.setStyleSheet(
                "QToolButton { background:#D7F0FC; border:1px solid #3D9AE3; border-radius:6px; font-weight:700; }")
        else:
            btn_back.setStyleSheet("")

    menu.addAction("改名", rename)
    menu.addAction("换图标", pick_icon)
    menu.addAction("默认图标", reset_icon)
    dock.topLevelChanged.connect(on_float)
    if host is not None:
        btn_back.clicked.connect(lambda: host.redock(dock))
        btn_fit.clicked.connect(lambda: host.fit_dock(dock))
        btn_in.clicked.connect(lambda: host.zoom_dock(dock, 0.8))
        btn_out.clicked.connect(lambda: host.zoom_dock(dock, 1.25))
        btn_fs.clicked.connect(lambda: host.toggle_full(dock))
        host.watch(dock)
    return dock


def _dot_icon(color, size=16):
    pix = QtGui.QPixmap(size, size)
    pix.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setBrush(QtGui.QBrush(QtGui.QColor(color)))
    p.setPen(QtCore.Qt.NoPen)
    p.drawEllipse(1, 1, size - 2, size - 2)
    p.end()
    return QtGui.QIcon(pix)
