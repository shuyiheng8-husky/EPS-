"""六个分析标签页。"""
import os

import numpy as np
import pyqtgraph as pg
from PyQt5 import QtCore, QtGui, QtWidgets

from . import core, ml_pick, review
from .widgets import (COLORS, FG, Card, CmapControl, DockHost, Task, add_title,
                      attach_colorbar, cmap_qcolor, combo, dspin, fill_table, fit_plot, fmt_rel,
                      frame_linked_time, make_dock, stick_fit,
                      make_plot, make_table, paint_curve, style_plot, time_plot, value_segments)

C_OK = "#1A9BB8"
C_BAD = "#D06A8A"
C_WARN = "#C9962E"


def _toolbar(lay, items):
    bar = QtWidgets.QHBoxLayout()
    bar.setSpacing(8)
    bar.setContentsMargins(6, 4, 6, 4)
    for it in items:
        bar.addWidget(it)
    bar.addStretch(1)
    w = QtWidgets.QWidget()
    w.setLayout(bar)
    lay.addWidget(w)
    return w


def _btn(text, tip=None):
    b = QtWidgets.QPushButton(text)
    b.setCursor(QtCore.Qt.PointingHandCursor)
    if tip:
        b.setToolTip(tip)
    return b


def _vline(x, color="#3D9AE3"):
    ln = pg.InfiniteLine(pos=x, angle=90, pen=pg.mkPen(color, width=1, style=QtCore.Qt.DashLine), movable=False)
    return ln


def _region(a, b, color=(90, 184, 230, 42)):
    r = pg.LinearRegionItem((a, b), movable=False, brush=pg.mkBrush(*color),
                            pen=pg.mkPen(color[:3] + (0,)))
    r.setZValue(-10)
    return r


def _envelope_xy(series, i0, i1, sps):
    """视野里的点太多时，用预先算好的峰谷，不把整段读进内存。"""
    bucket, ymin, ymax = series.envelope
    b0 = min(len(ymin) - 1, max(0, i0 // bucket))
    b1 = min(len(ymin), max(b0 + 1, (i1 + bucket - 1) // bucket))
    idx = np.arange(b0, b1)
    tc = (idx + 0.5) * bucket / float(sps)
    xs = np.repeat(tc, 2)
    ys = np.empty(len(xs), np.float64)
    ys[0::2] = ymin[b0:b1]
    ys[1::2] = ymax[b0:b1]
    return xs, ys


def _decim(x, y, max_pts=60000, full=False):
    if full:
        return x, y
    n = len(x)
    if n <= max_pts:
        return x, y
    step = int(np.ceil(n / (max_pts / 2)))
    idx = np.arange(0, n - step, step)
    a = y[idx[:, None] + np.arange(step)]
    mn = idx + a.argmin(axis=1)
    mx = idx + a.argmax(axis=1)
    sel = np.sort(np.concatenate([mn, mx]))
    return x[sel], y[sel]


# ============================================================================
class WaveTab(QtWidgets.QWidget):
    picked = QtCore.pyqtSignal(int, float, str)
    pick_moved = QtCore.pyqtSignal(int, float)

    def __init__(self):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.chk = {c: QtWidgets.QCheckBox(core.COMP_NAMES[c]) for c in core.COMPONENTS}
        for c, w in self.chk.items():
            w.setChecked(True)
        self.norm = QtWidgets.QCheckBox("各分量归一化")
        self.norm.setToolTip("每道按自身最大振幅缩放，便于对比波形形态")
        self.btn_reset = _btn("复位视图")
        self.btn_zoom = _btn("放大选区", "先在波形上拖拽框选，再点此按钮")
        self.btn_events = QtWidgets.QCheckBox("显示事件标记")
        self.btn_events.setChecked(True)
        self.btn_quality = QtWidgets.QCheckBox("显示质量区段")
        self.btn_quality.setChecked(True)
        self.btn_quality.setToolTip("质量区段来自“数据处理 → 异常与质量”，与事件候选使用独立图层")
        self.btn_pick = QtWidgets.QCheckBox("点击拾取")
        self.btn_pick.setToolTip("勾选后，在波形上单击添加一个到时。震相类型在科研页的震相里选择。")
        self.info = QtWidgets.QLabel("")
        self.info.setObjectName("hint")
        self.cmap = CmapControl(("Z", "N", "E"), by_value=False, by_value_text="按数值着色")
        _toolbar(v, list(self.chk.values()) + [self.norm, self.btn_events, self.btn_quality,
                                               self.btn_pick, self.btn_zoom, self.btn_reset])
        _toolbar(v, [self.cmap, self.info])

        self.host = DockHost()
        v.addWidget(self.host, 1)
        self.widgets, self.plots, self.docks = [], [], {}
        self.segs = {c: [] for c in core.COMPONENTS}
        self.bars = {}
        self._xy = {}
        for i, c in enumerate(core.COMPONENTS):
            pw = make_plot(time_axis=True)
            p = pw.getPlotItem()
            add_title(p, core.COMP_NAMES[c], COLORS[c])
            if i:
                p.setXLink(self.plots[0])
            bar = attach_colorbar(p, "")
            bar.sigLevelsChangeFinished.connect(lambda b=bar: self._bar_moved(b))
            self.widgets.append(pw)
            self.plots.append(p)
            self.bars[c] = bar
            dock = make_dock(core.COMP_NAMES[c], pw, COLORS[c], self.host)
            self.docks[c] = dock
        self._series = None
        self.host.equal_mode = "vertical"
        self.host.order = [self.docks[c] for c in core.COMPONENTS]
        self.host.on_laid_out = self._after_layout
        self.host.arrange = self._arrange
        self.cursor_lines = [pg.InfiniteLine(angle=90, pen=pg.mkPen("#7EB6D8", width=1, style=QtCore.Qt.DotLine),
                                             movable=False) for _ in self.plots]
        self._proxies = []
        for p, ln in zip(self.plots, self.cursor_lines):
            ln.setVisible(False)
            p.addItem(ln)
            self._proxies.append(pg.SignalProxy(p.scene().sigMouseMoved, rateLimit=30,
                                                slot=lambda ev, plot=p: self._mouse(ev, plot)))
            p.scene().sigMouseClicked.connect(lambda ev, plot=p: self._click_pick(ev, plot))
        self.event_items = []
        self.quality_items = []
        self.quality_rows = []
        self.ds = self.proc = None
        self.btn_reset.clicked.connect(self._reset)
        self.btn_zoom.clicked.connect(self._zoom_sel)
        for w in self.chk.values():
            w.stateChanged.connect(self._vis)
        self.norm.stateChanged.connect(lambda: self.refresh(self.ds, self.proc, self.events))
        self.btn_events.stateChanged.connect(lambda: self.refresh(self.ds, self.proc, self.events))
        self.btn_quality.stateChanged.connect(self._mark_quality)
        self.cmap.changed.connect(self._recolor)
        self.events = None
        self.full_res = False
        self._full = {}
        self._ylo, self._yhi = -1.0, 1.0
        self._lod_busy = False
        self._lod_timer = QtCore.QTimer(self)
        self._lod_timer.setSingleShot(True)
        self._lod_timer.timeout.connect(self._apply_lod)
        self.plots[0].getViewBox().sigXRangeChanged.connect(lambda *_: self._lod_timer.start(40))
        self._sync_checks()

    def _after_layout(self):
        if self._series:
            frame_linked_time(self.plots, self._series)

    def _arrange(self):
        docks = [self.docks[c] for c in core.COMPONENTS if self.docks[c].isVisible()]
        if not docks:
            return
        self.host.addDockWidget(QtCore.Qt.TopDockWidgetArea, docks[0])
        for prev, nxt in zip(docks, docks[1:]):
            self.host.splitDockWidget(prev, nxt, QtCore.Qt.Vertical)
        if len(docks) > 1:
            self.host.resizeDocks(docks, [1] * len(docks), QtCore.Qt.Vertical)

    def _sync_checks(self):
        for i, c in enumerate(core.COMPONENTS):
            col = self.cmap.series_color(i, 3).name()
            self.chk[c].setStyleSheet(f"QCheckBox{{color:{col}; font-weight:600;}}")

    def _vis(self):
        for c, w in self.chk.items():
            if not w.isChecked() and self.host.is_full() and self.host._full is self.docks[c]:
                self.host.exit_full()
            self.docks[c].setVisible(w.isChecked())

    def _reset(self):
        self.host.fit_all()

    def _zoom_sel(self):
        r = self.plots[0].getViewBox().viewRange()
        self.plots[0].setXRange(r[0][0], r[0][1], padding=0)

    def _mouse(self, ev, plot):
        pos = ev[0]
        if not plot.sceneBoundingRect().contains(pos) or self.proc is None:
            return
        x = plot.vb.mapSceneToView(pos).x()
        for ln in self.cursor_lines:
            ln.setPos(x)
            ln.setVisible(True)
        i = int(round(x * self.ds.sps))
        if 0 <= i < self.ds.npts:
            u = core.UNITS[self.unit][1]
            bits = []
            for c in core.COMPONENTS:
                v = self.proc[c][i]
                bits.append(f"{c}:未采集" if not np.isfinite(v) else f"{c}:{v:.3g} {u}")
            txt = "  ".join(bits)
            self.info.setText(f"  {fmt_rel(x)}    {txt}")

    def _ensure_picks(self):
        if not hasattr(self, "_pick_lines"):
            self._pick_lines = {}
            self._syncing = False
            self._pick_seq = 0

    def _click_pick(self, ev, plot):
        if not self.btn_pick.isChecked() or self.ds is None:
            return
        if not plot.sceneBoundingRect().contains(ev.scenePos()):
            return
        x = float(plot.vb.mapSceneToView(ev.scenePos()).x())
        if x < 0 or x > self.ds.duration:
            return
        comp = "Z"
        for i, p in enumerate(self.plots):
            if p is plot:
                comp = core.COMPONENTS[i]
                break
        sample = int(round(x * self.ds.sps))
        series = self.proc[comp] if self.proc is not None else self.ds.data[comp]
        if not (0 <= sample < len(series)) or not np.isfinite(series[sample]):
            self.info.setText("  这里没有实测样点，不能拾取。")
            return
        self._ensure_picks()
        idx = int(self._pick_seq)
        self._pick_seq = idx + 1
        self._draw_pick(idx, x)
        self.picked.emit(idx, x, comp)

    def _draw_pick(self, idx, x):
        lines = []
        for p in self.plots:
            line = pg.InfiniteLine(pos=x, angle=90, pen=pg.mkPen("#1A4E78", width=1.2), movable=True)
            line.sigPositionChangeFinished.connect(lambda ln, idx=idx: self._sync_pick(idx, float(ln.value()), ln))
            p.addItem(line)
            lines.append(line)
        self._pick_lines[int(idx)] = lines

    def add_pick_line(self, idx, x):
        self._ensure_picks()
        idx = int(idx)
        if idx in self._pick_lines:
            self._syncing = True
            try:
                for ln in self._pick_lines[idx]:
                    ln.setValue(float(x))
            finally:
                self._syncing = False
            return
        self._draw_pick(idx, float(x))

    def _sync_pick(self, idx, x, source=None):
        if getattr(self, "_syncing", False):
            return
        self._syncing = True
        try:
            for ln in self._pick_lines.get(int(idx), []):
                if ln is not source:
                    ln.setValue(float(x))
        finally:
            self._syncing = False
        self.pick_moved.emit(int(idx), float(x))

    def remove_pick(self, idx):
        if not hasattr(self, "_pick_lines"):
            return
        lines = self._pick_lines.pop(int(idx), [])
        for ln in lines:
            for p in self.plots:
                try:
                    p.removeItem(ln)
                except Exception:
                    pass

    def clear_picks(self):
        if not hasattr(self, "_pick_lines"):
            return
        for idx in list(self._pick_lines):
            self.remove_pick(idx)

    def _bar_moved(self, bar):
        lo, hi = bar.levels()
        self.cmap.note_levels(lo, hi)
        self._recolor()

    def _recolor(self):
        if self.proc is not None:
            self.refresh(self.ds, self.proc, self.events, self.unit)

    def refresh(self, ds, proc, events=None, unit="vel", refit=False):
        self.ds, self.proc, self.events, self.unit = ds, proc, events, unit
        if ds is None:
            return
        t = ds.times()
        u = "归一化" if self.norm.isChecked() else core.UNITS[unit][1]
        cm = self.cmap.colormap()
        self._full = {}
        self._scale = {}
        for i, c in enumerate(core.COMPONENTS):
            y = proc[c]
            if getattr(y, "is_series", False) and y.envelope is not None:
                peak = float(max(np.nanmax(np.abs(y.envelope[1])), np.nanmax(np.abs(y.envelope[2]))))
                self._scale[c] = (1.0 / peak) if self.norm.isChecked() and peak > 0 else 1.0
                shown = y
            else:
                peak = float(np.nanmax(np.abs(y))) if len(y) else 0.0
                self._scale[c] = 1.0
                if self.norm.isChecked() and peak > 0:
                    y = y / peak
                shown = np.asarray(y)
            pair = (t, shown)
            self._full[c] = pair
            self.plots[i]._frame_series = pair
            title = core.COMP_NAMES[c]
            src = proc[c]
            if getattr(src, "is_series", False):
                env = getattr(src, "envelope", None)
                empty = env is not None and not np.isfinite(env[1]).any() and not np.isfinite(env[2]).any()
            else:
                arr = np.asarray(src)
                empty = arr.size == 0 or not np.isfinite(arr).any()
            if empty:
                title += "  ·  该分量未采集"
            add_title(self.plots[i], title, COLORS[c])
        if any(getattr(self._full[c][1], "is_series", False) for c in core.COMPONENTS):
            chunks = []
            for c in core.COMPONENTS:
                env = self._full[c][1].envelope
                sc = self._scale[c]
                chunks.append(env[1] * sc)
                chunks.append(env[2] * sc)
            vals = np.concatenate(chunks)
        else:
            step = 1 if ds.npts < 250000 else max(1, ds.npts // 250000)
            vals = np.concatenate([yy[::step] for _, yy in self._full.values()])
        lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
        if self.cmap.is_diverging() and not self.norm.isChecked():
            lo, hi = self.cmap.levels_or(lo, hi, symmetric=True)
        else:
            lo, hi = self.cmap.levels_or(lo, hi, symmetric=False)
        self._ylo, self._yhi = lo, hi
        self.cmap.show_levels(lo, hi)
        for i, c in enumerate(core.COMPONENTS):
            p = self.plots[i]
            p.setLabel("left", u, **{"color": "#5B93B8", "font-size": "9pt"})
            self.bars[c].blockSignals(True)
            self.bars[c].setColorMap(cm)
            self.bars[c].setLevels((lo, hi))
            self.bars[c].blockSignals(False)
        self._sync_checks()
        self._mark_events()
        self._mark_quality()
        series = [self._full[c] for c in core.COMPONENTS]
        self._series = series
        if refit:
            for p in self.plots:
                p._user_navigated = False
                p._fit_size = None
            frame_linked_time(self.plots, series)
            if self.plots[0].getViewBox().height() < 80:
                QtCore.QTimer.singleShot(200, lambda s=series: frame_linked_time(self.plots, s))
        self._apply_lod()

    def _apply_lod(self):
        """只把当前视野里的采样画出来。放大后仍是原始采样，缩小后保留峰谷。"""
        if self._lod_busy or not self._full:
            return
        self._lod_busy = True
        try:
            vb = self.plots[0].getViewBox()
            (x0, x1), _yr = vb.viewRange()
            if not (np.isfinite(x0) and np.isfinite(x1)) or x1 <= x0:
                return
            span = x1 - x0
            x0 -= span * 0.12
            x1 += span * 0.12
            width = float(vb.width())
            if width < 80:
                width = 1200.0
            # 视野里的点不超过屏幕能分辨的数量。放大到几秒时仍是原始采样。
            cap = 160000 if self.full_res else max(int(width * 4), 16000)
            cm = self.cmap.colormap()
            colorize = self.cmap.by_value.isChecked()
            for i, c in enumerate(core.COMPONENTS):
                x, y = self._full[c]
                if hasattr(x, "locate") and not isinstance(x, np.ndarray):
                    i0 = max(0, int(x.locate(x0)) - 1)
                    i1 = min(len(x), int(x.locate(x1, side="right")) + 1)
                else:
                    i0 = max(0, int(np.searchsorted(x, x0)) - 1)
                    i1 = min(len(x), int(np.searchsorted(x, x1, side="right")) + 1)
                if i1 - i0 < 2:
                    continue
                scale = self._scale.get(c, 1.0)
                if getattr(y, "is_series", False) and y.envelope is not None and i1 - i0 > 1_500_000:
                    xs, ys = _envelope_xy(y, i0, i1, self.ds.sps)
                else:
                    xs, ys = x[i0:i1], np.asarray(y[i0:i1], dtype=np.float64)
                if scale != 1.0:
                    ys = np.asarray(ys, dtype=np.float64) * scale
                if len(xs) > cap:
                    xs, ys = _decim(xs, ys, max_pts=cap)
                if colorize:
                    segs = value_segments(xs, ys, cm, self._ylo, self._yhi, nseg=36)
                else:
                    segs = [(xs, ys, pg.mkPen(self.cmap.series_color(i, 3), width=1.2))]
                paint_curve(self.plots[i], self.segs[c], segs, downsample=False, antialias=False)
        finally:
            self._lod_busy = False

    def _mark_events(self):
        for it in self.event_items:
            for p in self.plots:
                p.removeItem(it)
        self.event_items = []
        if not (self.btn_events.isChecked() and self.events):
            return
        for e in self.events["events"][:300]:
            r = _region(e["on"], e["off"])
            self.event_items.append(r)
            for p in self.plots:
                p.addItem(r)
        for pick in self.events.get("picks", [])[:600]:
            phase = pick.get("phase", "?")
            color = "#1F78C8" if phase == "P" else "#D06A8A"
            confidence = pick.get("confidence")
            label = phase if confidence is None or not np.isfinite(confidence) else f"{phase} {confidence:.2f}"
            line = pg.InfiniteLine(
                pos=pick["time"], angle=90, movable=False,
                pen=pg.mkPen(color, width=1.2, style=QtCore.Qt.DashLine),
                label=label, labelOpts={"color": color, "position": 0.88})
            line.setZValue(20)
            self.event_items.append(line)
            for p in self.plots:
                p.addItem(line)
        for p in self.plots:
            for it in self.event_items:
                if isinstance(it, pg.LinearRegionItem):
                    it.setZValue(-10)

    def set_quality(self, rows):
        self.quality_rows = list(rows or [])
        if self.ds is not None:
            self._mark_quality()

    def _mark_quality(self):
        for item in self.quality_items:
            for plot in self.plots:
                try:
                    plot.removeItem(item)
                except Exception:
                    pass
        self.quality_items = []
        if not self.btn_quality.isChecked():
            return
        colors = {
            "gap": (208, 80, 105, 55), "flat": (201, 150, 46, 48),
            "spike": (230, 120, 55, 58), "clip": (200, 45, 65, 70),
            "step": (125, 90, 190, 50),
        }
        for row in self.quality_rows[:500]:
            begin = float(row["t0"])
            end = begin + max(float(row.get("seconds", 0.0)), 1.0 / self.ds.sps)
            region = _region(begin, end, colors.get(row.get("code"), (90, 184, 230, 42)))
            region.setToolTip(f"{row.get('kind', '质量候选')} · {row.get('comp', '')} · {begin:.3f} s")
            self.quality_items.append(region)
            # 分量异常只画在对应图，时间／三分量共同异常才画到全部图。
            targets = self.plots
            if row.get("comp") in core.COMPONENTS:
                targets = [self.plots[core.COMPONENTS.index(row["comp"])]]
            for plot in targets:
                plot.addItem(region)


# ============================================================================
class SpectrumTab(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.seg = dspin(60, 2, 3600, step=10, dec=0, suffix="s", tip="Welch 分段长度，越长频率分辨率越高")
        self.use_sel = QtWidgets.QCheckBox("仅分析波形选区")
        self.use_sel.setToolTip("勾选后只分析波形页当前显示的时间范围")
        self.btn = _btn("计算频谱")
        self.btn.setObjectName("primary")
        self.smooth = QtWidgets.QCheckBox("Konno-Ohmachi 平滑")
        self.noise = QtWidgets.QCheckBox("叠加 NLNM / NHNM 噪声模型")
        self.noise.setChecked(True)
        self.cmap = CmapControl(("Z", "N", "E"), by_value=False, by_value_text="按数值着色")
        _toolbar(v, [QtWidgets.QLabel("分段长度"), self.seg, self.use_sel, self.smooth, self.noise, self.btn])
        _toolbar(v, [self.cmap])
        self.host = DockHost()
        v.addWidget(self.host, 1)
        w_db = make_plot(False)
        w_asd = make_plot(False)
        self.p_db = w_db.getPlotItem()
        self.p_asd = w_asd.getPlotItem()
        for p in (self.p_db, self.p_asd):
            p.setLogMode(x=True, y=False)
        self.p_asd.setXLink(self.p_db)
        add_title(self.p_db, "加速度功率谱密度（与 Peterson 噪声模型对比）")
        add_title(self.p_asd, "速度振幅谱密度")
        self.p_db.setLabel("left", "dB (m/s²)²/Hz")
        self.p_asd.setLabel("left", "μm/s / √Hz")
        self.p_asd.setLabel("bottom", "频率 (Hz)")
        self.bar_db = attach_colorbar(self.p_db, "dB")
        self.bar_asd = attach_colorbar(self.p_asd, "μm/s/√Hz")
        self.bar_db.sigLevelsChangeFinished.connect(self._bar_moved)
        self.bar_asd.sigLevelsChangeFinished.connect(self._bar_moved)
        self.segs = {c: [] for c in core.COMPONENTS}
        self.segs_asd = {c: [] for c in core.COMPONENTS}
        self.nlnm = self.p_db.plot(pen=pg.mkPen("#8FB4CC", width=1, style=QtCore.Qt.DashLine), name="NLNM")
        self.nhnm = self.p_db.plot(pen=pg.mkPen("#8FB4CC", width=1, style=QtCore.Qt.DashLine), name="NHNM")
        self.dock_db = make_dock("功率谱密度", w_db, "#1F78C8", self.host)
        self.dock_asd = make_dock("速度振幅谱", w_asd, "#2BB8D6", self.host)
        self.host.equal_mode = "vertical"
        self.host.order = [self.dock_db, self.dock_asd]
        self.host.arrange = self._arrange
        self.fill = None
        self.note = QtWidgets.QLabel("")
        self.note.setObjectName("hint")
        v.addWidget(self.note)
        self.btn.clicked.connect(self.run)
        self.smooth.stateChanged.connect(lambda *_: self._redraw())
        self.noise.stateChanged.connect(lambda *_: self._redraw())
        self.cmap.changed.connect(lambda *_: self._redraw())
        self.ds = self.params = None
        self.result = None

    def _arrange(self):
        self.host.addDockWidget(QtCore.Qt.TopDockWidgetArea, self.dock_db)
        self.host.splitDockWidget(self.dock_db, self.dock_asd, QtCore.Qt.Vertical)
        self.host.resizeDocks([self.dock_db, self.dock_asd], [1, 1], QtCore.Qt.Vertical)

    def _bar_moved(self, bar):
        self.cmap.show_levels(*bar.levels())

    def set_data(self, ds, params):
        self._req = getattr(self, "_req", 0) + 1
        self.ds, self.params = ds, params
        self.result = None

    def run(self):
        if not self.ds:
            return
        i0, i1 = core.focus_range(self.ds)
        if self.use_sel.isChecked() and self.range_fn:
            a, b = self.range_fn()
            i0, i1 = max(0, int(a * self.ds.sps)), min(self.ds.npts, int(b * self.ds.sps))
        self.btn.setEnabled(False)
        self.btn.setText("计算中…")
        req = getattr(self, "_req", 0)
        ds, params = self.ds, self.params
        t = Task(core.compute_spectra, ds, params, i0, i1, self.seg.value())
        t.sig.done.connect(lambda r, req=req: self._done(r) if req == getattr(self, "_req", 0) else None)
        t.sig.fail.connect(lambda m, req=req: self._fail(m) if req == getattr(self, "_req", 0) else None)
        self._task = t
        QtCore.QThreadPool.globalInstance().start(t)

    def _fail(self, m):
        self.btn.setEnabled(True)
        self.btn.setText("计算频谱")
        QtWidgets.QMessageBox.warning(self, "频谱计算失败", m)

    def _done(self, res):
        self.btn.setEnabled(True)
        self.btn.setText("计算频谱")
        if res is None:
            QtWidgets.QMessageBox.information(self, "提示", "选区太短，无法计算频谱。")
            return
        self.result = res
        self._redraw(refit=True)

    def _redraw(self, refit=False):
        if not self.result:
            return
        r = self.result
        cm = self.cmap.colormap()
        packed = []
        for i, c in enumerate(core.COMPONENTS):
            f, db = r[c]["f"], np.array(r[c]["db"], copy=True)
            if self.smooth.isChecked():
                m = f > 0
                W = core.ko_matrix(f, f[m], 40)
                db = 10 * np.log10(np.maximum(W @ (10 ** (db / 10)), 1e-30))
                f = f[m]
            else:
                m = f > 0
                f, db = f[m], db[m]
            asd = r[c]["vel_asd"][m] * 1e6 if "vel_asd" in r[c] else None
            packed.append((c, i, f, db, asd))
        dbs = np.concatenate([db for *_, db, _ in packed])
        lo, hi = self.cmap.levels_or(float(np.nanmin(dbs)), float(np.nanmax(dbs)))
        self.cmap.show_levels(lo, hi)
        for c, i, f, db, asd in packed:
            if self.cmap.by_value.isChecked():
                segs = value_segments(f, db, cm, lo, hi, width=1.5)
            else:
                segs = [(f, db, pg.mkPen(self.cmap.series_color(i, 3), width=1.6))]
            paint_curve(self.p_db, self.segs[c], segs)
            if asd is not None:
                if self.cmap.by_value.isChecked():
                    a_lo, a_hi = float(np.nanmin(asd)), float(np.nanmax(asd))
                    segs_a = value_segments(f, asd, cm, *self.cmap.levels_or(a_lo, a_hi), width=1.5)
                else:
                    segs_a = [(f, asd, pg.mkPen(self.cmap.series_color(i, 3), width=1.6))]
                paint_curve(self.p_asd, self.segs_asd[c], segs_a)
        self.bar_db.blockSignals(True)
        self.bar_db.setColorMap(cm)
        self.bar_db.setLevels((lo, hi))
        self.bar_db.blockSignals(False)
        self.bar_asd.blockSignals(True)
        self.bar_asd.setColorMap(cm)
        if packed and packed[0][4] is not None:
            all_asd = np.concatenate([a for *_, a in packed if a is not None])
            self.bar_asd.setLevels(self.cmap.levels_or(float(all_asd.min()), float(all_asd.max()))
                                   if not self.cmap.lock.isChecked() else (lo, hi))
        self.bar_asd.blockSignals(False)
        self.p_db.setLabel("left", r["Z"]["unit"])
        show = self.noise.isChecked() and "vel_asd" in r["Z"]
        self.nlnm.setVisible(show)
        self.nhnm.setVisible(show)
        if show:
            (fn, dn), (fh, dh) = core.nlnm_nhnm()
            self.nlnm.setData(fn, dn)
            self.nhnm.setData(fh, dh)
        self.note.setText("  灰虚线为 Peterson (1993) 全球低/高噪声模型。曲线整体越低，台址越安静。"
                          " 频谱只反映所选时段的平均水平。")
        if refit:
            stick_fit([self.p_db, self.p_asd])
        else:
            self.host.schedule_fit()
    range_fn = None


# ============================================================================
class SpecgramTab(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.comp = combo([("垂直向 Z", "Z"), ("北南向 N", "N"), ("东西向 E", "E")])
        self.win = dspin(10, 0.5, 600, step=1, dec=1, suffix="s", tip="时窗越长，频率分辨率越高、时间分辨率越低")
        self.fmax = dspin(40, 1, 1000, step=5, dec=1, suffix="Hz")
        self.btn = _btn("计算时频谱")
        self.btn.setObjectName("primary")
        self.cmap = CmapControl((), by_value=True, by_value_text="按数值着色")
        self.cmap.by_value.setVisible(False)
        _toolbar(v, [QtWidgets.QLabel("分量"), self.comp, QtWidgets.QLabel("时窗"), self.win,
                     QtWidgets.QLabel("最高频率"), self.fmax, self.btn])
        _toolbar(v, [self.cmap])
        self.host = DockHost()
        v.addWidget(self.host, 1)
        pw = make_plot(time_axis=True)
        self.plot = pw.getPlotItem()
        add_title(self.plot, "时频谱（能量随时间与频率的分布）")
        self.img = pg.ImageItem()
        self.img.setAutoDownsample(True)
        self.plot.addItem(self.img)
        self.bar = attach_colorbar(self.plot, "dB")
        self.bar.setImageItem(self.img)
        self.plot.setLabel("left", "频率 (Hz)")
        self.dock = make_dock("时频谱", pw, "#1F78C8", self.host)
        self.host.arrange = self._arrange
        self._S = None
        self.ds = self.params = self.proc = None
        self.btn.clicked.connect(self.run)
        self.cmap.changed.connect(self._apply_cmap)
        self.bar.sigLevelsChangeFinished.connect(self._bar_moved)

    def _arrange(self):
        d = self.dock
        d.setFloating(False)
        d.show()
        self.host.addDockWidget(QtCore.Qt.TopDockWidgetArea, d)
        if self.host.height() > 80:
            self.host.resizeDocks([d], [self.host.height()], QtCore.Qt.Vertical)

    def _bar_moved(self, _bar=None):
        self.cmap.note_levels(*self.bar.levels())

    def _apply_cmap(self):
        cm = self.cmap.colormap()
        self.bar.blockSignals(True)
        self.bar.setColorMap(cm)
        if self.cmap.lock.isChecked():
            self.bar.setLevels((self.cmap.vmin.value(), self.cmap.vmax.value()))
        self.bar.blockSignals(False)

    def set_data(self, ds, params, proc):
        self._req = getattr(self, "_req", 0) + 1
        self.ds, self.params, self.proc = ds, params, proc

    def run(self):
        if not self.ds:
            return
        self.btn.setEnabled(False)
        c = self.comp.currentData()
        source = self.proc[c] if self.proc else self.ds.data[c]
        i0, i1 = core.focus_range(self.ds)
        off = i0 / float(self.ds.sps)
        sps = float(self.ds.sps)
        win = float(self.win.value())
        unit = core.UNITS[self.params.unit][1] if self.params is not None else ""
        req = getattr(self, "_req", 0)
        from . import longrec
        t = Task(longrec.spectrogram, source, sps, win, 0.75, i0, i1)
        t.sig.done.connect(lambda r, c=c, off=off, unit=unit, req=req: self._done(r, c, off, unit) if req == getattr(self, "_req", 0) else None)
        t.sig.fail.connect(lambda m, req=req: self._fail(m) if req == getattr(self, "_req", 0) else None)
        self._task = t
        QtCore.QThreadPool.globalInstance().start(t)

    def _fail(self, m):
        self.btn.setEnabled(True)
        QtWidgets.QMessageBox.warning(self, "时频谱计算失败", m)

    def _done(self, res, comp, offset=0.0, unit=None):
        self.btn.setEnabled(True)
        note = ""
        if len(res) == 4:
            f, t, S, note = res
        else:
            f, t, S = res
        t = np.asarray(t, dtype=float) + float(offset)
        m = f <= self.fmax.value()
        S = S[m]
        if S.size == 0 or t.size == 0:
            QtWidgets.QMessageBox.information(self, "时频谱", "当前频率范围内没有有效频率。")
            return
        pooled = bool(note)
        if S.shape[1] > 2400:
            pooled = True
            step = int(np.ceil(S.shape[1] / 2400))
            n = (S.shape[1] // step) * step
            if n >= step:
                block = S[:, :n].reshape(S.shape[0], -1, step)
                with np.errstate(all="ignore"):
                    S = np.nanmax(block, axis=2)
                t = t[:n].reshape(-1, step)[:, step // 2]
        finite = S[np.isfinite(S)]
        if finite.size == 0:
            QtWidgets.QMessageBox.information(self, "时频谱", "当前时间范围没有足够长度的有效记录。")
            return
        self._S = S
        self.img.setImage(S.T, autoLevels=False)
        plo, phi = [float(x) for x in np.percentile(finite, [5, 99])]
        if not np.isfinite(plo) or not np.isfinite(phi) or phi <= plo:
            plo, phi = (plo if np.isfinite(plo) else 0.0), (plo if np.isfinite(plo) else 0.0) + 1.0
        lo, hi = self.cmap.levels_or(plo, phi)
        self.cmap.show_levels(lo, hi)
        self.bar.blockSignals(True)
        self.bar.setColorMap(self.cmap.colormap())
        self.bar.setLevels((lo, hi))
        self.bar.blockSignals(False)
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
        if not np.isfinite(dt) or dt <= 0:
            dt = 1.0
        ff = f[m]
        df = float(ff[1] - ff[0]) if len(ff) > 1 else 1.0
        if not np.isfinite(df) or df <= 0:
            df = 1.0
        self.img.setRect(QtCore.QRectF(
            float(t[0]) - dt / 2.0, float(ff[0]) - df / 2.0,
            float(t[-1] - t[0]) + dt, float(ff[-1] - ff[0]) + df))
        if unit is None and self.params is not None:
            unit = core.UNITS[self.params.unit][1]
        title = f"时频谱 · {core.COMP_NAMES[comp]}"
        if unit:
            title += f" · dB re ({unit})²/Hz"
        if pooled:
            title += " · 最大能量显示"
        add_title(self.plot, title)
        stick_fit([self.plot])


# ============================================================================
class EventTab(QtWidgets.QWidget):
    jump = QtCore.pyqtSignal(float)
    result_ready = QtCore.pyqtSignal(object)

    def __init__(self):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.method = combo([("STA/LTA", "sta"), ("机器学习拾取（SeisBench）", "ml")])
        self.comp = combo([("垂直向 Z", "Z"), ("北南向 N", "N"), ("东西向 E", "E")])
        self.fmin = dspin(1.0, 0.01, 100, step=0.5, dec=2, suffix="Hz")
        self.fmax = dspin(20.0, 0.1, 1000, step=1, dec=1, suffix="Hz")
        self.sta = dspin(1.0, 0.05, 60, step=0.5, dec=2, suffix="s", tip="短时窗：事件本身的持续时间量级")
        self.lta = dspin(30.0, 1, 3600, step=5, dec=1, suffix="s", tip="长时窗：背景噪声的估计时长，应远大于 STA")
        self.on = dspin(3.5, 1.1, 100, step=0.5, dec=1, tip="触发阈值：比值超过它判定事件开始")
        self.off = dspin(1.5, 1.0, 50, step=0.1, dec=1, tip="结束阈值：比值回落到它以下判定事件结束，需小于触发阈值")
        self.mindur = dspin(1.0, 0, 600, step=0.5, dec=1, suffix="s")
        self.ml_model = combo([("EQTransformer", "EQTransformer"), ("PhaseNet", "PhaseNet")],
                              "EQTransformer 输出事件区间和 P/S 到时；PhaseNet 输出 P/S 到时。两者都使用 INSTANCE 预训练权重。")
        self.p_thr = dspin(0.10, 0.01, 0.99, step=0.05, dec=2, tip="P 到时概率峰的保留阈值")
        self.s_thr = dspin(0.10, 0.01, 0.99, step=0.05, dec=2, tip="S 到时概率峰的保留阈值")
        self.det_thr = dspin(0.30, 0.01, 0.99, step=0.05, dec=2, tip="EQTransformer 事件概率阈值；PhaseNet 不输出事件区间")
        self.btn = _btn("检测事件")
        self.btn.setObjectName("primary")
        _toolbar(v, [QtWidgets.QLabel("方法"), self.method, QtWidgets.QLabel("分量"), self.comp,
                     QtWidgets.QLabel("频带"), self.fmin, QtWidgets.QLabel("~"), self.fmax, self.btn])
        self.sta_bar = _toolbar(v, [QtWidgets.QLabel("STA"), self.sta, QtWidgets.QLabel("LTA"), self.lta,
                                    QtWidgets.QLabel("触发"), self.on, QtWidgets.QLabel("结束"), self.off,
                                    QtWidgets.QLabel("最短时长"), self.mindur])
        self.ml_bar = _toolbar(v, [QtWidgets.QLabel("模型"), self.ml_model,
                                   QtWidgets.QLabel("P 阈值"), self.p_thr, QtWidgets.QLabel("S 阈值"), self.s_thr,
                                   QtWidgets.QLabel("事件阈值"), self.det_thr])
        self.ml_bar.setVisible(False)
        self.gl = pg.GraphicsLayoutWidget()
        self.gl.setMaximumHeight(280)
        v.addWidget(self.gl)
        self.p_cft = time_plot(self.gl, 0, ylabel="STA/LTA")
        add_title(self.p_cft, "特征函数（短时平均 / 长时平均）")
        self.cft_curve = self.p_cft.plot(pen=pg.mkPen("#3D9AE3", width=1.2))
        self.prob_curves = {
            "P": self.p_cft.plot(pen=pg.mkPen("#1F78C8", width=1.2), name="P"),
            "S": self.p_cft.plot(pen=pg.mkPen("#D06A8A", width=1.2), name="S"),
            "Detection": self.p_cft.plot(pen=pg.mkPen("#2AA198", width=1.2), name="Detection"),
        }
        self.line_on = pg.InfiniteLine(angle=0, pen=pg.mkPen(C_BAD, width=1, style=QtCore.Qt.DashLine), movable=False)
        self.line_off = pg.InfiniteLine(angle=0, pen=pg.mkPen(C_WARN, width=1, style=QtCore.Qt.DashLine), movable=False)
        self.p_cft.addItem(self.line_on)
        self.p_cft.addItem(self.line_off)
        self.table = make_table(["#", "开始", "结束", "时长 (s)", "峰值", "水平峰值", "零交叉 (Hz)", "频谱主频 (Hz)", "最大比值"])
        self.table.cellDoubleClicked.connect(self._dbl)
        v.addWidget(self.table, 1)
        self.btn_accept = _btn("接受选中")
        self.btn_reject = _btn("拒绝选中")
        self.btn_edit_pick = _btn("修改 P/S 到时…")
        self.btn_delete = _btn("删除选中")
        self.btn_review_save = _btn("保存复核 JSON…")
        self.review_bar = _toolbar(v, [self.btn_accept, self.btn_reject, self.btn_edit_pick,
                                       self.btn_delete, self.btn_review_save])
        self.note = QtWidgets.QLabel("  双击表格行可在波形页定位该事件。红色虚线为触发阈值，橙色为结束阈值。")
        self.note.setObjectName("hint")
        self.note.setWordWrap(True)
        v.addWidget(self.note)
        self.btn.clicked.connect(self.run)
        self.method.currentIndexChanged.connect(self._method_changed)
        self.ml_model.currentIndexChanged.connect(self._model_changed)
        self.ds = self.params = None
        self.result = None
        self.unit = "vel"
        self._jump_times = []
        self._entries = []
        self.pick_items = []
        self.btn_accept.clicked.connect(lambda: self._set_review_status("accepted"))
        self.btn_reject.clicked.connect(lambda: self._set_review_status("rejected"))
        self.btn_delete.clicked.connect(self._delete_selected)
        self.btn_edit_pick.clicked.connect(self._edit_selected_pick)
        self.btn_review_save.clicked.connect(self._save_review)
        self.p_cft._fit_full_x = True

    def showEvent(self, event):
        super().showEvent(event)
        if self.result is not None:
            QtCore.QTimer.singleShot(0, lambda: fit_plot(self.p_cft))

    def set_data(self, ds, params):
        self._req = getattr(self, "_req", 0) + 1
        self.ds, self.params = ds, params

    def _method_changed(self):
        is_ml = self.method.currentData() == "ml"
        self.sta_bar.setVisible(not is_ml)
        self.ml_bar.setVisible(is_ml)
        self.comp.setEnabled(not is_ml)
        self.fmin.setEnabled(not is_ml)
        self.fmax.setEnabled(not is_ml)
        self._model_changed(clear=False)
        self.clear_result()

    def _model_changed(self, _index=0, clear=True):
        self.det_thr.setEnabled(self.ml_model.currentData() == "EQTransformer")
        if clear and getattr(self, "result", None) is not None:
            self.clear_result()

    def _busy(self, on, text="检测事件"):
        if not on and self.method.currentData() == "ml":
            text = "开始拾取"
        self.btn.setEnabled(not on)
        self.btn.setText("拾取中…" if on and self.method.currentData() == "ml" else
                         "检测中…" if on else text)
        self.method.setEnabled(not on)
        self.ml_model.setEnabled(not on)

    def run(self):
        if not self.ds:
            return
        if self.method.currentData() == "ml":
            self._run_ml()
        else:
            self._run_sta()

    def _run_sta(self):
        if self.on.value() <= self.off.value():
            QtWidgets.QMessageBox.information(self, "参数有误", "触发阈值必须大于结束阈值。")
            return
        self._busy(True)
        kw = dict(fmin=self.fmin.value(), fmax=self.fmax.value(), sta=self.sta.value(), lta=self.lta.value(),
                  thr_on=self.on.value(), thr_off=self.off.value(), min_dur=self.mindur.value(),
                  comp=self.comp.currentData())
        i0, i1 = core.focus_range(self.ds)
        ds, params = self.ds, self.params
        req = getattr(self, "_req", 0)
        t = Task(lambda: core.detect_events(ds, params, start_index=i0, end_index=i1, **kw))
        self._start(t, req)

    def _run_ml(self):
        self._busy(True)
        i0, i1 = core.focus_range(self.ds)
        ds, params = self.ds, self.params
        req = getattr(self, "_req", 0)
        name = self.ml_model.currentData()
        thresholds = (self.p_thr.value(), self.s_thr.value(), self.det_thr.value())
        t = None

        def job():
            return ml_pick.detect_events(
                ds, params, model_name=name, weights=ml_pick.MODELS[name]["weights"],
                p_threshold=thresholds[0], s_threshold=thresholds[1],
                detection_threshold=thresholds[2], start_index=i0, end_index=i1,
                progress=t.sig.progress.emit)

        t = Task(job)
        self._start(t, req)

    def _start(self, t, req):
        t.sig.done.connect(lambda r, req=req: self._done(r) if req == getattr(self, "_req", 0) else None)
        t.sig.fail.connect(lambda m, req=req: self._fail(m) if req == getattr(self, "_req", 0) else None)
        self._task = t
        QtCore.QThreadPool.globalInstance().start(t)

    def _fail(self, m):
        self._busy(False)
        QtWidgets.QMessageBox.warning(self, "事件检测 / 拾取失败", m)

    def _prepare_review(self, res):
        """首次显示时建立稳定 ID、审核状态和原值；后续重绘不覆盖人工历史。"""
        for kind, key in (("E", "events"), ("P", "picks")):
            for index, item in enumerate(res.get(key, []) or [], 1):
                item.setdefault("id", f"{kind}{index:04d}")
                item.setdefault("status", "candidate")
                item.setdefault("history", [])
                if key == "picks":
                    item.setdefault("original_time", item.get("time"))
                else:
                    item.setdefault("original_on", item.get("on"))
                    item.setdefault("original_off", item.get("off"))
                    item.setdefault("original_peak_t", item.get("peak_t"))

    def _done(self, res):
        self._busy(False)
        self._prepare_review(res)
        self.result = res
        if res.get("kind") == "ml":
            self._done_ml(res)
        else:
            self._done_sta(res)
        self.p_cft._fit_full_x = True
        self.p_cft._user_navigated = False
        self.p_cft._fit_size = None
        fit_plot(self.p_cft, force=True)
        self.result_ready.emit(res)

    def _clear_plot(self):
        self.cft_curve.setData([], [])
        for curve in self.prob_curves.values():
            curve.setData([], [])
        for item in self.pick_items:
            self.p_cft.removeItem(item)
        self.pick_items = []

    def _done_sta(self, res):
        self._clear_plot()
        self.p_cft.setLabel("left", "STA/LTA")
        add_title(self.p_cft, "特征函数（短时平均 / 长时平均）")
        self.table.setColumnCount(10)
        self.table.setHorizontalHeaderLabels(
            ["#", "开始", "结束", "时长 (s)", "峰值", "水平峰值", "零交叉 (Hz)", "频谱主频 (Hz)", "最大比值", "审核"])
        t = res["cft_t"] if res.get("cft_t") is not None else np.arange(len(res["cft"])) / self.ds.sps
        self.cft_curve.setData(*_decim(t, res["cft"], max_pts=24000))
        self.cft_curve.setClipToView(True)
        self.cft_curve.setDownsampling(auto=True, method="peak")
        self.cft_curve.opts["antialias"] = False
        self.line_on.setVisible(True)
        self.line_off.setVisible(True)
        self.line_on.setPos(self.on.value())
        self.line_off.setPos(self.off.value())
        u = res["events"][0].get("unit_name") if res["events"] else core.UNITS[self.params.unit][1]
        rows = []
        self._jump_times = []
        self._entries = []
        for i, e in enumerate(res["events"], 1):
            ph = e.get("peak_h")
            ph_txt = "不可用" if ph is None or not np.isfinite(ph) else f"{ph:.3g} {e.get('unit_name') or u}"
            fft = e.get("fdom_fft")
            fft_txt = "不可用" if fft is None or not np.isfinite(fft) else f"{fft:.2f}"
            comp = e.get("component") or ""
            rows.append([i, fmt_rel(e["on"]), fmt_rel(e["off"]), f"{e['duration']:.2f}",
                         f"{comp} {e['peak']:.3g} {e.get('unit_name') or u}", ph_txt,
                         f"{e['fdom']:.2f}", fft_txt,
                         "不可用" if not np.isfinite(e.get("ratio", np.nan)) else f"{e['ratio']:.2f}",
                         self._status_text(e.get("status"))])
            self._jump_times.append(e["peak_t"])
            self._entries.append(("events", i - 1))
        fill_table(self.table, rows)
        extra = "结果已到 10 万条上限，后面的候选没有写入。" if res.get("truncated") else ""
        self.note.setText(
            f"  检测到 {len(res['events'])} 个候选，只来自当前分析范围。零交叉和频谱主频是两列，峰值前的字母是实际检测分量。未审核前不是天然地震。{extra}"
        )

    def _probability_xy(self, res, phase):
        series = res.get("probabilities", {}).get(phase, [])
        if not series:
            return np.array([]), np.array([])
        cap = max(1200, 24000 // len(series))
        xs, ys = [], []
        for t, y in series:
            t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
            good = np.isfinite(t) & np.isfinite(y)
            t, y = t[good], y[good]
            if len(t) < 2:
                continue
            t, y = _decim(t, y, max_pts=cap)
            xs.extend((t, np.array([np.nan])))
            ys.extend((y, np.array([np.nan])))
        if not xs:
            return np.array([]), np.array([])
        return np.concatenate(xs), np.concatenate(ys)

    def _done_ml(self, res):
        self._clear_plot()
        self.p_cft.setLabel("left", "概率")
        curve_title = "P / S / 事件概率" if res["model"] == "EQTransformer" else "P / S 概率（无事件区间输出）"
        add_title(self.p_cft, f"{res['model']} · {curve_title}（INSTANCE 权重）")
        self.table.setColumnCount(9)
        self.table.setHorizontalHeaderLabels(
            ["#", "类型", "开始 / 到时", "结束", "时长 (s)", "置信度", "模型", "权重", "审核"])
        for phase, curve in self.prob_curves.items():
            curve.setData(*self._probability_xy(res, phase))
            curve.setClipToView(True)
            curve.setDownsampling(auto=False)
            curve.opts["antialias"] = False
        self.line_off.setVisible(False)
        self.line_on.setVisible(res["model"] == "EQTransformer")
        self.line_on.setPos(res["thresholds"]["detection"] or 0.3)
        entries = [(e["on"], "事件", e, ("events", i)) for i, e in enumerate(res["events"])]
        entries += [(p["time"], p["phase"], p, ("picks", i)) for i, p in enumerate(res["picks"])]
        entries.sort(key=lambda item: (item[0], item[1]))
        rows, self._jump_times, self._entries = [], [], []
        for i, (_t, kind, item, entry) in enumerate(entries, 1):
            confidence = item.get("confidence")
            conf_txt = "—" if confidence is None or not np.isfinite(confidence) else f"{confidence:.3f}"
            if kind == "事件":
                start, end, duration = fmt_rel(item["on"]), fmt_rel(item["off"]), f"{item['duration']:.2f}"
                jump_t = item["peak_t"]
            else:
                start, end, duration = fmt_rel(item["time"]), "—", "—"
                jump_t = item["time"]
            rows.append([i, kind, start, end, duration, conf_txt, res["model"], res["weights"],
                         self._status_text(item.get("status"))])
            self._jump_times.append(jump_t)
            self._entries.append(entry)
            if kind in ("P", "S") and len(self.pick_items) < 600:
                color = "#1F78C8" if kind == "P" else "#D06A8A"
                line = pg.InfiniteLine(pos=jump_t, angle=90, movable=False,
                                       pen=pg.mkPen(color, width=1, style=QtCore.Qt.DashLine),
                                       label=kind, labelOpts={"color": color, "position": 0.9})
                self.p_cft.addItem(line)
                self.pick_items.append(line)
        fill_table(self.table, rows)
        npick = sum(p["phase"] == "P" for p in res["picks"])
        ns = sum(p["phase"] == "S" for p in res["picks"])
        skipped = res.get("skipped_segments", 0)
        skip_txt = f"，跳过 {skipped} 个过短连续段" if skipped else ""
        self.note.setText(
            f"  {res['model']}：{len(res['events'])} 个事件候选，P {npick} 个、S {ns} 个；"
            f"处理 {res['processed_segments']} 个完整三分量连续段{skip_txt}。"
            "蓝/红/绿线分别为 P/S/事件概率，竖虚线为到时。首次使用需下载权重；结果仍需人工审核。"
        )

    @staticmethod
    def _status_text(status):
        return {"candidate": "候选", "accepted": "已接受", "rejected": "已拒绝"}.get(status, status or "候选")

    def _selected_entries(self):
        if not self.result:
            return []
        rows = sorted({index.row() for index in self.table.selectionModel().selectedRows()})
        return [self._entries[row] for row in rows if 0 <= row < len(self._entries)]

    def _history(self, item, action, **extra):
        entry = {"action": action, "at_utc": QtCore.QDateTime.currentDateTimeUtc().toString(QtCore.Qt.ISODate)}
        entry.update(extra)
        item.setdefault("history", []).append(entry)

    def _refresh_review(self):
        if not self.result:
            return
        if self.result.get("kind") == "ml":
            self._done_ml(self.result)
        else:
            self._done_sta(self.result)
        self.result_ready.emit(self.result)

    def _set_review_status(self, status):
        entries = self._selected_entries()
        if not entries:
            QtWidgets.QMessageBox.information(self, "人工复核", "请先选择一行或多行结果。")
            return
        for key, index in entries:
            item = self.result[key][index]
            old = item.get("status", "candidate")
            item["status"] = status
            self._history(item, "status", previous=old, status=status)
        self._refresh_review()

    def _delete_selected(self):
        entries = self._selected_entries()
        if not entries:
            QtWidgets.QMessageBox.information(self, "人工复核", "请先选择要删除的候选。")
            return
        # 分别倒序删除，避免索引在列表变化后错位。原文件和其他台站结果不受影响。
        for key in {key for key, _index in entries}:
            indices = sorted((index for k, index in entries if k == key), reverse=True)
            for index in indices:
                self.result[key].pop(index)
        self._refresh_review()

    def _edit_selected_pick(self):
        entries = [entry for entry in self._selected_entries() if entry[0] == "picks"]
        if len(entries) != 1:
            QtWidgets.QMessageBox.information(self, "修改到时", "请选择且只选择一条 P/S 到时。事件区间请通过接受或拒绝处理。")
            return
        key, index = entries[0]
        item = self.result[key][index]
        value, ok = QtWidgets.QInputDialog.getDouble(
            self, "修改到时", "相对当前记录起点的秒数：", float(item["time"]), 0.0,
            float(self.ds.duration) if self.ds else 1e12, 6)
        if not ok or float(value) == float(item["time"]):
            return
        old = float(item["time"])
        item.setdefault("original_time", old)
        item["time"] = float(value)
        item["peak_t"] = float(value)
        item["review_edited"] = True
        self._history(item, "move", previous_time=old, time=float(value))
        self._refresh_review()

    def _save_review(self):
        if not self.result:
            QtWidgets.QMessageBox.information(self, "复核保存", "当前没有检测结果。")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "保存人工复核", "event_review.json", "JSON (*.json)")
        if not path:
            return
        try:
            review.save_review(path, self.result, self.ds)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "复核保存", str(exc))
            return
        self.note.setText(f"复核结果已保存：{path}。概率曲线未重复写入，原始到时和修改历史已保留。")

    def clear_result(self):
        self._busy(False)
        self.result = None
        self._jump_times = []
        self._entries = []
        fill_table(self.table, [])
        self._clear_plot()
        self.line_on.setVisible(False)
        self.line_off.setVisible(False)
        if self.method.currentData() == "ml":
            self.note.setText("  机器学习使用 Z/N/E 三分量与 INSTANCE 预训练权重。首次运行需联网；缺口不会填零参与推理。")
        else:
            self.note.setText("  分析范围或台站已更换。请重新检测。原先的候选不会留在报告里。")

    def _dbl(self, row, col):
        if self.result and 0 <= row < len(self._jump_times):
            self.jump.emit(self._jump_times[row])


# ============================================================================
class HVTab(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.win = dspin(40, 2, 3600, step=5, dec=0, suffix="s", tip="每个谱估计窗口的长度，需满足 f0 > 10/窗长")
        self.overlap = dspin(0, 0, 90, step=5, dec=0, suffix="%", tip="窗口重叠率，0 表示不重叠")
        self.fmin = dspin(0.3, 0.01, 100, step=0.1, dec=2, suffix="Hz")
        self.fmax = dspin(25, 0.1, 500, step=1, dec=1, suffix="Hz")
        self.kob = dspin(40, 5, 100, step=5, dec=0, tip="Konno-Ohmachi 平滑系数 b，40 为常用值，越大越尖锐")
        self.combine = combo([("二次平均 √((N²+E²)/2)", "quadratic"), ("几何平均 √(N·E)", "geometric"),
                              ("仅北向 N", "N"), ("仅东向 E", "E")], "水平分量的合成方式")
        self.anti = QtWidgets.QCheckBox("反触发剔除瞬态")
        self.anti.setChecked(True)
        self.anti.setToolTip("用 STA/LTA 剔除含瞬态事件（车辆、脚步、地震）的窗口，保证谱比代表环境噪声")
        self.sta_max = dspin(2.5, 1.1, 20, step=0.1, dec=1, tip="窗口内 STA/LTA 最大值超过此值则剔除")
        self.vs = dspin(250, 50, 4000, step=10, dec=0, suffix="m/s", tip="覆盖层剪切波速假设值，用于估算厚度 H=Vs/(4f0)")
        self.btn = _btn("计算 H/V")
        self.btn.setObjectName("primary")
        self.cmap = CmapControl(("Z", "N", "E"), by_value=False, by_value_text="振幅谱按数值着色")
        _toolbar(v, [QtWidgets.QLabel("窗长"), self.win, QtWidgets.QLabel("重叠"), self.overlap,
                     QtWidgets.QLabel("频带"), self.fmin, QtWidgets.QLabel("~"), self.fmax,
                     QtWidgets.QLabel("平滑 b"), self.kob])
        _toolbar(v, [QtWidgets.QLabel("水平合成"), self.combine, self.anti, QtWidgets.QLabel("剔除阈值"),
                     self.sta_max, QtWidgets.QLabel("假设 Vs"), self.vs, self.btn])
        _toolbar(v, [self.cmap])

        self.host = DockHost()
        v.addWidget(self.host, 1)
        w_hv, w_win, w_sp = make_plot(False), make_plot(False), make_plot(False)
        self.p_hv, self.p_win, self.p_sp = w_hv.getPlotItem(), w_win.getPlotItem(), w_sp.getPlotItem()
        for p in (self.p_hv, self.p_win, self.p_sp):
            p.setLogMode(x=True, y=False)
        self.p_hv.setLogMode(x=True, y=True)
        add_title(self.p_hv, "H/V 谱比（色标区分各窗口，粗线为几何平均 ±1σ）")
        add_title(self.p_win, "各窗口卓越频率分布")
        add_title(self.p_sp, "三分量傅里叶振幅谱（几何平均）")
        self.p_hv.setLabel("left", "H/V")
        self.p_hv.setLabel("bottom", "频率 (Hz)")
        self.p_win.setLabel("left", "窗口数")
        self.p_win.setLabel("bottom", "f0 (Hz)")
        self.p_sp.setLabel("left", "振幅")
        self.p_sp.setLabel("bottom", "频率 (Hz)")
        self.p_sp.setXLink(self.p_hv)
        self.hv_mean = self.p_hv.plot(pen=pg.mkPen("#1F78C8", width=2.2))
        self.hv_up = self.p_hv.plot(pen=pg.mkPen("#5BB6E8", width=1, style=QtCore.Qt.DashLine))
        self.hv_dn = self.p_hv.plot(pen=pg.mkPen("#5BB6E8", width=1, style=QtCore.Qt.DashLine))
        self.hv_fill = pg.FillBetweenItem(self.hv_dn, self.hv_up, brush=pg.mkBrush(91, 182, 232, 50))
        self.p_hv.addItem(self.hv_fill)
        self.f0_line = pg.InfiniteLine(angle=90, pen=pg.mkPen("#1A6FBE", width=1.1, style=QtCore.Qt.DashLine),
                                       movable=False, label="f0", labelOpts={"color": "#1A6FBE", "position": 0.92})
        self.p_hv.addItem(self.f0_line)
        self.a2_line = pg.InfiniteLine(angle=0, pen=pg.mkPen("#A9D4EA", width=1, style=QtCore.Qt.DotLine), movable=False)
        self.p_hv.addItem(self.a2_line)
        self.sp_curves = {c: self.p_sp.plot(pen=pg.mkPen(COLORS[c], width=1.6), name=c) for c in core.COMPONENTS}
        self.bar_hv = attach_colorbar(self.p_hv, "窗口")
        self.bar_win = attach_colorbar(self.p_win, "f0 (Hz)")
        self.bar_sp = attach_colorbar(self.p_sp, "振幅")
        for b in (self.bar_hv, self.bar_win, self.bar_sp):
            b.sigLevelsChangeFinished.connect(lambda bar=b: self._bar_moved(bar))
        self.win_curves = []
        self.hist = None
        self.sp_segs = {c: [] for c in core.COMPONENTS}
        self.dock_hv = make_dock("H/V 谱比", w_hv, "#1F78C8", self.host)
        self.dock_hist = make_dock("卓越频率分布", w_win, "#2BB8D6", self.host)
        self.dock_sp = make_dock("三分量振幅谱", w_sp, "#6B8CDE", self.host)
        self.host.arrange = self._arrange

        self.cards_box = QtWidgets.QWidget()
        cg = QtWidgets.QGridLayout(self.cards_box)
        cg.setContentsMargins(6, 4, 6, 4)
        self.card_f0 = Card("卓越频率 f0")
        self.card_a0 = Card("峰值幅度 A0")
        self.card_h = Card("覆盖层厚度估计")
        self.card_q = Card("SESAME 可靠性")
        for i, c in enumerate((self.card_f0, self.card_a0, self.card_h, self.card_q)):
            cg.addWidget(c, i // 2, i % 2)
        self.crit = make_table(["类别", "判据", "结果", "数值"])
        self.dock_cards = make_dock("结果", self.cards_box, "#3D9AE3", self.host)
        self.dock_crit = make_dock("SESAME 判据", self.crit, "#6B8CDE", self.host)
        self.note = QtWidgets.QLabel("")
        self.note.setObjectName("hint")
        self.note.setWordWrap(True)
        v.addWidget(self.note)
        self.btn.clicked.connect(self.run)
        self.vs.valueChanged.connect(self._recompute_h)
        self.cmap.changed.connect(self._recolor)
        self.ds = self.params = None
        self.result = None

    def _arrange(self):
        h = self.host
        docks = (self.dock_hv, self.dock_hist, self.dock_sp, self.dock_cards, self.dock_crit)
        for d in docks:
            d.setFloating(False)
            d.show()
        h.addDockWidget(QtCore.Qt.TopDockWidgetArea, self.dock_hv)
        h.splitDockWidget(self.dock_hv, self.dock_hist, QtCore.Qt.Horizontal)
        h.addDockWidget(QtCore.Qt.BottomDockWidgetArea, self.dock_sp)
        h.splitDockWidget(self.dock_sp, self.dock_cards, QtCore.Qt.Vertical)
        h.splitDockWidget(self.dock_cards, self.dock_crit, QtCore.Qt.Horizontal)
        cw = h.centralWidget()
        if cw is not None:
            cw.setMaximumSize(0, 0)
        H, W = h.height(), h.width()
        if H < 80 or W < 80:
            n = getattr(self, "_hv_tries", 0) + 1
            self._hv_tries = n
            if n <= 20:
                QtCore.QTimer.singleShot(120, self._arrange)
            return
        self._hv_tries = 0
        top = max(140, int(H * 0.46))
        mid = max(110, int(H * 0.30))
        bot = max(100, H - top - mid)
        sized = ((self.dock_hv, top), (self.dock_hist, top), (self.dock_sp, mid),
                 (self.dock_cards, bot), (self.dock_crit, bot))
        for d, mh in sized:
            d.setMinimumHeight(mh)
        h.resizeDocks([self.dock_hv, self.dock_sp, self.dock_cards], [top, mid, bot], QtCore.Qt.Vertical)
        h.resizeDocks([self.dock_hv, self.dock_hist], [int(W * 0.62), int(W * 0.38)], QtCore.Qt.Horizontal)
        h.resizeDocks([self.dock_cards, self.dock_crit], [int(W * 0.58), int(W * 0.42)], QtCore.Qt.Horizontal)
        docks = [d for d, _mh in sized]

        def relax():
            for d in docks:
                d.setMinimumHeight(72)

        QtCore.QTimer.singleShot(0, relax)

    def _bar_moved(self, bar):
        self.cmap.show_levels(*bar.levels())

    def _recolor(self):
        if self.result:
            self._done(self.result, refit=False)

    def set_data(self, ds, params):
        self._req = getattr(self, "_req", 0) + 1
        self.ds, self.params = ds, params

    def _hp(self):
        return core.HVParams(win=self.win.value(), overlap=self.overlap.value() / 100.0, fmin=self.fmin.value(),
                             fmax=self.fmax.value(), ko_b=self.kob.value(), combine=self.combine.currentData(),
                             antitrigger=self.anti.isChecked(), sta_max=self.sta_max.value(), vs=self.vs.value())

    def run(self):
        if not self.ds:
            return
        self.btn.setEnabled(False)
        self.btn.setText("计算中…")
        hp = self._hp()
        i0, i1 = core.focus_range(self.ds)
        req = getattr(self, "_req", 0)
        ds, params = self.ds, self.params
        t = Task(lambda: core.compute_hvsr(ds, params, hp, i0, i1))
        t.sig.done.connect(lambda r, req=req: self._done(r) if req == getattr(self, "_req", 0) else None)
        t.sig.fail.connect(lambda m, req=req: self._fail(m) if req == getattr(self, "_req", 0) else None)
        self._task = t
        QtCore.QThreadPool.globalInstance().start(t)

    def _fail(self, m):
        self.btn.setEnabled(True)
        self.btn.setText("计算 H/V")
        QtWidgets.QMessageBox.warning(self, "H/V 计算失败", m)

    def _done(self, r, refit=True):
        self.btn.setEnabled(True)
        self.btn.setText("计算 H/V")
        self.result = r
        f = r["freqs"]
        cm = self.cmap.colormap()
        for c in self.win_curves:
            self.p_hv.removeItem(c)
        self.win_curves = []
        step = max(1, len(r["hv"]) // 60)
        shown = list(r["hv"][::step])
        nshown = max(len(shown), 1)
        for k, h in enumerate(shown):
            col = cmap_qcolor(cm, 0.5 if nshown == 1 else k / (nshown - 1))
            c = self.p_hv.plot(f, h, pen=pg.mkPen(col, width=1))
            c.setZValue(-5)
            self.win_curves.append(c)
        self.bar_hv.blockSignals(True)
        self.bar_hv.setColorMap(cm)
        self.bar_hv.setLevels((0, nshown - 1) if not self.cmap.lock.isChecked()
                              else (self.cmap.vmin.value(), self.cmap.vmax.value()))
        self.bar_hv.blockSignals(False)
        self.hv_mean.setData(f, r["A"])
        self.hv_up.setData(f, r["A"] * r["sA"])
        self.hv_dn.setData(f, r["A"] / r["sA"])
        f0 = r.get("f0")
        if f0 is None or not np.isfinite(f0) or float(f0) <= 0:
            self.f0_line.setVisible(False)
        else:
            self.f0_line.setVisible(True)
            self.f0_line.setPos(float(np.log10(float(f0))))
        self.a2_line.setPos(float(np.log10(2.0)))
        y_lo = float(np.nanmin(r["A"] / r["sA"]))
        y_hi = float(np.nanmax(r["A"] * r["sA"]))
        if not np.isfinite(y_lo) or y_lo <= 0:
            y_lo = 0.1
        if not np.isfinite(y_hi) or y_hi <= y_lo:
            y_hi = y_lo * 10
        self.p_hv.setYRange(np.log10(max(0.1, y_lo * 0.8)), np.log10(y_hi * 1.3))
        if self.hist:
            self.p_win.removeItem(self.hist)
            self.hist = None
        fw_all = np.asarray(r["f0_win"], dtype=float)
        fw = fw_all[np.isfinite(fw_all) & (fw_all > 0)]
        self._hist_n = int(fw.size)
        if fw.size:
            bins = np.logspace(np.log10(max(fw.min() * 0.8, 1e-2)), np.log10(fw.max() * 1.2), 25)
            hist, edges = np.histogram(fw, bins=bins)
            centers = np.sqrt(edges[:-1] * edges[1:])
            bar_x = np.log10(centers)
            bar_w = np.diff(np.log10(edges)) * 0.8
            if self.cmap.lock.isChecked():
                flo, fhi = self.cmap.vmin.value(), self.cmap.vmax.value()
            else:
                flo, fhi = float(fw.min()), float(fw.max())
            span = fhi - flo if fhi != flo else 1.0
            brushes = [pg.mkBrush(cmap_qcolor(cm, np.clip((xc - flo) / span, 0, 1))) for xc in centers]
            self.hist = pg.BarGraphItem(x=bar_x, height=hist, width=bar_w, brushes=brushes)
            self.p_win.addItem(self.hist)
            self.bar_win.blockSignals(True)
            self.bar_win.setColorMap(cm)
            self.bar_win.setLevels((flo, fhi))
            self.bar_win.blockSignals(False)
        amp_all = np.concatenate([r["spec"][c] for c in core.COMPONENTS])
        if self.cmap.lock.isChecked():
            alo, ahi = self.cmap.vmin.value(), self.cmap.vmax.value()
        else:
            alo, ahi = float(np.nanmin(amp_all)), float(np.nanmax(amp_all))
        for i, c in enumerate(core.COMPONENTS):
            ys = r["spec"][c]
            if self.cmap.by_value.isChecked():
                self.sp_curves[c].setData([], [])
                paint_curve(self.p_sp, self.sp_segs[c], value_segments(f, ys, cm, alo, ahi, width=1.5))
            else:
                paint_curve(self.p_sp, self.sp_segs[c], [])
                self.sp_curves[c].setPen(pg.mkPen(self.cmap.series_color(i, 3), width=1.6))
                self.sp_curves[c].setData(f, ys)
        self.bar_sp.blockSignals(True)
        self.bar_sp.setColorMap(cm)
        self.bar_sp.setLevels((alo, ahi))
        self.bar_sp.blockSignals(False)
        self._fill_cards(r)
        rows, colors = [], {}
        for group, items in (("可靠性", r["crit_rel"]), ("清晰度", r["crit_cl"])):
            for name, ok, val in items:
                if ok is None:
                    state, color = "无法评价", C_WARN
                elif ok:
                    state, color = "通过", C_OK
                else:
                    state, color = "未通过", C_BAD
                rows.append([group, name, state, val])
                colors[(len(rows) - 1, 2)] = color
        fill_table(self.crit, rows, colors)
        rej = len(r["keep"]) - r["nwin"]
        names = {
            "LTA_WARMUP": "长时窗未稳定",
            "TRANSIENT_HIGH": "瞬态偏高",
            "TRANSIENT_LOW": "瞬态偏低",
            "MISSING_DATA": "含未采集",
            "MISSING_COMPONENT": "缺分量",
            "CLIPPING": "削波",
            "RMS_OUTLIER": "振幅离群",
        }
        bits = []
        for key, count in (r.get("reason_counts") or {}).items():
            bits.append(f"{names.get(key, key)} {count}")
        extra = ("（" + "，".join(bits) + "）") if bits else ""
        hist_n = getattr(self, "_hist_n", 0)
        if hist_n:
            hist_note = f"峰频直方图计入 {hist_n} 个有峰频的窗口。"
        else:
            hist_note = "没有窗口给出可用峰频，直方图留空。"
        peak_note = ""
        if r.get("f0") is None or not np.isfinite(r.get("f0") if r.get("f0") is not None else np.nan):
            peak_note = "谱比没有可信局部峰，不给出共振频率和厚度。"
        self.note.setText(f"  共 {len(r['keep'])} 个窗口，剔除 {rej} 个，使用 {r['nwin']} 个{extra}。{hist_note}"
                          f"{peak_note}灰色水平线为 A=2（谱比下限，不是地震动放大倍数）。")
        if refit:
            stick_fit([self.p_hv, self.p_win, self.p_sp])
        else:
            self.host.schedule_fit()

    def clear_result(self):
        self.result = None
        for curve in (self.hv_mean, self.hv_up, self.hv_dn):
            curve.setData([], [])
        for c in self.win_curves:
            self.p_hv.removeItem(c)
        self.win_curves = []
        if self.hist:
            self.p_win.removeItem(self.hist)
            self.hist = None
        self.note.setText("  分析范围或台站已更换。请重新计算 H/V。原先的结果不会留在报告里。")

    def _fill_cards(self, r):
        f0 = r.get("f0")
        if f0 is None or not np.isfinite(f0):
            self.card_f0.set("不可用", "谱比没有可信局部峰，不给出共振频率")
            self.card_a0.set("不可用", "没有可信峰，不报告峰值幅度")
            self.card_h.set("不可用", "没有可信峰，不估算厚度")
            self.card_q.set("不清晰", "平坦、单调或显著性不足，SESAME 不适用", C_BAD)
            return
        self.card_f0.set(f"{r['f0']:.2f} Hz", f"卓越周期 T0 = {1 / r['f0']:.2f} s，σf = {r['sigma_f']:.3f} Hz")
        color = C_OK if r["A0"] >= 2 else C_WARN
        self.card_a0.set(f"{r['A0']:.2f}", "微动谱比峰值，不是地震动放大倍数", color)
        self.card_h.set(f"{r['thickness_vs']:.1f} m",
                        f"假设 Vs={r['vs']:.0f} m/s 的情景估算，不是实测厚度")
        txt = ("可靠" if r["reliable"] else "不完全可靠") + " / " + ("清晰" if r["clear"] else "不清晰")
        col = C_OK if (r["reliable"] and r["clear"]) else (C_WARN if r["reliable"] else C_BAD)
        rows = list(r["crit_rel"]) + list(r["crit_cl"])
        failed = [name for name, ok, _val in rows if ok is False]
        unknown = [name for name, ok, _val in rows if ok is None]
        sub = f"可靠性 {r['n_rel']}/3，清晰度 {r['n_cl']}/6（SESAME 2004）"
        if unknown:
            sub += "。无法评价：" + unknown[0]
        if failed:
            sub += "。未通过：" + failed[0]
            if len(failed) > 1:
                sub += f" 等 {len(failed)} 项"
        self.card_q.set(txt, sub, col)

    def _recompute_h(self):
        if self.result:
            r = self.result
            r["vs"] = self.vs.value()
            if r.get("f0") is None or not np.isfinite(r["f0"]):
                self.card_h.set("不可用", "没有可信峰，不估算厚度")
                return
            r["thickness_vs"] = r["vs"] / (4 * r["f0"])
            self.card_h.set(f"{r['thickness_vs']:.1f} m",
                            f"H = Vs/(4f0)，Vs = {r['vs']:.0f} m/s。这是假设速度的情景估算，不是实测厚度。")


# ============================================================================
class ReportTab(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(8, 8, 8, 8)
        self.cards = QtWidgets.QHBoxLayout()
        self.card_sta = Card("台站")
        self.card_dur = Card("记录时长")
        self.card_sps = Card("采样率")
        self.card_noise = Card("背景噪声 (Z)")
        self.card_bat = Card("仪器状态")
        for c in (self.card_sta, self.card_dur, self.card_sps, self.card_noise, self.card_bat):
            self.cards.addWidget(c)
        w = QtWidgets.QWidget()
        w.setLayout(self.cards)
        v.addWidget(w)
        self.text = QtWidgets.QTextBrowser()
        self.text.setOpenExternalLinks(False)
        v.addWidget(self.text, 1)
        self.table = make_table(["分量", "直流偏移 (counts)", "最小值", "最大值", "削波点数",
                                 "RMS (μm/s)", "背景噪声 (μm/s)", "峰值 PGV (μm/s)", "峰值时刻"])
        v.addWidget(self.table)

    def refresh(self, ds, q, summary):
        self.card_sta.set(f"{ds.network}.{ds.station}", f"位置 {ds.location or '—'}  通道 {', '.join(ds.channels.values())}")
        if ds.duration >= 36 * 3600:
            dur_txt = f"{ds.duration / 86400:.1f} 天"
        else:
            dur_txt = f"{ds.duration / 60:.1f} min"
        if ds.gaps:
            self.card_dur.set(dur_txt, f"首尾跨度，含 {len(ds.gaps)} 处未采集")
        else:
            self.card_dur.set(dur_txt, f"{fmt_rel(0)} → {fmt_rel(ds.duration)}")
        self.card_sps.set(f"{ds.sps:g} Hz", f"共 {ds.npts:,} 点 × 3 分量")
        nz = q["Z"]["noise_um"]
        if not np.isfinite(nz):
            self.card_noise.set("—", "垂直分量没有有效记录", C_WARN)
        else:
            unit_name = q["Z"].get("unit_name") or "μm/s"
            self.card_noise.set(f"{nz:.3f} {unit_name}", "0.5~40 Hz，sqrt(median(v²))，不是 RMS",
                                C_OK if unit_name != "μm/s" or nz < 0.5 else (C_WARN if nz < 3 else C_BAD))
        if ds.log and ds.log.status:
            s = ds.log.status[-1]
            sub = f"温度 {s.get('temp', 0):.1f}°C  方位 {s.get('az', 0):.1f}°  气压 {s.get('pressure', 0):.4f} atm"
            b = s.get("battery", 0)
            self.card_bat.set(f"{b:.2f} V", sub, C_OK if b >= 3.6 else C_BAD)
        else:
            self.card_bat.set("无日志", "未找到 .LOG 文件")
        html = ["<ul style='line-height:1.7'>"]
        for ln in summary:
            color = C_BAD if ln.startswith("⚠") else (C_OK if ln.startswith("✔") else FG)
            html.append(f"<li style='color:{color}'>{ln}</li>")
        html.append("</ul>")
        if ds.log and ds.log.lat is not None:
            html.append(f"<p style='color:#1A6FBE'>测点位置：{ds.log.lat:.5f}°N，{ds.log.lon:.5f}°E，"
                        f"海拔 {ds.log.alt or 0:.1f} m（来自仪器日志）</p>")
        if ds.gaps:
            def _gap_txt(g):
                if g["seconds"] >= 1:
                    return f"{g['seconds']:.1f} 秒"
                return f"{g['seconds'] * 1000:.0f} ms"
            html.append(f"<p style='color:{C_BAD}'>断点：" + "；".join(
                f"{g['channel']} 在 {g['start']} 处 {_gap_txt(g)}" for g in ds.gaps[:8]) + "</p>")
        self.text.setHtml("".join(html))
        unit_name = q["Z"].get("unit_name") or "μm/s"
        self.table.setHorizontalHeaderLabels([
            "分量", "直流偏移 (counts)", "最小值", "最大值", "削波点数",
            f"RMS ({unit_name})", f"sqrt(median v²) ({unit_name})", f"峰值 ({unit_name})", "峰值时刻"])
        rows = []
        for c in core.COMPONENTS:
            r = q[c]
            def _cell(v, spec):
                return "—" if not np.isfinite(v) else format(v, spec)
            rows.append([core.COMP_NAMES[c], _cell(r["offset"], ".0f"), _cell(r["raw_min"], ".0f"),
                         _cell(r["raw_max"], ".0f"), r["clip"], _cell(r["rms_um"], ".3f"),
                         _cell(r["noise_um"], ".3f"), _cell(r["pgv_um"], ".2f"),
                         "—" if not np.isfinite(r["pgv_t"]) else fmt_rel(r["pgv_t"])])
        colors = {(i, 4): (C_BAD if rows[i][4] else C_OK) for i in range(3)}
        fill_table(self.table, rows, colors)


class StationTab(QtWidgets.QWidget):
    """同一批文件里的台站。双击后，原来的六个页面改用这一台。"""

    picked = QtCore.pyqtSignal(object)

    def __init__(self):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(8, 8, 8, 8)
        self.note = QtWidgets.QLabel("  打开数据后，这里列出文件里的全部台站。双击一行，六个分析页切换到这一台。")
        self.note.setObjectName("hint")
        self.note.setWordWrap(True)
        v.addWidget(self.note)
        self.table = make_table(["台网", "台站", "位置码", "采样率 (Hz)", "样点数", "时长", "观测任务", "通道"])
        self.table.cellDoubleClicked.connect(self._dbl)
        v.addWidget(self.table, 1)
        self._rows = []

    def refresh(self, ds):
        stations = list(getattr(ds, "stations", None) or []) or [ds]
        self._rows = stations
        rows = []
        for s in stations:
            sessions = getattr(s, "sessions", None) or []
            dur = float(s.duration)
            dur_txt = f"{dur / 3600:.2f} 小时" if dur >= 3600 else f"{dur / 60:.1f} 分钟"
            ch = " ".join(f"{k}:{v}" for k, v in (s.channels or {}).items())
            rows.append([
                s.network, s.station, s.location or "—", f"{s.sps:g}", f"{int(s.npts)}",
                dur_txt, str(len(sessions) or 1), ch or "—",
            ])
        fill_table(self.table, rows)
        self.note.setText(
            f"  共 {len(stations)} 个台站。标识是台网.台站，不同台网的同名台站不会并成一台。"
            "双击一行后，波形、频谱、时频、事件和 H/V 使用这一台。"
        )

    def _dbl(self, row, _col):
        if 0 <= row < len(self._rows):
            self.picked.emit(self._rows[row])
