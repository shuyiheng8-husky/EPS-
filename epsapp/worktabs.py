"""科研功能页。质控、重采样和互相关走 research.py；其余计算走 kit 里的经典算法或 ObsPy。"""
import csv

import numpy as np
import pyqtgraph as pg
from PyQt5 import QtCore, QtWidgets

from . import core
from .kit import classical_kernels as ck
from .kit import obspy_adapters as oa
from .tabs import _btn, _toolbar
from .widgets import Task, add_title, fill_table, make_plot, make_table


def _fill(host, title):
    v = QtWidgets.QVBoxLayout(host)
    v.setContentsMargins(8, 8, 8, 8)
    note = QtWidgets.QLabel(title)
    note.setWordWrap(True)
    note.setObjectName("hint")
    v.addWidget(note)
    return v, note


class ResearchTab(QtWidgets.QWidget):
    jump = QtCore.pyqtSignal(float)

    def __init__(self):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.pages = QtWidgets.QTabWidget()
        v.addWidget(self.pages)
        self.qc = QcPage()
        self.pre = PrePage()
        self.ppsd = PpsdPage()
        self.phase = PhasePage()
        self.tmpl = TemplatePage()
        self.tau = TravelPage()
        self.loc = LocatePage()
        self.more = MorePage()
        for name, page in (
            ("质控", self.qc), ("预处理", self.pre), ("PPSD", self.ppsd), ("震相", self.phase),
            ("模板", self.tmpl), ("走时", self.tau), ("定位", self.loc), ("其他算法", self.more),
        ):
            self.pages.addTab(page, name)
        self.phase.jump.connect(self.jump)
        self.qc.jump.connect(self.jump)
        self.ds = None
        self.params = None

    def set_data(self, ds, params):
        self._req = getattr(self, "_req", 0) + 1
        self.ds, self.params = ds, params
        for page in (self.qc, self.pre, self.ppsd, self.phase, self.tmpl, self.tau, self.loc, self.more):
            page.set_data(ds, params)

    def show_page(self, name):
        for i in range(self.pages.count()):
            if self.pages.tabText(i) == name:
                self.pages.setCurrentIndex(i)
                return


class _Base(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.ds = None
        self.params = None

    def set_data(self, ds, params):
        self._req = getattr(self, "_req", 0) + 1
        self.ds, self.params = ds, params

    def _slice(self, seconds=120.0):
        if not self.ds:
            raise ValueError("请先打开数据。")
        i0, i1 = core.focus_range(self.ds)
        n = min(i1 - i0, int(seconds * self.ds.sps))
        if n < 16:
            raise ValueError("当前分析范围太短。")
        return i0, i0 + n


class QcPage(_Base):
    jump = QtCore.pyqtSignal(float)

    def __init__(self):
        super().__init__()
        v, self.note = _fill(self, "数据质量控制：缺口、恒值、覆盖率。削顶只在给出 ADC 量程时才标。双击一行跳到波形。")
        self.adc = QtWidgets.QCheckBox("用观测到的饱和计数 ±2²¹ 检查削顶（不是说明书确认的量程）")
        self.btn = _btn("检查当前范围")
        self.btn.setObjectName("primary")
        _toolbar(v, [self.adc, self.btn])
        self.table = make_table(["类型", "分量", "相对秒", "持续秒"])
        self.table.cellDoubleClicked.connect(self._dbl)
        v.addWidget(self.table, 1)
        self.btn.clicked.connect(self.run)
        self.rows = []

    def run(self):
        if not self.ds:
            return
        from . import research
        i0, i1 = core.focus_range(self.ds)
        level = core.ADC_FULL_SCALE if self.adc.isChecked() else None
        rows = []
        for c in core.COMPONENTS:
            rows.extend(research.qc_scan(
                self.ds.data[c], self.ds.sps, i0, i1, comp=c, adc_full_scale=level))
        self.rows = rows
        shown = [r for r in rows if r["kind"] != "统计"]
        fill_table(self.table, [[r["kind"], r["comp"], f"{r['t0']:.2f}", f"{r['seconds']:.2f}"] for r in shown])
        self.note.setText(
            f"检查了全部 {(i1 - i0) / self.ds.sps:.1f} 秒，列出 {len(shown)} 条异常。"
            "缺口是无效样点，不是有效段。"
        )

    def _dbl(self, row, _col):
        shown = [r for r in self.rows if r.get("kind") != "统计"]
        if 0 <= row < len(shown):
            self.jump.emit(float(shown[row]["t0"]))


class PrePage(_Base):
    def __init__(self):
        super().__init__()
        v, self.note = _fill(self, "仪器响应是说明书里的速度传递函数，灵敏度只在传递函数里除一次。正式处理和显示滤波分开。")
        self.kind = QtWidgets.QComboBox()
        for name, key in (("带通", "bandpass"), ("高通", "highpass"), ("低通", "lowpass"), ("带阻", "bandstop"), ("不滤波", "none")):
            self.kind.addItem(name, key)
        self.fmin = QtWidgets.QDoubleSpinBox()
        self.fmax = QtWidgets.QDoubleSpinBox()
        for box, val in ((self.fmin, 0.1), (self.fmax, 20.0)):
            box.setRange(0.01, 200)
            box.setValue(val)
        self.btn = _btn("处理当前范围")
        self.btn.setObjectName("primary")
        _toolbar(v, [self.kind, QtWidgets.QLabel("低频"), self.fmin, QtWidgets.QLabel("高频"), self.fmax, self.btn])
        plot = make_plot(False)
        self.plot = plot.getPlotItem()
        add_title(self.plot, "处理前后")
        self.before = self.plot.plot(pen=pg.mkPen("#8FB4CC", width=1))
        self.after = self.plot.plot(pen=pg.mkPen("#1F78C8", width=1.2))
        v.addWidget(plot, 1)
        self.btn.clicked.connect(self.run)

    def run(self):
        try:
            if not self.ds:
                raise ValueError("请先打开数据。")
            i0, i1 = core.focus_range(self.ds)
            if i1 - i0 > int(3600 * self.ds.sps):
                raise ValueError("当前分析范围超过 1 小时。请先把范围收到要处理的连续段，不会再从记录开头固定取 60 秒。")
            raw = np.asarray(self.ds.data["Z"][i0:i1], dtype=float)
            if self.params and self.params.unit != "counts":
                vel = core.to_physical(raw, self.ds.sps, self.params, unit="vel", ds=self.ds, comp="Z",
                                       start=self.ds.start + i0 / float(self.ds.sps))
                core.clear_physical_cache()
            else:
                vel = raw
            from scipy import signal
            y = np.asarray(vel, dtype=float)
            if not np.isfinite(y).all():
                raise ValueError("预处理不跨缺口。")
            kind = self.kind.currentData()
            sps = float(self.ds.sps)
            nyq = sps / 2
            fmin, fmax = self.fmin.value(), self.fmax.value()
            if kind != "none":
                if kind == "bandpass" and not (0 < fmin < fmax < nyq):
                    raise ValueError(f"带通超出奈奎斯特 {nyq:g} Hz。")
                btype = {"bandpass": "band", "highpass": "high", "lowpass": "low", "bandstop": "bandstop"}[kind]
                wn = fmin / nyq if kind == "highpass" else fmax / nyq if kind == "lowpass" else [fmin / nyq, fmax / nyq]
                y = signal.sosfiltfilt(signal.butter(4, wn, btype=btype, output="sos"), y)
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "预处理", str(exc))
            return
        t = np.arange(y.size) / sps
        self.before.setData(t, vel[:y.size])
        self.after.setData(t, y)
        self.note.setText(f"输出采样率 {sps:g} Hz。没有 StationXML 时不做 remove_response。说明书速度响应已在“应用”里除过一次灵敏度，这里不再除。")


class PpsdPage(_Base):
    def __init__(self):
        super().__init__()
        v, self.note = _fill(self, "PPSD 使用 ObsPy。默认演示用 20 秒段、50% 重叠。没有可靠响应时不和 Peterson 模型比较。")
        self.length = QtWidgets.QDoubleSpinBox()
        self.length.setRange(5, 3600)
        self.length.setValue(20)
        self.btn = _btn("计算 PPSD")
        self.btn.setObjectName("primary")
        self.btn_inv = _btn("选择 StationXML")
        _toolbar(v, [QtWidgets.QLabel("段长(秒)"), self.length, self.btn_inv, self.btn])
        self.btn_inv.clicked.connect(self._inv)
        self.inventory_path = ""
        plot = make_plot(False)
        self.plot = plot.getPlotItem()
        self.plot.setLogMode(x=True, y=False)
        add_title(self.plot, "PPSD 平均")
        self.curve = self.plot.plot(pen=pg.mkPen("#1F78C8", width=1.4))
        v.addWidget(plot, 1)
        self.btn.clicked.connect(self.run)

    def run(self):
        if not self.ds:
            return
        self.btn.setEnabled(False)
        i0, i1 = self._safe()
        if i1 is None:
            self.btn.setEnabled(True)
            return
        ds, length = self.ds, float(self.length.value())
        inv_path = getattr(self, "inventory_path", "")
        if not inv_path:
            self.btn.setEnabled(True)
            self.note.setText("没有 StationXML，不能运行 ObsPy PPSD，也不能和 Peterson 模型比较。请先选择响应文件。")
            return

        def work():
            from obspy import Trace, UTCDateTime, Stream, read_inventory
            x = np.asarray(ds.data["Z"][i0:i1], dtype=np.float64)
            if not np.isfinite(x).all():
                raise ValueError("这段里有缺口。PPSD 适配器要求先切开缺口。")
            tr = Trace(x)
            tr.stats.sampling_rate = ds.sps
            tr.stats.starttime = UTCDateTime(ds.start) + i0 / ds.sps
            tr.stats.network = ds.network or "XX"
            tr.stats.station = ds.station or "STA"
            tr.stats.channel = ds.channels.get("Z", "BHZ")
            inv = read_inventory(inv_path)
            return oa.ppsd(Stream([tr]), inv, seconds=length, overlap=0.5)

        t = Task(work)
        t.sig.done.connect(self._done)
        t.sig.fail.connect(self._fail)
        self._task = t
        QtCore.QThreadPool.globalInstance().start(t)

    def _safe(self):
        try:
            return self._slice(max(40.0, self.length.value() * 3))
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "PPSD", str(exc))
            return None, None

    def _fail(self, m):
        self.btn.setEnabled(True)
        QtWidgets.QMessageBox.warning(self, "PPSD", m)

    def set_inventory_path(self, path):
        """由统一响应管理同步；只接受完整 Inventory，不接收 SAC PZ。"""
        self.inventory_path = path or ""
        self.note.setText(f"响应文件：{path}" if path else "没有 StationXML，不能运行 ObsPy PPSD，也不能和 Peterson 模型比较。请先选择响应文件。")

    def _inv(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "StationXML", "", "StationXML (*.xml)")
        if path:
            self.inventory_path = path
            self.note.setText(f"响应文件：{path}")

    def _done(self, res):
        self.btn.setEnabled(True)
        ppsd = next(iter(res.values()))
        periods, mean = ppsd.get_mean()
        p = np.asarray(periods, dtype=float)
        m = np.asarray(mean, dtype=float)
        ok = np.isfinite(p) & np.isfinite(m) & (p > 0)
        self.curve.setData(p[ok], m[ok])
        self.note.setText(f"ObsPy PPSD 窗口 {len(ppsd.times_processed)} 个。使用了所选 StationXML，没有把灵敏度再除一次。")


class PhasePage(_Base):
    jump = QtCore.pyqtSignal(float)
    pick_lines = QtCore.pyqtSignal(int, float)
    pick_remove = QtCore.pyqtSignal(int)
    picks_cleared = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        v, self.note = _fill(self, "波形页勾选“点击拾取”后单击添加到时。三条分量的竖线一起移动。自动拾取是候选，确认后才能写入 QuakeML。")
        self.phase = QtWidgets.QComboBox()
        self.phase.addItems(["P", "S", "Pg", "Sg", "Pn", "Sn"])
        self.polarity = QtWidgets.QComboBox()
        self.polarity.addItems(["不明", "向上", "向下"])
        self.err = QtWidgets.QDoubleSpinBox()
        self.err.setRange(0, 5)
        self.err.setDecimals(3)
        self.err.setValue(0.05)
        self.err.setSuffix(" s")
        self.search_start = QtWidgets.QDoubleSpinBox()
        self.search_start.setRange(0, 1e8)
        self.search_start.setDecimals(3)
        self.search_start.setSuffix(" s")
        self.search_len = QtWidgets.QDoubleSpinBox()
        self.search_len.setRange(5, 3600)
        self.search_len.setDecimals(1)
        self.search_len.setValue(60)
        self.search_len.setSuffix(" s")
        self.btn = _btn("AR-AIC 自动拾取")
        self.btn.setObjectName("primary")
        self.confirm = _btn("确认选中")
        self.export = _btn("导出 CSV")
        self.qml = _btn("导出已审核 QuakeML")
        self.delete = _btn("删除选中")
        _toolbar(v, [QtWidgets.QLabel("搜索起点"), self.search_start, QtWidgets.QLabel("窗长"), self.search_len,
                     QtWidgets.QLabel("震相"), self.phase, QtWidgets.QLabel("初动"), self.polarity])
        _toolbar(v, [QtWidgets.QLabel("人工不确定度"), self.err, self.btn, self.confirm, self.delete, self.export, self.qml])
        self.table = make_table(["编号", "震相", "通道", "相对秒", "UTC", "极性", "SNR", "不确定度", "状态", "方法"])
        self.table.cellDoubleClicked.connect(self._jump_row)
        v.addWidget(self.table, 1)
        self.btn.clicked.connect(self.run)
        self.export.clicked.connect(self._export)
        self.qml.clicked.connect(self._quakeml)
        self.delete.clicked.connect(self._delete)
        self.confirm.clicked.connect(self._confirm)
        self.picks = []
        self._seq = 1_000_000

    def set_data(self, ds, params):
        ident = None if ds is None else (
            ds.network, ds.station, ds.location, str(ds.start), int(ds.npts), tuple(getattr(ds, "source_paths", []) or []))
        changed = ident != getattr(self, "_ident", None)
        self._ident = ident
        super().set_data(ds, params)
        if changed:
            self.invalidate_picks()
            if ds is not None:
                i0, _i1 = core.focus_range(ds)
                self.search_start.setValue(i0 / ds.sps)

    def invalidate_picks(self):
        self.picks = []
        self.picks_cleared.emit()
        self._show()

    def _missing(self, seconds, component):
        if not self.ds:
            return True
        i = int(round(float(seconds) * self.ds.sps))
        series = self.ds.data.get(component)
        return series is None or not (0 <= i < len(series)) or not np.isfinite(series[i])

    def _next_id(self):
        self._seq += 1
        return self._seq

    def _add(self, **kw):
        ds = self.ds
        comp = kw.get("component") or "Z"
        channel = (ds.channels or {}).get(comp, "") if ds is not None else ""
        t = float(kw["time"])
        utc = ""
        if ds is not None:
            try:
                utc = str(ds.start + t)
            except Exception:
                utc = ""
        row = dict(
            id=int(kw["id"]), network=getattr(ds, "network", "") or "", station=getattr(ds, "station", "") or "",
            location=getattr(ds, "location", "") or "", channel=channel, component=comp, time=t, utc=utc,
            phase=kw.get("phase") or "P", method=kw.get("method") or "", polarity=kw.get("polarity") or "不明",
            uncertainty=kw.get("uncertainty"), uncertainty_source=kw.get("uncertainty_source") or "",
            snr=kw.get("snr"), status=kw.get("status") or "candidate", event_id=kw.get("event_id") or "",
        )
        self.picks.append(row)
        self.pick_lines.emit(int(row["id"]), t)
        return row

    def add_click(self, idx, seconds, component="Z"):
        if self._missing(seconds, component):
            self.note.setText("缺测位置不能拾取。")
            return
        self._add(id=idx, time=seconds, component=component, phase=self.phase.currentText(),
                  polarity=self.polarity.currentText(), uncertainty=float(self.err.value()),
                  uncertainty_source="人工给定", method="manual", status="reviewed")
        self._show()

    def move_click(self, idx, seconds):
        for row in self.picks:
            if row["id"] != int(idx):
                continue
            if self._missing(seconds, row["component"]):
                self.pick_lines.emit(int(idx), row["time"])
                self.note.setText("竖线不能停在缺测样点上。")
                return
            row["time"] = float(seconds)
            if self.ds is not None:
                row["utc"] = str(self.ds.start + float(seconds))
        self._show()

    def _snr(self, x, index, sps):
        a = max(0, index - int(sps))
        b = min(len(x), index + int(sps))
        noise, sig = x[a:index], x[index:b]
        if noise.size < 8 or sig.size < 8 or not np.isfinite(noise).all() or not np.isfinite(sig).all():
            return None
        nrms = float(np.sqrt(np.mean(noise ** 2)))
        if nrms <= 0:
            return None
        return float(np.sqrt(np.mean(sig ** 2)) / nrms)

    def _aic_uncertainty(self, x, sps):
        k, curve = ck.aic_pick(x)
        finite = curve[np.isfinite(curve)]
        if finite.size == 0:
            return k, None
        span = float(np.nanmax(finite) - np.nanmin(finite))
        level = float(curve[k]) + 0.05 * span
        band = np.flatnonzero(np.isfinite(curve) & (curve <= level))
        if band.size < 2:
            return k, 0.5 / float(sps)
        return k, max((band[-1] - band[0]) / 2.0 / float(sps), 0.5 / float(sps))

    def run(self):
        if not self.ds:
            QtWidgets.QMessageBox.warning(self, "震相", "请先打开数据。")
            return
        try:
            sps = float(self.ds.sps)
            i0 = int(round(self.search_start.value() * sps))
            nwin = int(round(self.search_len.value() * sps))
            i1 = min(int(self.ds.npts), i0 + nwin)
            if i1 - i0 < int(2 * sps):
                raise ValueError("搜索窗太短。请改起点或窗长，不要默认只用任务开头。")
            z = np.asarray(self.ds.data["Z"][i0:i1], dtype=float)
            n = np.asarray(self.ds.data["N"][i0:i1], dtype=float)
            e = np.asarray(self.ds.data["E"][i0:i1], dtype=float)
            good = np.isfinite(z) & np.isfinite(n) & np.isfinite(e)
            runs = core._finite_runs(np.where(good, 1.0, np.nan))
            if not runs:
                raise ValueError("搜索窗里没有三分量都连续的样点。")
            a, b = max(runs, key=lambda ab: ab[1] - ab[0])
            if b - a < int(2 * sps):
                raise ValueError("搜索窗里的连续段太短，不能做 AR-AIC。")
            p_s, s_s = oa.pick_ar(z[a:b], n[a:b], e[a:b], sps)
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "震相", str(exc))
            return
        base = (i0 + a) / sps
        made = 0
        if p_s is not None:
            t = base + float(p_s)
            snr = self._snr(z[a:b], int(round(p_s * sps)), sps)
            self._add(id=self._next_id(), phase="P", time=t, component="Z", polarity="不明",
                      uncertainty=None, uncertainty_source="AR 拾取未给出到时误差", method="obspy.ar_pick",
                      status="candidate", snr=snr)
            made += 1
            lo = max(0, int((p_s - 1) * sps))
            hi = min(b - a, int((p_s + 2) * sps))
            try:
                k, unc = self._aic_uncertainty(z[a:b][lo:hi], sps)
                self._add(id=self._next_id(), phase="P", time=base + (lo + k) / sps, component="Z",
                          polarity="不明", uncertainty=unc, uncertainty_source="AIC 谷宽的一半",
                          method="aic_pick", status="candidate", snr=snr)
                made += 1
            except ValueError:
                pass
        if s_s is not None:
            isamp = int(round(float(s_s) * sps))
            sl = slice(max(0, isamp - int(0.2 * sps)), min(b - a, isamp + int(0.5 * sps)))
            rn = float(np.nanstd(n[a:b][sl])) if np.isfinite(n[a:b][sl]).any() else -1.0
            re = float(np.nanstd(e[a:b][sl])) if np.isfinite(e[a:b][sl]).any() else -1.0
            comp = "N" if rn >= re else "E"
            trace = n[a:b] if comp == "N" else e[a:b]
            self._add(id=self._next_id(), phase="S", time=base + float(s_s), component=comp, polarity="不明",
                      uncertainty=None, uncertainty_source="AR 拾取未给出到时误差", method="obspy.ar_pick",
                      status="candidate", snr=self._snr(trace, isamp, sps))
            made += 1
        self._show()
        self.note.setText(f"在 {self.search_start.value():.1f} s 起的搜索窗里得到 {made} 个候选。确认后才能写入 QuakeML。")

    def _show(self):
        rows = []
        for r in self.picks:
            unc = r.get("uncertainty")
            snr = r.get("snr")
            rows.append([
                r["id"], r["phase"], r.get("channel") or r.get("component"), f"{r['time']:.3f}", r.get("utc") or "",
                r["polarity"], "—" if snr is None or not np.isfinite(snr) else f"{snr:.2f}",
                "未评价" if unc is None or not np.isfinite(unc) else f"{unc:.3f}",
                "已审核" if r.get("status") == "reviewed" else "候选", r["method"],
            ])
        fill_table(self.table, rows)

    def _jump_row(self, row, _col):
        if 0 <= row < len(self.picks):
            self.jump.emit(float(self.picks[row]["time"]))

    def _delete(self):
        row = self.table.currentRow()
        if 0 <= row < len(self.picks):
            pid = int(self.picks[row]["id"])
            del self.picks[row]
            self.pick_remove.emit(pid)
            self._show()

    def _confirm(self):
        row = self.table.currentRow()
        if 0 <= row < len(self.picks):
            self.picks[row]["status"] = "reviewed"
            self._show()

    def _export(self):
        if not self.picks or not self.ds:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "震相 CSV", "picks.csv", "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["id", "phase", "seconds", "utc", "polarity", "uncertainty_s", "uncertainty_source",
                        "snr", "status", "method", "network", "station", "location", "channel", "component", "event_id"])
            for r in self.picks:
                w.writerow([r["id"], r["phase"], r["time"], r.get("utc"), r["polarity"], r.get("uncertainty"),
                            r.get("uncertainty_source"), r.get("snr"), r.get("status"), r["method"],
                            r.get("network"), r.get("station"), r.get("location"), r.get("channel"),
                            r.get("component"), r.get("event_id")])

    def _quakeml(self):
        reviewed = [r for r in self.picks if r.get("status") == "reviewed"]
        if not self.ds or not reviewed:
            QtWidgets.QMessageBox.information(self, "QuakeML", "没有已审核震相。候选不会写入正式目录。")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "QuakeML", "picks.xml", "QuakeML (*.xml)")
        if not path:
            return
        from obspy import Catalog, UTCDateTime
        from obspy.core.event import Event, Pick, WaveformStreamID, QuantityError
        cat = Catalog()
        ev = Event()
        for r in reviewed:
            kwargs = dict(
                time=UTCDateTime(self.ds.start) + r["time"],
                waveform_id=WaveformStreamID(
                    network_code=r.get("network") or "", station_code=r.get("station") or "",
                    location_code=r.get("location") or "", channel_code=r.get("channel") or ""),
                phase_hint=r["phase"], method_id=r["method"], evaluation_mode="manual",
            )
            unc = r.get("uncertainty")
            if unc is not None and np.isfinite(unc):
                kwargs["time_errors"] = QuantityError(uncertainty=float(unc))
            ev.picks.append(Pick(**kwargs))
        cat.append(ev)
        cat.write(path, format="QUAKEML")


class TemplatePage(_Base):
    def __init__(self):
        super().__init__()
        v, self.note = _fill(self, "模板长度由使用者指定，在当前分析范围的连续段里做归一化互相关。相关高只说明波形像，不是已经确认的地震。")
        self.thr = QtWidgets.QDoubleSpinBox()
        self.thr.setRange(0.2, 0.99)
        self.thr.setSingleStep(0.05)
        self.thr.setValue(0.6)
        self.tlen = QtWidgets.QDoubleSpinBox()
        self.tlen.setRange(0.5, 60)
        self.tlen.setValue(4)
        self.tlen.setSuffix(" s")
        self.btn = _btn("搜索")
        self.btn.setObjectName("primary")
        _toolbar(v, [QtWidgets.QLabel("模板"), self.tlen, QtWidgets.QLabel("阈值"), self.thr, self.btn])
        self.table = make_table(["相对秒", "相关系数"])
        v.addWidget(self.table, 1)
        self.btn.clicked.connect(self.run)

    def run(self):
        try:
            if not self.ds:
                raise ValueError("请先打开数据。")
            i0, i1 = core.focus_range(self.ds)
            if i1 - i0 > int(3600 * self.ds.sps):
                raise ValueError("当前分析范围超过 1 小时。请先收到要搜索的连续段，不会再从记录开头固定取 180 秒。")
            x = np.asarray(self.ds.data["Z"][i0:i1], dtype=float)
            if not np.isfinite(x).all():
                from . import core as c
                runs = c._finite_runs(x)
                if not runs:
                    raise ValueError("没有连续段。")
                a, b = max(runs, key=lambda ab: ab[1] - ab[0])
                x = x[a:b]
                i0 = i0 + a
            n = int(round(self.tlen.value() * self.ds.sps))
            if x.size < n * 3:
                raise ValueError("连续段不够放模板和搜索。")
            coeff = ck.normalized_template(x, x[:n])
            hits = []
            order = np.argsort(np.where(np.isfinite(coeff), coeff, -np.inf))[::-1]
            used = np.zeros(coeff.size, dtype=bool)
            for i in order:
                if not np.isfinite(coeff[i]) or coeff[i] < self.thr.value() or i < n:
                    continue
                if used[max(0, i - n):i + n].any():
                    continue
                used[max(0, i - n):min(coeff.size, i + n)] = True
                hits.append(dict(index=int(i), coefficient=float(coeff[i])))
                if len(hits) >= 30:
                    break
            got = dict(hits=sorted(hits, key=lambda h: h["index"]))
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "模板", str(exc))
            return
        base = i0 / self.ds.sps
        fill_table(self.table, [[f"{base + h['index'] / self.ds.sps:.2f}", f"{h['coefficient']:.3f}"] for h in got["hits"]])
        self.note.setText(f"找到 {len(got['hits'])} 处超过阈值的相似波形。")


class TravelPage(_Base):
    def __init__(self):
        super().__init__()
        v, self.note = _fill(self, "理论走时用 ObsPy TauP。全球模型不自动适用于近震浅层。")
        self.depth = QtWidgets.QDoubleSpinBox()
        self.depth.setRange(0, 700)
        self.depth.setValue(10)
        self.model = QtWidgets.QComboBox()
        self.model.addItems(["iasp91", "ak135"])
        self.sta_lat = QtWidgets.QLineEdit(); self.sta_lon = QtWidgets.QLineEdit()
        self.ev_lat = QtWidgets.QLineEdit(); self.ev_lon = QtWidgets.QLineEdit()
        self.origin = QtWidgets.QLineEdit()
        for box in (self.sta_lat, self.sta_lon, self.ev_lat, self.ev_lon, self.origin):
            box.setPlaceholderText("未设置")
            box.setClearButtonEnabled(True)
        self.origin.setPlaceholderText("发震 UTC，例如 2026-12-09T15:30:00")
        self.btn = _btn("计算")
        self.btn.setObjectName("primary")
        _toolbar(v, [QtWidgets.QLabel("台站纬"), self.sta_lat, QtWidgets.QLabel("经"), self.sta_lon,
                     QtWidgets.QLabel("震中纬"), self.ev_lat, QtWidgets.QLabel("经"), self.ev_lon])
        _toolbar(v, [QtWidgets.QLabel("发震 UTC"), self.origin, QtWidgets.QLabel("深度 km"), self.depth, self.model, self.btn])
        self.table = make_table(["震相", "走时(s)", "UTC", "入射角"])
        v.addWidget(self.table, 1)
        self.btn.clicked.connect(self.run)

    def _coord(self, edit, name):
        text = edit.text().strip()
        if text == "":
            raise ValueError(f"{name}未设置。0° 是合法坐标，空白不是。")
        return float(text)

    def run(self):
        try:
            from obspy import UTCDateTime
            origin = self.origin.text().strip()
            if not origin:
                raise ValueError("没有填写发震 UTC，不会用写死的日期。")
            UTCDateTime(origin)
            snap = dict(
                sta_lat=self._coord(self.sta_lat, "台站纬度"),
                sta_lon=self._coord(self.sta_lon, "台站经度"),
                ev_lat=self._coord(self.ev_lat, "震中纬度"),
                ev_lon=self._coord(self.ev_lon, "震中经度"),
                depth=float(self.depth.value()),
                origin=origin,
                model=self.model.currentText(),
            )
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "走时", str(exc))
            return
        self.btn.setEnabled(False)
        req = getattr(self, "_req", 0)

        def work(s=snap):
            return oa.theoretical_arrivals(
                s["sta_lat"], s["sta_lon"], s["ev_lat"], s["ev_lon"], s["depth"], s["origin"], s["model"])

        t = Task(work)
        t.sig.done.connect(lambda res, req=req: self._done(res) if req == getattr(self, "_req", 0) else None)
        t.sig.fail.connect(lambda m, req=req: self._fail(m) if req == getattr(self, "_req", 0) else None)
        self._task = t
        QtCore.QThreadPool.globalInstance().start(t)

    def _fail(self, m):
        self.btn.setEnabled(True)
        QtWidgets.QMessageBox.warning(self, "走时", m)

    def _done(self, res):
        self.btn.setEnabled(True)
        fill_table(self.table, [[r["phase"], f"{r['time_s']:.2f}", r["utc"], f"{r['incident_deg']:.1f}"] for r in res["arrivals"]])
        self.note.setText(f"震中距 {res['distance_deg']:.2f}°，方位角 {res['azimuth']:.1f}°。全球模型，近震浅层不要直接拿来定位。")


class LocatePage(_Base):
    def __init__(self):
        super().__init__()
        v, self.note = _fill(self, "定位使用已审核的多台到时。当前项目还没有多台到时表，这一页不计算固定合成震源。均匀介质验算留在测试里，不代替项目定位。")
        self.table = make_table(["项", "值"])
        v.addWidget(self.table, 1)


class MorePage(_Base):
    def __init__(self):
        super().__init__()
        v, self.note = _fill(self, "偏振、Brune 谱、b 值、SPAC、互相关和工程参数。每项单独计算，缺数据时直接说明。")
        self.which = QtWidgets.QComboBox()
        self.which.addItems(["偏振", "Brune 谱", "b 值", "SPAC", "互相关", "工程参数"])
        self.btn = _btn("计算")
        self.btn.setObjectName("primary")
        _toolbar(v, [self.which, self.btn])
        self.table = make_table(["项", "值"])
        v.addWidget(self.table, 1)
        self.btn.clicked.connect(self.run)

    def run(self):
        name = self.which.currentText()
        try:
            rows, note = self._one(name)
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, name, str(exc))
            return
        fill_table(self.table, rows)
        self.note.setText(note)

    def _one(self, name):
        if name == "b 值":
            raise ValueError("b 值只对已审核地震目录计算。当前没有载入审核目录，不输出数字。")
        if name == "SPAC":
            raise ValueError("SPAC 需要台阵距离和实测空间自相关系数。不使用固定 200 m/s 的合成 Bessel 系数。")
        if name == "Brune 谱":
            raise ValueError("Brune 拟合需要这条记录的位移谱。不使用固定 2 Hz 拐角的合成谱。")
        if name == "工程参数":
            raise ValueError("工程参数需要实测加速度时程。不使用常值加速度 np.ones(101)。")
        if not self.ds:
            raise ValueError("请先打开数据。")
        i0, i1 = core.focus_range(self.ds)
        if i1 - i0 > int(120 * self.ds.sps):
            raise ValueError("互相关使用当前分析范围。超过 120 秒时请先收窄范围，不会再固定取开头 20 秒。")
        z = np.asarray(self.ds.data["Z"][i0:i1], dtype=float)
        n = np.asarray(self.ds.data["N"][i0:i1], dtype=float)
        if name == "偏振":
            raise ValueError("偏振分析使用 ObsPy polarization。这一页还没有接方向确认，单台短窗不输出方位。")
        if name == "互相关":
            lag, cc = ck.noise_correlation(z, n, self.ds.sps, 2.0)
            k = int(np.nanargmax(cc))
            return [["时延(s)", f"{lag[k]:.3f}"], ["峰值", f"{cc[k]:.3g}"]], "正时延表示第二条比第一条晚。这不是多日噪声叠加。"
        raise ValueError(name)
