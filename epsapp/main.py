"""EPS 地震仪数据分析 —— 主窗口。"""
import csv
import os
import sys

from PyQt5 import QtCore, QtGui, QtWidgets

from . import core
from .instrument import InstrumentPage
from .sidebar import Sidebar
from .tabs import EventTab, HVTab, ReportTab, SpecgramTab, SpectrumTab, StationTab, WaveTab
from .worktabs import ResearchTab
from .widgets import QSS, Task, TimeAxis

APP_NAME = "EPS 地震仪数据分析"


def asset_path(name):
    if getattr(sys, "frozen", False):
        return os.path.join(sys._MEIPASS, "assets", name)
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", name)


def app_icon_path():
    return asset_path("app_icon.png")


def app_icon():
    folder = os.path.dirname(app_icon_path())
    icon = QtGui.QIcon()
    ico = os.path.join(folder, "app_icon.ico")
    png = os.path.join(folder, "app_icon.png")
    if os.path.isfile(ico):
        icon.addFile(ico)
    if os.path.isfile(png):
        icon.addFile(png)
    return icon


class DropLabel(QtWidgets.QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("dropZone")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setAlignment(QtCore.Qt.AlignCenter)
        t = QtWidgets.QLabel("把数据拖到这里")
        t.setObjectName("appTitle")
        t.setAlignment(QtCore.Qt.AlignCenter)
        s = QtWidgets.QLabel("支持 MiniSEED / MSD / SAC 文件，或直接拖入整个仪器存储卡文件夹\n"
                             "同目录的 .LOG 与 DATAFILE.LST 会自动读取")
        s.setObjectName("appSub")
        s.setAlignment(QtCore.Qt.AlignCenter)
        lay.addWidget(t)
        lay.addWidget(s)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, paths=None):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(app_icon())
        self.setAcceptDrops(True)
        self.ds = None
        self.proc = None
        self.q = None

        central = QtWidgets.QWidget()
        central.setObjectName("central")
        self.setCentralWidget(central)
        h = QtWidgets.QHBoxLayout(central)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        self.side = Sidebar()
        side_frame = QtWidgets.QFrame()
        side_frame.setObjectName("sidebar")
        sf = QtWidgets.QVBoxLayout(side_frame)
        sf.setContentsMargins(0, 0, 0, 0)
        sf.addWidget(self.side)
        h.addWidget(side_frame)

        self.tabs = QtWidgets.QTabWidget()
        self.tab_wave = WaveTab()
        self.tab_spec = SpectrumTab()
        self.tab_gram = SpecgramTab()
        self.tab_evt = EventTab()
        self.tab_hv = HVTab()
        self.tab_rep = ReportTab()
        self.tab_sta = StationTab()
        self.tab_research = ResearchTab()
        for name, w in (("波形", self.tab_wave), ("频谱", self.tab_spec), ("时频谱", self.tab_gram),
                        ("事件检测", self.tab_evt), ("H/V 谱比", self.tab_hv), ("分析报告", self.tab_rep),
                        ("台站", self.tab_sta), ("科研", self.tab_research)):
            self.tabs.addTab(w, name)
        h.addWidget(self.tabs, 1)

        self.drop = DropLabel()
        self.stack_wrap = QtWidgets.QStackedLayout()
        host = QtWidgets.QWidget()
        host.setLayout(self.stack_wrap)
        self.instrument = InstrumentPage()
        self.stack_wrap.addWidget(self.drop)
        self.stack_wrap.addWidget(self.tabs)
        self.stack_wrap.addWidget(self.instrument)
        self.stack_wrap.setCurrentWidget(self.tabs)
        h.insertWidget(1, host, 1)
        h.removeWidget(self.tabs)

        self.status = QtWidgets.QStatusBar()
        self.setStatusBar(self.status)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedWidth(140)
        self.progress.setVisible(False)
        self.status.addPermanentWidget(self.progress)
        Task.listener = self.status.showMessage

        self._build_menu()
        self.side.btn_open.clicked.connect(self.open_dialog)
        self.side.btn_apply.clicked.connect(self.apply)
        self.side.changed.connect(self._on_side_change)
        self.side.btn_sac.clicked.connect(self.export_sac)
        self.side.btn_png.clicked.connect(self.export_png)
        self.side.btn_csv.clicked.connect(self.export_csv)
        self.side.btn_report.clicked.connect(self.export_report)
        self.side.btn_inst.clicked.connect(self.show_instrument)
        self.side.session.currentIndexChanged.connect(self._session_changed)
        self.side.station.currentIndexChanged.connect(self._station_changed)
        self.tab_sta.picked.connect(self._select_station)
        self.instrument.back.connect(self.leave_instrument)
        self.tab_evt.jump.connect(self._jump)
        self.tab_research.jump.connect(self._jump)
        self.tab_wave.picked.connect(self.tab_research.phase.add_click)
        self.tab_wave.pick_moved.connect(self.tab_research.phase.move_click)
        self.tab_research.phase.pick_lines.connect(self.tab_wave.add_pick_line)
        self.tab_research.phase.pick_remove.connect(self.tab_wave.remove_pick)
        self.tab_research.phase.picks_cleared.connect(self.tab_wave.clear_picks)
        self.tab_spec.range_fn = lambda: self.tab_wave.plots[0].getViewBox().viewRange()[0]
        self._place_on_screen()

        if paths:
            QtCore.QTimer.singleShot(100, lambda: self.load(paths))

    def _place_on_screen(self):
        """按主屏幕工作区定窗口。还原之后贴在左上角，不会伸出屏幕。"""
        screen = QtWidgets.QApplication.primaryScreen()
        if screen is None:
            self.resize(1100, 700)
            return
        avail = screen.availableGeometry()
        max_w = max(320, avail.width() - 8)
        max_h = max(240, avail.height() - 40)
        self.setMinimumSize(min(880, max_w), min(560, max_h))
        self.resize(min(1440, max_w), min(900, max_h))
        self.move(avail.topLeft())

    def addDockWidget(self, area, dockwidget, orientation=QtCore.Qt.Vertical):
        host = getattr(dockwidget, "_host", None)
        if host is not None and host is not self:
            host.redock(dockwidget)
            return
        super().addDockWidget(area, dockwidget, orientation)

    # ------------------------------------------------------------------
    def _build_menu(self):
        m = self.menuBar().addMenu("文件")
        m.addAction("打开…", self.open_dialog, "Ctrl+O")
        m.addSeparator()
        m.addAction("导出 SAC…", self.export_sac)
        m.addAction("导出当前图 PNG…", self.export_png)
        m.addAction("导出 CSV…", self.export_csv)
        m.addAction("导出报告…", self.export_report)
        m.addSeparator()
        m.addAction("退出", self.close, "Ctrl+Q")
        data = self.menuBar().addMenu("数据")
        data.addAction("台站与任务", self.show_stations)
        data.addAction("数据质量控制", lambda: self._show_research("质控"))
        sig = self.menuBar().addMenu("信号处理")
        sig.addAction("仪器响应与预处理", lambda: self._show_research("预处理"))
        sig.addAction("三分量偏振", lambda: self._show_research("其他算法"))
        seis = self.menuBar().addMenu("地震分析")
        seis.addAction("震相拾取", lambda: self._show_research("震相"))
        seis.addAction("模板匹配", lambda: self._show_research("模板"))
        seis.addAction("地震目录与走时", lambda: self._show_research("走时"))
        seis.addAction("多台站定位", lambda: self._show_research("定位"))
        seis.addAction("PPSD", lambda: self._show_research("PPSD"))
        inst = self.menuBar().addMenu("仪器")
        inst.addAction("读取与写入", self.show_instrument)
        h = self.menuBar().addMenu("帮助")
        h.addAction("使用说明", self.show_help)
        h.addAction("仪器说明书", self.show_manual)
        h.addAction("关于", self.show_about)

    # ------------------------------------------------------------------
    def show_stations(self):
        self.stack_wrap.setCurrentWidget(self.tabs)
        self.tabs.setCurrentWidget(self.tab_sta)

    def _show_research(self, name):
        self.stack_wrap.setCurrentWidget(self.tabs)
        self.tabs.setCurrentWidget(self.tab_research)
        self.tab_research.show_page(name)

    def show_instrument(self):
        self.stack_wrap.setCurrentWidget(self.instrument)

    def leave_instrument(self):
        self.stack_wrap.setCurrentWidget(self.tabs)

    def closeEvent(self, event):
        self.instrument.shutdown()
        from . import longrec
        longrec.close_dataset(self.ds)
        self.ds = None
        super().closeEvent(event)

    def show_manual(self):
        path = asset_path("EPS系列说明书.pdf")
        if not os.path.isfile(path):
            QtWidgets.QMessageBox.warning(self, "仪器说明书", "说明书文件没有放进程序里。")
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls()]
        self.load(paths)

    def open_dialog(self):
        dlg = QtWidgets.QFileDialog(self, "选择数据文件（可多选）或取消后选择文件夹")
        dlg.setFileMode(QtWidgets.QFileDialog.ExistingFiles)
        dlg.setNameFilter("地震数据 (*.*);;所有文件 (*.*)")
        if dlg.exec_() == QtWidgets.QDialog.Accepted:
            self.load(dlg.selectedFiles())
            return
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "或选择数据文件夹")
        if d:
            self.load([d])

    # ------------------------------------------------------------------
    def load(self, paths):
        self._busy(True, "正在读取数据…")
        self._req = getattr(self, "_req", 0) + 1
        req = self._req
        t = Task(core.load_dataset, paths)
        t.sig.done.connect(lambda ds, req=req: self._loaded(ds, req))
        t.sig.fail.connect(self._load_fail)
        self._task = t
        QtCore.QThreadPool.globalInstance().start(t)

    def _load_fail(self, m):
        self._busy(False)
        QtWidgets.QMessageBox.warning(self, "读取失败", m)

    def _loaded(self, ds, req=None):
        from . import longrec
        if req is not None and req != getattr(self, "_req", 0):
            if ds is not self.ds:
                longrec.close_dataset(ds)
            return
        old = self.ds
        self.ds = ds
        if old is not None and old is not ds and old not in (getattr(ds, "stations", None) or []):
            if getattr(self, "_held", None) is old:
                self._close_later = old
            else:
                longrec.close_dataset(old)
        TimeAxis.t0 = float(ds.start.timestamp)
        self.side.set_files(ds.files)
        self.q = None
        self._fill_stations(ds)
        self._fill_sessions(ds)
        self.tab_sta.refresh(ds)
        self._clear_task_results()
        self.stack_wrap.setCurrentWidget(self.tabs)
        if ds.duration >= 36 * 3600:
            span = f"{ds.duration / 86400:.1f} 天"
        else:
            span = f"{ds.duration / 60:.1f} 分钟"
        self.status.showMessage(
            f"已加载 {ds.network}.{ds.station}  ·  {ds.sps:g} Hz  ·  {span}  ·  "
            f"{len(ds.files)} 个文件")
        self.apply()

    def _fill_sessions(self, ds):
        box = self.side.session
        box.blockSignals(True)
        box.clear()
        box.addItem("全部记录", (0, ds.npts))
        sessions = list(getattr(ds, "sessions", []) or [])
        for s in sessions:
            box.addItem(s["label"], (int(s["i0"]), int(s["i1"])))
        if len(sessions) > 1:
            longest = max(sessions, key=lambda s: s["i1"] - s["i0"])
            box.setCurrentIndex(sessions.index(longest) + 1)
            ds.focus = (int(longest["i0"]), int(longest["i1"]))
        else:
            box.setCurrentIndex(0)
            ds.focus = (0, ds.npts)
        box.blockSignals(False)

    def _session_changed(self):
        if not self.ds:
            return
        span = self.side.session.currentData()
        if not span:
            self.ds.focus = (0, self.ds.npts)
        else:
            i0, i1 = span
            self.ds.focus = (0 if i0 is None else int(i0), self.ds.npts if i1 is None else int(i1))
        self._clear_task_results()
        self.status.showMessage("分析范围已换。频谱、时频、事件和 H/V 需要重新计算。波形仍是全部记录。")

    def _fill_stations(self, ds):
        box = self.side.station
        box.blockSignals(True)
        box.clear()
        catalog = list(getattr(ds, "catalog", None) or [])
        current = 0
        if catalog:
            for i, entry in enumerate(catalog):
                loc = entry.get("location") or "--"
                label = f"{entry.get('network', '')}.{entry.get('station', '')}.{loc} {float(entry['sps']):g} Hz"
                same = (
                    (entry.get("network") or "") == (ds.network or "")
                    and (entry.get("station") or "") == (ds.station or "")
                    and (entry.get("location") or "") == (ds.location or "")
                    and abs(float(entry["sps"]) - float(ds.sps)) < 1e-6
                )
                box.addItem(label if same else label + " · 未载入", ds if same else dict(entry))
                if same:
                    current = i
        else:
            stations = list(getattr(ds, "stations", None) or []) or [ds]
            for i, s in enumerate(stations):
                loc = s.location or "--"
                box.addItem(f"{s.network}.{s.station}.{loc} {s.sps:g} Hz", s)
                if s is ds:
                    current = i
        box.setCurrentIndex(current)
        box.blockSignals(False)

    def _select_station(self, ds):
        box = self.side.station
        for i in range(box.count()):
            if box.itemData(i) is ds:
                if box.currentIndex() != i:
                    box.setCurrentIndex(i)
                return

    def _station_changed(self):
        item = self.side.station.currentData()
        if isinstance(item, dict):
            self._open_catalog(item)
            return
        if item is None or item is self.ds:
            return
        self._req = getattr(self, "_req", 0) + 1
        self.ds = item
        self._fill_sessions(item)
        self.tab_sta.refresh(item)
        self._clear_task_results()
        self.apply()

    def _open_catalog(self, entry):
        from . import longrec
        paths = getattr(self.ds, "source_paths", None) or self.ds.files
        catalog = list(getattr(self.ds, "catalog", None) or [])
        self._req = getattr(self, "_req", 0) + 1
        req = self._req
        self._busy(True, "正在载入这一台…")
        t = Task(longrec.open_station, paths, entry, catalog)
        t.sig.done.connect(lambda ds, req=req: self._loaded(ds, req))
        t.sig.fail.connect(self._load_fail)
        self._task = t
        QtCore.QThreadPool.globalInstance().start(t)

    def _clear_task_results(self):
        for tab in (self.tab_spec, self.tab_gram, self.tab_evt, self.tab_hv):
            tab._req = getattr(tab, "_req", 0) + 1
        self.tab_evt.clear_result()
        self.tab_hv.clear_result()
        if self.ds and self.q:
            self.tab_rep.refresh(self.ds, self.q, self._summary())

    # ------------------------------------------------------------------
    def apply(self):
        if not self.ds:
            return
        ds = self.ds
        p = self.side.params()
        self._held = ds
        req = getattr(self, "_req", 0)
        self._busy(True, "正在处理…")
        t = Task(lambda: (core.process(ds, p), core.quality_stats(ds, p)))
        t.sig.done.connect(lambda r, ds=ds, p=p, req=req: self._applied(r, p, ds, req))
        t.sig.fail.connect(lambda m, req=req: self._apply_fail(m) if req == getattr(self, "_req", 0) else None)
        self._task2 = t
        QtCore.QThreadPool.globalInstance().start(t)

    def _apply_fail(self, m):
        self._busy(False)
        QtWidgets.QMessageBox.warning(self, "处理失败", m)

    def _applied(self, result, params, ds=None, req=None):
        from . import longrec
        if req is not None and req != getattr(self, "_req", 0):
            if ds is getattr(self, "_close_later", None):
                longrec.close_dataset(ds)
                self._close_later = None
            return
        if ds is not None and ds is not self.ds:
            return
        later = getattr(self, "_close_later", None)
        if later is not None and later is not self.ds:
            longrec.close_dataset(later)
            self._close_later = None
        self._held = None
        from . import archive
        self._busy(False)
        old = self.proc
        self.proc, self.q = result
        self.params = params
        archive.release_series(old)
        archive.prune(getattr(self.ds, "result_source", ""), getattr(self.ds, "result_dir", ""))
        self.tab_wave.refresh(self.ds, self.proc, self.tab_evt.result, params.unit, refit=True)
        self.tab_spec.set_data(self.ds, params)
        self.tab_gram.set_data(self.ds, params, self.proc)
        self.tab_evt.set_data(self.ds, params)
        self.tab_hv.set_data(self.ds, params)
        self.tab_research.set_data(self.ds, params)
        self.tab_rep.refresh(self.ds, self.q, self._summary())
        if self.ds.errors:
            self.status.showMessage(self.status.currentMessage() + "   ⚠ " + "；".join(self.ds.errors))

    def _on_side_change(self):
        TimeAxis.mode = self.side.time_mode.currentData()
        TimeAxis.refresh_all()
        if self.ds and self.proc:
            self.tab_wave.full_res = self.side.decim.currentData() == "full"
            unit = self.params.unit if self.params is not None else self.side.params().unit
            self.tab_wave.refresh(self.ds, self.proc, self.tab_evt.result, unit, refit=True)
            fresh = self.side.params()
            if self.params is not None and (fresh.unit != self.params.unit or fresh.ftype != self.params.ftype
                                            or fresh.fmin != self.params.fmin or fresh.fmax != self.params.fmax):
                self.status.showMessage("参数已改。点“应用”后才会按新参数重算，当前波形仍是上次的结果。")
            self.tab_rep.refresh(self.ds, self.q, self._summary())

    def _summary(self):
        return core.summarize(self.ds, self.q, self.tab_hv.result, self.tab_evt.result, self.params)

    def _jump(self, t):
        self.tabs.setCurrentWidget(self.tab_wave)
        self.tab_wave.plots[0].setXRange(t - 30, t + 30, padding=0)

    def _busy(self, on, msg=""):
        self.progress.setVisible(on)
        self.side.btn_apply.setEnabled(not on)
        if msg:
            self.status.showMessage(msg)

    # ------------------------------------------------------------------
    def _need_data(self):
        if not self.ds:
            QtWidgets.QMessageBox.information(self, "提示", "请先打开数据。")
            return False
        return True

    def export_sac(self):
        if not self._need_data():
            return
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "选择 SAC 输出文件夹")
        if not d:
            return
        choice, ok = QtWidgets.QInputDialog.getItem(
            self, "导出 SAC", "按真实连续段导出，不跨缺口，也不补缺失分量。",
            ["当前分析范围", "全部连续段", "按小时", "按天"], 0, False)
        if not ok:
            return
        mode = {"当前分析范围": "focus", "全部连续段": "segments", "按小时": "hour", "按天": "day"}[choice]
        try:
            files = core.export_sac(self.ds, d, mode=mode)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "导出失败", str(e))
            return
        self.status.showMessage(f"已导出 {len(files)} 个 SAC 文件到 {d}")

    def export_png(self):
        if not self._need_data():
            return
        w = self.tabs.currentWidget()
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "保存图片", "figure.png", "PNG (*.png)")
        if p:
            w.grab().save(p)
            self.status.showMessage(f"已保存 {p}")

    def export_csv(self):
        if not self._need_data():
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "保存 CSV", "analysis.csv", "CSV (*.csv)")
        if not p:
            return
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            i0, i1 = core.focus_range(self.ds)
            w.writerow(["台站", self.ds.network, self.ds.station, "位置", self.ds.location,
                        "采样率", self.ds.sps])
            w.writerow(["时钟跨度(s)", self.ds.duration,
                        "Z有效时长(s)", core._finite_seconds(self.ds.data["Z"], self.ds.sps),
                        "当前分析时长(s)", (i1 - i0) / self.ds.sps])
            w.writerow([])
            unit = "μm/s"
            if self.q and self.q.get("Z") and self.q["Z"].get("unit_name"):
                unit = self.q["Z"]["unit_name"]
            w.writerow(["分量", "直流偏移", "最小", "最大", "削波点",
                        f"RMS({unit})", f"中位绝对振幅({unit})", f"PGV({unit})"])
            for c in core.COMPONENTS:
                r = self.q[c]
                w.writerow([c, r["offset"], r["raw_min"], r["raw_max"], r["clip"], r["rms_um"], r["noise_um"],
                            r["pgv_um"]])
            if self.tab_hv.result:
                r = self.tab_hv.result
                w.writerow([])
                w.writerow(["HV f0(Hz)", r["f0"], "A0", r["A0"], "窗口数", r["nwin"], "可靠", r["reliable"],
                            "清晰", r["clear"], "厚度(m)", r["thickness_vs"]])
                w.writerow(["频率(Hz)", "HV均值", "sigmaA"])
                for f0, a, s in zip(r["freqs"], r["A"], r["sA"]):
                    w.writerow([f0, a, s])
            if self.tab_evt.result:
                w.writerow([])
                w.writerow(["事件开始(s)", "结束(s)", "时长", "分量", "峰值", "水平峰值", "零交叉Hz", "频谱主频Hz", "比值"])
                for e in self.tab_evt.result["events"]:
                    w.writerow([e["on"], e["off"], e["duration"], e.get("component"), e["peak"], e["peak_h"],
                                e["fdom"], e.get("fdom_fft"), e["ratio"]])
        self.status.showMessage(f"已保存 {p}")

    def export_report(self):
        if not self._need_data():
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "保存报告", "report.html", "HTML (*.html)")
        if not p:
            return
        lines = "".join(f"<li>{ln}</li>" for ln in self._summary())
        if self.ds.duration >= 36 * 3600:
            span = f"{self.ds.duration / 86400:.1f} 天"
        else:
            span = f"{self.ds.duration / 60:.1f} 分钟"
        html = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{APP_NAME}</title>"
                f"<style>body{{font-family:'Microsoft YaHei',sans-serif;max-width:860px;margin:40px auto;color:#222}}"
                f"h1{{font-size:20px}}li{{margin:6px 0}}</style></head><body>"
                f"<h1>{APP_NAME} · 分析报告</h1>"
                f"<p>台站 {self.ds.network}.{self.ds.station} ｜ {self.ds.start} 起 ｜ {self.ds.sps:g} Hz ｜ "
                f"{span}</p><ul>{lines}</ul></body></html>")
        with open(p, "w", encoding="utf-8") as f:
            f.write(html)
        self.status.showMessage(f"已保存 {p}")

    # ------------------------------------------------------------------
    def show_help(self):
        QtWidgets.QMessageBox.information(self, "使用说明", HELP)

    def show_about(self):
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("关于")
        dlg.setWindowIcon(app_icon())
        lay = QtWidgets.QVBoxLayout(dlg)
        lay.setContentsMargins(28, 22, 28, 16)
        lay.setSpacing(8)
        title = QtWidgets.QLabel(APP_NAME)
        title.setStyleSheet("font-size:15pt; font-weight:600; color:#1A4E78; background:transparent;")
        body = QtWidgets.QLabel(
            "面向教学的 EPS 便携式宽频带地震仪数据查看与分析工具。\n"
            "读取 MiniSEED(MSD) / SAC，按说明书给出的整机传递函数换算物理量，\n"
            "提供滤波、频谱、时频谱、STA/LTA 事件检测与 H/V 谱比（SESAME 判据）。")
        body.setWordWrap(True)
        body.setStyleSheet("color:#1A4E78; font-size:10pt; background:transparent;")
        lay.addWidget(title)
        lay.addWidget(body)
        lay.addSpacing(14)
        logo = QtWidgets.QLabel()
        logo.setAlignment(QtCore.Qt.AlignCenter)
        pix = QtGui.QPixmap(asset_path("geohub.png"))
        if not pix.isNull():
            logo.setPixmap(pix.scaledToWidth(210, QtCore.Qt.SmoothTransformation))
        credit = QtWidgets.QLabel("由 GeoHub 团队制作")
        credit.setAlignment(QtCore.Qt.AlignCenter)
        credit.setStyleSheet("color:#8AA4B8; font-size:9pt; background:transparent;")
        lay.addWidget(logo)
        lay.addWidget(credit)
        box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok)
        box.accepted.connect(dlg.accept)
        lay.addWidget(box)
        dlg.exec_()


def pg_graphics():
    import pyqtgraph as pg
    return pg.GraphicsLayoutWidget


HELP = """\
1. 打开数据：点击左上角按钮，或把文件 / 整个文件夹拖进窗口。
   支持 MiniSEED、MSD、SAC。同目录的 .LOG 和 DATAFILE.LST 会自动识别。

2. 左侧调节：物理量（速度 / 位移 / 加速度 / 原始计数）、仪器型号与灵敏度、
   滤波器（类型、频带、阶数、零相位）、时间轴（北京时间 / UTC / 相对秒）。
   改完点“应用并刷新波形”。

3. 波形页：滚轮缩放，拖拽平移，右下角可框选。勾选框控制分量显示。
   十字光标处显示三分量读数。

4. 频谱页：加速度功率谱密度，可叠加全球噪声模型 NLNM/NHNM，
   勾选“仅分析波形选区”可只看某一段。

5. 事件检测：STA/LTA 自动找瞬态事件，双击表格行跳回波形定位。

6. H/V 谱比：Nakamura 法 + Konno-Ohmachi 平滑，自动剔除瞬态窗口，
   按 SESAME(2004) 给出可靠性与清晰度判据，并估算覆盖层厚度。

7. 导出：SAC、当前图片 PNG、结果 CSV、HTML 报告。

8. 图窗：波形的三个分量、频谱的两张图、时频谱，以及 H/V 里的每张图、
   结果卡片和判据表，都可以拖动标题栏拖成独立窗口。
   拖出去之后点窗口上的“放回”，就会回到页面里并重新均分。
   打开数据和每次计算结束后，图会按当前窗口自动缩到能看清的范围。
   之后只有自己拖拽、滚轮，或点“最优 / 放大 / 缩小”才会改视图。
   “全屏”再点一次还原；拖出去之后再点全屏，会铺满整个屏幕。
   “窗口”菜单里可以改名、换图标。

9. 色标：点“色标库”。左边是颜色组，右边是该组的色标文件，点一条即可使用。
   也可以点选组里的颜色，或用整组颜色生成一条色标。支持导入 JSON / CPT，
   以及把当前色标保存到“自定义”。还能反转、锁定范围、拖色条手柄、编辑渐变。

10. 仪器：左侧“仪器读取 / 写入”，或菜单“仪器”。
    内存卡上的 syscfg.lst、MEMO.lst、TIMCTRL.LST 可以读出来再写回去，重启后生效。
    串口和蓝牙都是 COM 口。打开端口后可以搜索、连接，并在下面看到仪器回传的状态。
    说明书在“帮助 → 仪器说明书”。
"""


def main():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("YangtzeUniversity.EPS.DataAnalyzer")
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)
    app = QtWidgets.QApplication(sys.argv)
    app.setWindowIcon(app_icon())
    app.setStyle("Fusion")
    app.setStyleSheet(QSS)
    app.setFont(QtGui.QFont("Microsoft YaHei UI", 10))
    win = MainWindow(sys.argv[1:])
    win.showMaximized()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
