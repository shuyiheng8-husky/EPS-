"""数据处理工作台：响应、时钟、质量、批处理、旋转、关联与参考评估。"""
from __future__ import annotations

import copy
import csv
import json
import os
from dataclasses import asdict

import numpy as np
import pyqtgraph as pg
from PyQt5 import QtCore, QtWidgets

from . import core, dataproc, pipeline, review
from .widgets import Task, add_title, combo, dspin, fill_table, ispin, make_plot, make_table


def _btn(text, primary=False):
    button = QtWidgets.QPushButton(text)
    if primary:
        button.setObjectName("primary")
    return button


def _row(layout, widgets):
    host = QtWidgets.QWidget()
    row = QtWidgets.QHBoxLayout(host)
    row.setContentsMargins(4, 3, 4, 3)
    for widget in widgets:
        row.addWidget(widget)
    row.addStretch(1)
    layout.addWidget(host)
    return host


def _path_edit(placeholder):
    edit = QtWidgets.QLineEdit()
    edit.setPlaceholderText(placeholder)
    edit.setReadOnly(True)
    return edit


def _label(text):
    label = QtWidgets.QLabel(text)
    label.setObjectName("hint")
    label.setWordWrap(True)
    return label


class DataProcessTab(QtWidgets.QWidget):
    """所有数据修正均产生副本；原始文件从不就地改写。"""

    response_selected = QtCore.pyqtSignal(str)
    derived_dataset = QtCore.pyqtSignal(object)
    quality_ready = QtCore.pyqtSignal(object)

    def __init__(self):
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.ds = self.params = None
        self.records_provider = lambda: []
        self.current_result_provider = lambda: None
        self.pages = QtWidgets.QTabWidget()
        layout.addWidget(self.pages)
        self._build_response_timing()
        self._build_quality()
        self._build_rotation()
        self._build_batch()
        self._build_association_evaluation()

    def set_data(self, ds, params):
        self.ds, self.params = ds, params
        if ds is None:
            return
        if params is not None:
            self.response_path.setText(getattr(params, "response_path", "") or "")
            self._batch_config_from_params(params)
        self._anomalies = []
        fill_table(self.quality_table, [])
        self.quality_ready.emit([])
        self.rotation_result = None
        self.reference_picks = []
        self.evaluation = None

    def set_response_path(self, path):
        self.response_path.setText(path or "")

    # ------------------------------------------------------------------
    def _build_response_timing(self):
        page = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(page)
        response = QtWidgets.QGroupBox("统一仪器响应")
        f = QtWidgets.QFormLayout(response)
        self.response_path = _path_edit("未选择时使用左侧 EPS 型号与说明书灵敏度")
        self.btn_response = _btn("选择 StationXML / RESP / SAC PZ…")
        self.btn_response_clear = _btn("清除外部响应")
        self.btn_response_apply = _btn("应用到当前处理", True)
        self.btn_response_curve = _btn("查看频响")
        buttons = QtWidgets.QWidget()
        hb = QtWidgets.QHBoxLayout(buttons)
        hb.setContentsMargins(0, 0, 0, 0)
        for button in (self.btn_response, self.btn_response_clear, self.btn_response_apply, self.btn_response_curve):
            hb.addWidget(button)
        f.addRow("响应文件", self.response_path)
        f.addRow("操作", buttons)
        self.response_note = _label("StationXML／RESP 按台站、位置、通道和绝对时间严格匹配；SAC PZ 缺少完整台站与历元信息，使用前必须人工核对。外部响应生效后不再重复除说明书灵敏度。")
        f.addRow(self.response_note)
        v.addWidget(response)
        plot = make_plot(False)
        self.response_widget = plot
        self.response_plot = plot.getPlotItem()
        self.response_plot.setLogMode(x=True, y=True)
        self.response_plot.setLabel("bottom", "频率 (Hz)")
        self.response_plot.setLabel("left", "响应振幅")
        add_title(self.response_plot, "仪器频响（只显示响应，不修改波形）")
        self.response_curve = self.response_plot.plot(pen=pg.mkPen("#1F78C8", width=1.5))
        v.addWidget(plot, 1)

        timing = QtWidgets.QGroupBox("GPS / 时钟质量")
        tv = QtWidgets.QVBoxLayout(timing)
        self.clock_unit = combo([("Clk_Err 单位：毫秒 ms", "ms"), ("秒 s", "s"), ("微秒 us", "us")])
        self.btn_timing = _btn("扫描日志与时间轴")
        self.btn_drift = _btn("估计线性钟漂")
        self.time_offset = dspin(0.0, -86400, 86400, step=.1, dec=6, suffix="s",
                                 tip="人工指定的整体时间偏移；只生成副本，不改变原文件")
        self.btn_shift = _btn("应用整体时间偏移副本")
        _row(tv, [self.btn_timing, self.btn_drift, self.clock_unit,
                  QtWidgets.QLabel("整体偏移"), self.time_offset, self.btn_shift])
        self.timing_table = make_table(["类型", "分量", "时间", "时长(s)", "原始值", "说明"])
        tv.addWidget(self.timing_table)
        self.clock_note = _label("日志只提供诊断线索。Clk_Err 的单位、符号和真实含义须由仪器资料确认；软件不会擅自把拟合钟漂改成采样率或时间轴。")
        tv.addWidget(self.clock_note)
        v.addWidget(timing)
        self.pages.addTab(page, "响应与时钟")

        self.btn_response.clicked.connect(self._choose_response)
        self.btn_response_clear.clicked.connect(lambda: self.response_selected.emit(""))
        self.btn_response_apply.clicked.connect(lambda: self.response_selected.emit(self.response_path.text()))
        self.btn_response_curve.clicked.connect(self._show_response)
        self.btn_timing.clicked.connect(self._scan_timing)
        self.btn_drift.clicked.connect(self._estimate_drift)
        self.btn_shift.clicked.connect(self._shift_time)

    def _choose_response(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择仪器响应", "", "响应文件 (*.xml *.resp *.seed *.pz *.sacpz);;所有文件 (*.*)")
        if path:
            self.response_path.setText(path)
            self.response_note.setText("已选择响应。点击“应用到当前处理”后，主处理链与质量统计使用同一文件。")

    def _require_ds(self):
        if self.ds is None:
            QtWidgets.QMessageBox.information(self, "数据处理", "请先打开波形数据。")
            return False
        return True

    def _show_response(self):
        if not self._require_ds() or not self.response_path.text():
            QtWidgets.QMessageBox.information(self, "频响", "请先选择响应文件。")
            return
        ds, path = self.ds, self.response_path.text()
        self.btn_response_curve.setEnabled(False)

        def work():
            source = dataproc.load_response(path)
            return dataproc.response_curve(source, ds, "Z", output="VEL")

        task = Task(work)
        task.sig.done.connect(self._response_done)
        task.sig.fail.connect(self._response_fail)
        self._response_task = task
        QtCore.QThreadPool.globalInstance().start(task)

    def _response_done(self, result):
        self.btn_response_curve.setEnabled(True)
        good = np.isfinite(result["amplitude"]) & (result["amplitude"] > 0) & (result["freq"] > 0)
        self.response_curve.setData(result["freq"][good], result["amplitude"][good])
        self.response_note.setText(result["note"])
        add_title(self.response_plot, result["label"] + " · 频响")

    def _response_fail(self, message):
        self.btn_response_curve.setEnabled(True)
        QtWidgets.QMessageBox.warning(self, "响应读取失败", message)

    def _scan_timing(self):
        if not self._require_ds():
            return
        rows = dataproc.timing_report(self.ds)
        fill_table(self.timing_table, [[r.get(k, "") for k in
                                        ("kind", "comp", "time", "seconds", "value", "note")] for r in rows])
        self.clock_note.setText(f"共 {len(rows)} 条时间／日志诊断。没有日志或字段时不会推断 GPS 已锁定。")

    def _estimate_drift(self):
        if not self._require_ds():
            return
        try:
            result = dataproc.estimate_clock_drift(self.ds, self.clock_unit.currentData())
        except Exception as exc:
            QtWidgets.QMessageBox.information(self, "钟漂估计", str(exc))
            return
        self.clock_note.setText(
            f"Clk_Err 线性拟合：{result['drift_ppm']:.6g} ppm，记录起点误差 {result['offset_at_start_s']:.6g} s，"
            f"使用 {result['samples']} 条记录。{result['note']}")

    def _shift_time(self):
        if not self._require_ds():
            return
        shifted = dataproc.shift_dataset_time(self.ds, self.time_offset.value())
        self.derived_dataset.emit(shifted)
        self.clock_note.setText(f"已生成时间偏移副本：{shifted.time_correction['previous_start']} → {shifted.time_correction['new_start']}。原文件未改。")

    # ------------------------------------------------------------------
    def _build_quality(self):
        page = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(page)
        self.flat_seconds = dspin(1.0, .01, 60, step=.5, dec=2, suffix="s")
        self.spike_sigma = dspin(8.0, 3, 100, step=1, dec=1)
        self.clip_level = dspin(0, 0, 1e12, step=1e6, dec=0,
                                tip="0 表示不按绝对 counts 阈值检查超量程；默认值不会假定未知 ADC 量程")
        self.repair_seconds = dspin(.2, .01, 5, step=.05, dec=2, suffix="s")
        self.btn_scan = _btn("扫描当前分析范围", True)
        self.btn_quality_export = _btn("导出异常 CSV…")
        self.btn_repair = _btn("修复选中的短尖峰")
        self.btn_step = _btn("校正选中的阶跃")
        self.notch_frequency = dspin(50, .01, 5000, step=50, dec=2, suffix="Hz")
        self.notch_harmonics = QtWidgets.QCheckBox("含奈奎斯特以下谐波")
        self.notch_harmonics.setChecked(True)
        self.btn_notch = _btn("生成陷波处理副本")
        _row(v, [self.btn_scan, QtWidgets.QLabel("恒值≥"), self.flat_seconds,
                 QtWidgets.QLabel("尖峰σ"), self.spike_sigma, QtWidgets.QLabel("量程阈值"), self.clip_level])
        _row(v, [QtWidgets.QLabel("短异常上限"), self.repair_seconds, self.btn_repair, self.btn_step,
                 self.btn_quality_export])
        _row(v, [QtWidgets.QLabel("陷波"), self.notch_frequency, self.notch_harmonics, self.btn_notch])
        self.quality_table = make_table(["类型", "分量", "开始(s)", "时长(s)", "起点样点", "终点样点"])
        self.quality_table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        v.addWidget(self.quality_table, 1)
        self.quality_note = _label("异常是待核查候选。只有选中的短尖峰才可插值；原始 NaN 缺口不外推、不补零，阶跃和陷波都生成新副本。")
        v.addWidget(self.quality_note)
        self._anomalies = []
        self.pages.addTab(page, "异常与质量")
        self.btn_scan.clicked.connect(self._scan_quality)
        self.btn_quality_export.clicked.connect(self._export_anomalies)
        self.btn_repair.clicked.connect(self._repair_selected)
        self.btn_step.clicked.connect(self._correct_selected_step)
        self.btn_notch.clicked.connect(self._notch_current)

    def _scan_quality(self):
        if not self._require_ds():
            return
        ds = self.ds
        i0, i1 = core.focus_range(ds)
        spike_sigma = self.spike_sigma.value()
        flat_seconds = self.flat_seconds.value()
        clip_level = self.clip_level.value() or None
        self.btn_scan.setEnabled(False)

        def work():
            rows = []
            for comp in core.COMPONENTS:
                values = np.asarray(ds.data[comp][i0:i1], dtype=np.float64)
                scanned = dataproc.scan_anomalies(
                    values, ds.sps, comp, spike_sigma=spike_sigma,
                    flat_seconds=flat_seconds, clip_level=clip_level)
                for row in scanned["rows"]:
                    row = dict(row)
                    row["i0"] += i0
                    row["i1"] += i0
                    row["t0"] += i0 / ds.sps
                    row["absolute_time"] = str(ds.start + row["t0"])
                    rows.append(row)
            return sorted(rows, key=lambda r: (r["t0"], r["comp"], r["code"]))

        task = Task(work)
        task.sig.done.connect(self._quality_done)
        task.sig.fail.connect(self._quality_fail)
        self._quality_task = task
        QtCore.QThreadPool.globalInstance().start(task)

    def _quality_done(self, rows):
        self.btn_scan.setEnabled(True)
        self._anomalies = rows
        fill_table(self.quality_table, [[r["kind"], r["comp"], f"{r['t0']:.3f}",
                                        f"{r['seconds']:.3f}", r["i0"], r["i1"]] for r in rows])
        self.quality_ready.emit(rows)
        counts = {}
        for row in rows:
            counts[row["kind"]] = counts.get(row["kind"], 0) + 1
        self.quality_note.setText("、".join(f"{k} {v} 段" for k, v in counts.items()) if counts else "当前范围未发现设定规则下的异常候选。规则未触发不等于数据一定可靠。")

    def _quality_fail(self, message):
        self.btn_scan.setEnabled(True)
        QtWidgets.QMessageBox.warning(self, "质量扫描失败", message)

    def _selected_anomalies(self, code=None):
        selected = sorted({index.row() for index in self.quality_table.selectionModel().selectedRows()})
        rows = [self._anomalies[i] for i in selected if 0 <= i < len(self._anomalies)]
        if code:
            rows = [r for r in rows if r["code"] == code]
        if not rows:
            QtWidgets.QMessageBox.information(self, "异常处理", "请先在表格中选择相应类型的异常行。")
        return rows

    def _working_copy(self):
        working = copy.copy(self.ds)
        working.data = {c: np.asarray(self.ds.data[c], dtype=np.float64).copy() for c in core.COMPONENTS}
        return working

    def _repair_selected(self):
        rows = self._selected_anomalies("spike")
        if not rows:
            return
        working = self._working_copy()
        repaired = 0
        for comp in core.COMPONENTS:
            mask = np.zeros(working.npts, bool)
            for row in rows:
                if row["comp"] == comp:
                    mask[row["i0"]:row["i1"]] = True
            if mask.any():
                working.data[comp], changed = dataproc.repair_anomalies(
                    working.data[comp], mask, working.sps, self.repair_seconds.value())
                repaired += int(changed.sum())
        working.processing_note = f"人工选择短尖峰插值，共 {repaired} 样点；未补原始缺口。"
        self.derived_dataset.emit(working)
        self.quality_note.setText(working.processing_note)

    def _correct_selected_step(self):
        rows = self._selected_anomalies("step")
        if not rows:
            return
        working = self._working_copy()
        corrections = []
        for row in rows:
            working.data[row["comp"]], step = dataproc.correct_step(
                working.data[row["comp"]], row["i0"], working.sps)
            corrections.append(f"{row['comp']}@{row['t0']:.3f}s:{step:.4g}")
        working.processing_note = "人工阶跃校正副本：" + "；".join(corrections)
        self.derived_dataset.emit(working)
        self.quality_note.setText(working.processing_note)

    def _notch_current(self):
        if not self._require_ds():
            return
        working = self._working_copy()
        try:
            for comp in core.COMPONENTS:
                working.data[comp] = dataproc.notch_mains(
                    working.data[comp], working.sps, self.notch_frequency.value(),
                    harmonics=self.notch_harmonics.isChecked())
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "陷波", str(exc))
            return
        working.processing_note = f"{self.notch_frequency.value():g} Hz 陷波副本，逐连续段处理。"
        self.derived_dataset.emit(working)
        self.quality_note.setText(working.processing_note)

    def _export_anomalies(self):
        if not self._anomalies:
            QtWidgets.QMessageBox.information(self, "异常导出", "请先扫描异常。")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "导出异常候选", "anomalies.csv", "CSV (*.csv)")
        if not path:
            return
        fields = ["kind", "code", "comp", "absolute_time", "t0", "seconds", "i0", "i1"]
        with open(path, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows({key: row.get(key) for key in fields} for row in self._anomalies)
        self.quality_note.setText(f"已导出 {len(self._anomalies)} 条异常候选。")

    # ------------------------------------------------------------------
    def _build_rotation(self):
        page = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(page)
        self.back_azimuth = dspin(0, -360, 360, step=1, dec=3, suffix="°",
                                  tip="必须有实测或事件目录来源；采用 ObsPy 约定，baz=0 时 R=-N、T=-E")
        self.btn_rotate = _btn("N/E → R/T", True)
        self.btn_rotate_export = _btn("导出旋转结果 SAC…")
        self.btn_diagnostics = _btn("分量相关与 RMS 诊断")
        _row(v, [QtWidgets.QLabel("反方位角"), self.back_azimuth, self.btn_rotate,
                 self.btn_rotate_export, self.btn_diagnostics])
        self.rotation_widget = make_plot(time_axis=True)
        self.rotation_plot = self.rotation_widget.getPlotItem()
        self.rotation_curves = {}
        for name, color in (("N", "#2BB8D6"), ("E", "#6B8CDE"), ("R", "#1F78C8"), ("T", "#D06A8A")):
            self.rotation_curves[name] = self.rotation_plot.plot(pen=pg.mkPen(color, width=1.1), name=name)
        add_title(self.rotation_plot, "当前分析范围的水平分量旋转（不跨缺口）")
        v.addWidget(self.rotation_widget, 1)
        self.rotation_note = _label("旋转只使用 N/E 同时有效的当前分析范围；反方位角没有来源时不应猜测。输出不会自动替换原始三分量。")
        v.addWidget(self.rotation_note)
        self.rotation_result = None
        self.pages.addTab(page, "坐标与分量")
        self.btn_rotate.clicked.connect(self._rotate)
        self.btn_rotate_export.clicked.connect(self._export_rotation)
        self.btn_diagnostics.clicked.connect(self._diagnostics)

    def _rotate(self):
        if not self._require_ds():
            return
        ds = self.ds
        i0, i1 = core.focus_range(ds)
        baz = self.back_azimuth.value()
        self.btn_rotate.setEnabled(False)

        def work():
            n = np.asarray(ds.data["N"][i0:i1], dtype=float)
            e = np.asarray(ds.data["E"][i0:i1], dtype=float)
            r, t = dataproc.rotate_ne_rt(n, e, baz)
            return {"i0": i0, "i1": i1, "baz": baz, "N": n, "E": e, "R": r, "T": t}

        task = Task(work)
        task.sig.done.connect(self._rotation_done)
        task.sig.fail.connect(lambda m: self._rotation_fail(m))
        self._rotation_task = task
        QtCore.QThreadPool.globalInstance().start(task)

    def _rotation_done(self, result):
        self.btn_rotate.setEnabled(True)
        self.rotation_result = result
        times = np.arange(result["i0"], result["i1"]) / self.ds.sps
        for name, curve in self.rotation_curves.items():
            curve.setData(*__import__("epsapp.tabs", fromlist=["_decim"])._decim(times, result[name], max_pts=40000))
        self.rotation_note.setText(f"已按反方位角 {result['baz']:.3f}° 旋转 {len(result['R'])} 个样点。R=-N、T=-E 对应 baz=0°；原始数据未修改。")

    def _rotation_fail(self, message):
        self.btn_rotate.setEnabled(True)
        QtWidgets.QMessageBox.warning(self, "坐标旋转", message)

    def _diagnostics(self):
        if not self._require_ds():
            return
        i0, i1 = core.focus_range(self.ds)
        try:
            result = dataproc.component_diagnostics(*(self.ds.data[c][i0:i1] for c in core.COMPONENTS))
        except Exception as exc:
            QtWidgets.QMessageBox.information(self, "分量诊断", str(exc))
            return
        self.rotation_note.setText(
            f"共同有效样点 {result['common_samples']}；N/E 相关 {result['ne_correlation']:.4g}；"
            f"N/E RMS 比 {result['n_e_rms_ratio']:.4g}。{result['note']}")

    def _export_rotation(self):
        if not self.rotation_result:
            QtWidgets.QMessageBox.information(self, "旋转导出", "请先计算旋转。")
            return
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "选择旋转结果输出目录")
        if not folder:
            return
        from obspy import Trace
        result = self.rotation_result
        start = self.ds.start + result["i0"] / self.ds.sps
        for comp in ("R", "T"):
            channel = ((self.ds.channels or {}).get("N" if comp == "R" else "E") or "BH" + comp)[:-1] + comp
            trace = Trace(result[comp].copy(), header={
                "network": self.ds.network, "station": self.ds.station, "location": self.ds.location,
                "channel": channel, "sampling_rate": self.ds.sps, "starttime": start})
            trace.write(os.path.join(folder, f"{self.ds.station}.{channel}.sac"), format="SAC")
        self.rotation_note.setText("已导出 R/T 两条 SAC；反方位角和处理说明请一并记录在项目文档中。")

    # ------------------------------------------------------------------
    def _build_batch(self):
        page = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(page)
        self.batch_sources = _path_edit("可添加多个文件或文件夹；文件夹内部作为同一记录读取")
        self.btn_batch_files = _btn("添加文件…")
        self.btn_batch_folder = _btn("添加文件夹…")
        self.batch_output = _path_edit("选择批处理输出目录")
        self.btn_batch_output = _btn("输出目录…")
        _row(v, [self.batch_sources, self.btn_batch_files, self.btn_batch_folder])
        _row(v, [self.batch_output, self.btn_batch_output])
        self.batch_repair = QtWidgets.QCheckBox("修复自动识别的短尖峰")
        self.batch_notch = QtWidgets.QCheckBox("50 Hz 及谐波陷波")
        self.batch_sac = QtWidgets.QCheckBox("导出处理后 SAC")
        self.batch_sac.setChecked(True)
        self.batch_hash = QtWidgets.QCheckBox("记录输入 SHA-256")
        self.batch_resume = QtWidgets.QCheckBox("断点跳过已完成结果")
        self.batch_resume.setChecked(True)
        self.batch_error = combo([("单项失败后继续", "continue"), ("失败后停止", "stop")])
        self.btn_template_save = _btn("保存模板…")
        self.btn_template_load = _btn("载入模板…")
        self.btn_batch_run = _btn("运行批处理", True)
        _row(v, [self.batch_repair, self.batch_notch, self.batch_sac, self.batch_hash, self.batch_resume])
        _row(v, [self.batch_error, self.btn_template_save, self.btn_template_load, self.btn_batch_run])
        self.batch_table = make_table(["来源", "台站", "状态", "输出／错误"])
        v.addWidget(self.batch_table, 1)
        self.batch_note = _label("模板保存全部 ProcParams、异常修复、陷波和导出设置。输入摘要或模板改变后不会误跳过旧结果；原始输入不会修改。")
        v.addWidget(self.batch_note)
        self._batch_paths = []
        self.pages.addTab(page, "批处理模板")
        self.btn_batch_files.clicked.connect(self._add_batch_files)
        self.btn_batch_folder.clicked.connect(self._add_batch_folder)
        self.btn_batch_output.clicked.connect(self._choose_batch_output)
        self.btn_template_save.clicked.connect(self._save_template)
        self.btn_template_load.clicked.connect(self._load_template)
        self.btn_batch_run.clicked.connect(self._run_batch)

    def _batch_config_from_params(self, params):
        self._current_params = asdict(params)

    def _batch_config(self):
        cfg = pipeline.default_pipeline()
        cfg["params"] = dict(getattr(self, "_current_params", asdict(core.ProcParams())))
        cfg["params"]["response_path"] = self.response_path.text()
        cfg.update(repair_short_spikes=self.batch_repair.isChecked(),
                   repair_max_seconds=self.repair_seconds.value(),
                   notch=self.batch_notch.isChecked(), notch_frequency=self.notch_frequency.value(),
                   notch_harmonics=self.notch_harmonics.isChecked(),
                   export_sac=self.batch_sac.isChecked(), hash_content=self.batch_hash.isChecked(),
                   on_error=self.batch_error.currentData())
        return cfg

    def _add_batch_files(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "添加批处理文件")
        self._batch_paths.extend(paths)
        self.batch_sources.setText("；".join(self._batch_paths))

    def _add_batch_folder(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "添加批处理文件夹")
        if path:
            self._batch_paths.append(path)
            self.batch_sources.setText("；".join(self._batch_paths))

    def _choose_batch_output(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "批处理输出目录")
        if path:
            self.batch_output.setText(path)

    def _save_template(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "保存处理模板", "pipeline.json", "JSON (*.json)")
        if path:
            try:
                pipeline.save_pipeline(path, self._batch_config())
                self.batch_note.setText("处理模板已保存。")
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self, "模板", str(exc))

    def _load_template(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "载入处理模板", "", "JSON (*.json)")
        if not path:
            return
        try:
            cfg = pipeline.load_pipeline(path)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "模板", str(exc))
            return
        self._current_params = cfg["params"]
        self.response_path.setText(cfg["params"].get("response_path", ""))
        self.batch_repair.setChecked(cfg["repair_short_spikes"])
        self.repair_seconds.setValue(cfg["repair_max_seconds"])
        self.batch_notch.setChecked(cfg["notch"])
        self.notch_frequency.setValue(cfg["notch_frequency"])
        self.notch_harmonics.setChecked(cfg["notch_harmonics"])
        self.batch_sac.setChecked(cfg["export_sac"])
        self.batch_hash.setChecked(cfg["hash_content"])
        index = self.batch_error.findData(cfg["on_error"])
        self.batch_error.setCurrentIndex(max(0, index))
        self.batch_note.setText("模板已载入；主界面参数尚未改变，运行批处理时使用模板中的参数。")

    def _run_batch(self):
        if not self._batch_paths or not self.batch_output.text():
            QtWidgets.QMessageBox.information(self, "批处理", "请先添加输入并选择输出目录。")
            return
        try:
            cfg = pipeline.validate_pipeline(self._batch_config())
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "批处理模板", str(exc))
            return
        paths, output, resume = list(self._batch_paths), self.batch_output.text(), self.batch_resume.isChecked()
        self.btn_batch_run.setEnabled(False)

        def work():
            return pipeline.run_batch(paths, cfg, output, resume=resume)

        task = Task(work)
        task.sig.done.connect(self._batch_done)
        task.sig.fail.connect(self._batch_fail)
        self._batch_task = task
        QtCore.QThreadPool.globalInstance().start(task)

    def _batch_done(self, report):
        self.btn_batch_run.setEnabled(True)
        fill_table(self.batch_table, [[r.get("source"), r.get("station"), r.get("status"),
                                      r.get("output") or r.get("error")] for r in report["results"]])
        self.batch_note.setText(f"完成 {report['done']}，断点跳过 {report['skipped']}，失败 {report['failed']}。详细参数和来源摘要已写入输出目录。")

    def _batch_fail(self, message):
        self.btn_batch_run.setEnabled(True)
        QtWidgets.QMessageBox.warning(self, "批处理失败", message)

    # ------------------------------------------------------------------
    def _build_association_evaluation(self):
        page = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(page)
        association = QtWidgets.QGroupBox("多台站事件候选关联")
        av = QtWidgets.QVBoxLayout(association)
        self.assoc_window = dspin(10, 0, 3600, step=1, dec=2, suffix="s")
        self.assoc_min = ispin(2, 1, 100)
        self.btn_associate = _btn("关联当前已保存的台站结果", True)
        self.btn_assoc_export = _btn("导出关联 JSON…")
        _row(av, [QtWidgets.QLabel("时间窗"), self.assoc_window, QtWidgets.QLabel("最少台站"),
                  self.assoc_min, self.btn_associate, self.btn_assoc_export])
        self.assoc_table = make_table(["关联 ID", "参考时刻 UTC", "台站数", "台站与锚点"])
        av.addWidget(self.assoc_table)
        self.assoc_note = _label("优先使用事件区间中点；PhaseNet 没有事件输出时才用 P 候选，并在结果中明确标记。时间相符不等于同一次地震。")
        av.addWidget(self.assoc_note)
        v.addWidget(association, 1)

        evaluation = QtWidgets.QGroupBox("机器学习人工参考评估")
        ev = QtWidgets.QVBoxLayout(evaluation)
        self.reference_path = _path_edit("人工参考 CSV：phase,time（相对于当前台站记录的秒）")
        self.btn_reference = _btn("导入参考 CSV…")
        self.eval_tolerance = dspin(2, 0, 60, step=.1, dec=3, suffix="s")
        self.eval_thresholds = QtWidgets.QLineEdit("0.05,0.1,0.2,0.3,0.5")
        self.btn_evaluate = _btn("评估当前模型", True)
        self.btn_eval_export = _btn("导出评估 JSON…")
        _row(ev, [self.reference_path, self.btn_reference])
        _row(ev, [QtWidgets.QLabel("匹配容差"), self.eval_tolerance,
                  QtWidgets.QLabel("置信度扫描"), self.eval_thresholds,
                  self.btn_evaluate, self.btn_eval_export])
        self.eval_table = make_table(["阈值", "TP", "FP", "FN", "精确率", "召回率", "F1", "残差均值(s)", "MAE(s)"])
        ev.addWidget(self.eval_table)
        self.eval_note = _label("参考到时必须来自独立人工标注。一一匹配后计算 TP／FP／FN；这里只报告所给数据范围，不自动代表 EPS 本地模型总体精度。")
        ev.addWidget(self.eval_note)
        v.addWidget(evaluation, 1)
        self.pages.addTab(page, "关联与评估")
        self.associations = []
        self.reference_picks = []
        self.evaluation = None
        self.btn_associate.clicked.connect(self._associate)
        self.btn_assoc_export.clicked.connect(self._export_associations)
        self.btn_reference.clicked.connect(self._load_reference)
        self.btn_evaluate.clicked.connect(self._evaluate)
        self.btn_eval_export.clicked.connect(self._export_evaluation)

    def _associate(self):
        try:
            self.associations = review.associate_stations(
                self.records_provider(), self.assoc_window.value(), self.assoc_min.value())
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "多台站关联", str(exc))
            return
        rows = []
        for item in self.associations:
            members = "；".join(f"{m['station']}({m['anchor']} {m['relative']:.3f}s)" for m in item["members"])
            rows.append([item["id"], item["time_utc"], item["station_count"], members])
        fill_table(self.assoc_table, rows)
        self.assoc_note.setText(f"形成 {len(rows)} 个达到最少台站数的时间簇。已拒绝候选不参与；每簇同一台站最多占一席。结果不是定位结论。")

    def _export_associations(self):
        if not self.associations:
            QtWidgets.QMessageBox.information(self, "关联导出", "请先运行关联。")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "导出关联结果", "associations.json", "JSON (*.json)")
        if path:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(review._json_safe(self.associations), handle, ensure_ascii=False, indent=2, allow_nan=False)
            self.assoc_note.setText("关联结果已导出。")

    def _load_reference(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "人工参考到时 CSV", "", "CSV (*.csv)")
        if not path:
            return
        picks = []
        try:
            with open(path, "r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if not reader.fieldnames or not {"phase", "time"}.issubset(reader.fieldnames):
                    raise ValueError("CSV 必须包含 phase,time 两列；time 是相对当前记录起点的秒。")
                for line, row in enumerate(reader, 2):
                    phase = (row.get("phase") or "").strip().upper()
                    if phase not in ("P", "S"):
                        raise ValueError(f"第 {line} 行 phase 只能是 P 或 S。")
                    picks.append({"phase": phase, "time": float(row["time"]), "method": "manual_reference"})
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "参考 CSV", str(exc))
            return
        self.reference_path.setText(path)
        self.reference_picks = picks
        self.eval_note.setText(f"已载入 {len(picks)} 条人工参考到时。点击评估后与当前事件页的同震相候选一一匹配。")

    def _evaluate(self):
        result = self.current_result_provider()
        if not result or result.get("kind") != "ml":
            QtWidgets.QMessageBox.information(self, "模型评估", "请先在事件检测页运行机器学习拾取。")
            return
        if not self.reference_picks:
            QtWidgets.QMessageBox.information(self, "模型评估", "请先导入独立人工参考 CSV。")
            return
        try:
            thresholds = [float(v.strip()) for v in self.eval_thresholds.text().split(",") if v.strip()]
            sweep = review.threshold_sweep(result.get("picks", []), self.reference_picks,
                                           thresholds, self.eval_tolerance.value())
            evaluation = review.evaluate_picks(result.get("picks", []), self.reference_picks,
                                               self.eval_tolerance.value())
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "模型评估", str(exc))
            return
        self.evaluation = {"model": result.get("model"), "weights": result.get("weights"),
                           "reference_file": self.reference_path.text(),
                           "default_threshold": evaluation, "sweep": sweep}
        fill_table(self.eval_table, [[row["min_confidence"], row["tp"], row["fp"], row["fn"],
                                     "—" if row["precision"] is None else f"{row['precision']:.4f}",
                                     "—" if row["recall"] is None else f"{row['recall']:.4f}",
                                     "—" if row["f1"] is None else f"{row['f1']:.4f}",
                                     "—" if row["mean_s"] is None else f"{row['mean_s']:.4f}",
                                     "—" if row["mae_s"] is None else f"{row['mae_s']:.4f}"] for row in sweep])
        self.eval_note.setText(
            f"未设置信度过滤时：TP {evaluation['tp']}、FP {evaluation['fp']}、FN {evaluation['fn']}。"
            "指标只适用于当前记录和所导入参考，不是本地模型总体性能结论。")

    def _export_evaluation(self):
        if not self.evaluation:
            QtWidgets.QMessageBox.information(self, "评估导出", "请先运行评估。")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "导出评估结果", "pick_evaluation.json", "JSON (*.json)")
        if path:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(review._json_safe(self.evaluation), handle, ensure_ascii=False, indent=2, allow_nan=False)
            self.eval_note.setText("评估指标、匹配明细和阈值扫描已导出。")
