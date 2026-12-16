"""左侧参数栏。"""
from PyQt5 import QtCore, QtWidgets

from . import core
from .widgets import combo, dspin, ispin, labeled

TIP = {
    "unit": "物理单位换算依据说明书中的整机传递函数（速度响应），\n"
            "速度积分得位移、微分得加速度。",
    "inst": "仪器型号决定传递函数的零极点。\nEPS-2(M6Q)：5s~150Hz；EPS-3：10s~150Hz。",
    "sens": "整机灵敏度（说明书给出：EPS-2 为 1.0796×10¹⁰，EPS-3 为 2.0685×10¹⁰ counts/(m/s)）。\n"
            "若仪器做过标定可在此修正。",
    "ftype": "巴特沃斯滤波器。带通最常用：去掉直流漂移与高频噪声。\n零相位（filtfilt）不改变波形相位。",
    "order": "阶数越高，通带边缘越陡，但会有振铃。4 阶适合大多数情况。",
    "time": "坐标轴时间显示方式。仪器记录的是 UTC（世界时），北京时间 = UTC + 8 小时。",
}


class Sidebar(QtWidgets.QScrollArea):
    changed = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setFixedWidth(300)
        box = QtWidgets.QWidget()
        self.setWidget(box)
        v = QtWidgets.QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        mast = QtWidgets.QFrame()
        mast.setObjectName("masthead")
        mv = QtWidgets.QVBoxLayout(mast)
        mv.setContentsMargins(14, 16, 14, 14)
        mv.setSpacing(2)
        title = QtWidgets.QLabel("EPS 数据分析")
        title.setObjectName("appTitle")
        sub = QtWidgets.QLabel("宽频带地震仪  ·  记录查看与场地分析")
        sub.setObjectName("appSub")
        mv.addWidget(title)
        mv.addWidget(sub)
        v.addWidget(mast)
        body = QtWidgets.QWidget()
        pv = QtWidgets.QVBoxLayout(body)
        pv.setContentsMargins(12, 12, 12, 14)
        pv.setSpacing(6)
        v.addWidget(body)

        # ---- 数据 ----
        self.btn_open = QtWidgets.QPushButton("打开文件 / 文件夹…")
        self.btn_open.setObjectName("primary")
        self.btn_open.setCursor(QtCore.Qt.PointingHandCursor)
        self.file_list = QtWidgets.QListWidget()
        self.file_list.setMaximumHeight(110)
        pv.addWidget(self.btn_open)
        pv.addWidget(self.file_list)
        self.btn_inst = QtWidgets.QPushButton("仪器读取 / 写入")
        self.btn_inst.setCursor(QtCore.Qt.PointingHandCursor)
        pv.addWidget(self.btn_inst)

        # ---- 显示与单位 ----
        g1 = QtWidgets.QGroupBox("显示与单位")
        f1 = QtWidgets.QFormLayout(g1)
        f1.setSpacing(6)
        self.unit = combo([(core.UNITS[k][0], k) for k in core.UNITS], TIP["unit"], current=1)
        self.instrument = combo(list(core.INSTRUMENTS), TIP["inst"])
        self.sensitivity = dspin(1.0796e10, 1e6, 1e12, step=1e8, dec=0, tip=TIP["sens"])
        self.time_mode = combo([("北京时间", "beijing"), ("UTC", "utc"), ("相对秒", "rel")], TIP["time"])
        f1.addRow("物理量", self.unit)
        f1.addRow("仪器型号", self.instrument)
        f1.addRow("灵敏度", self.sensitivity)
        f1.addRow("时间轴", self.time_mode)
        pv.addWidget(g1)

        # ---- 滤波 ----
        g2 = QtWidgets.QGroupBox("滤波（仅影响波形显示）")
        f2 = QtWidgets.QFormLayout(g2)
        f2.setSpacing(6)
        self.ftype = combo([("带通", "bandpass"), ("高通", "highpass"), ("低通", "lowpass"), ("不滤波", "none")],
                           TIP["ftype"])
        self.fmin = dspin(0.2, 0.001, 1000, step=0.1, dec=3, suffix="Hz")
        self.fmax = dspin(30.0, 0.01, 5000, step=1, dec=2, suffix="Hz")
        self.order = ispin(4, 1, 8, tip=TIP["order"])
        self.zerophase = QtWidgets.QCheckBox("零相位滤波（推荐）")
        self.zerophase.setChecked(True)
        self.detrend = QtWidgets.QCheckBox("去线性趋势")
        self.detrend.setChecked(True)
        f2.addRow("类型", self.ftype)
        f2.addRow("低频截止", self.fmin)
        f2.addRow("高频截止", self.fmax)
        f2.addRow("阶数", self.order)
        f2.addRow("", self.zerophase)
        f2.addRow("", self.detrend)
        pv.addWidget(g2)

        self.btn_apply = QtWidgets.QPushButton("应用并刷新波形")
        self.btn_apply.setObjectName("primary")
        self.btn_apply.setCursor(QtCore.Qt.PointingHandCursor)
        pv.addWidget(self.btn_apply)

        # ---- 显示选项 ----
        g3 = QtWidgets.QGroupBox("波形显示")
        f3 = QtWidgets.QFormLayout(g3)
        self.decim = combo([("自动抽稀（流畅）", "auto"), ("全采样（最精细）", "full")],
                           "长记录自动抽稀显示，不影响分析精度。")
        f3.addRow("采样显示", self.decim)
        self.station = combo([("尚未打开", None)],
                             "同一批文件里有多台仪器时，在这里切换。六个分析页使用当前这一台。")
        self.session = combo([("全部记录", (0, None))],
                             "记录里如果有长时间停机，频谱、时频、事件和 H/V 默认只分析最长的那一段。波形仍显示全部。")
        f3.addRow("当前台站", self.station)
        f3.addRow("分析范围", self.session)
        pv.addWidget(g3)

        # ---- 导出 ----
        g4 = QtWidgets.QGroupBox("导出")
        f4 = QtWidgets.QVBoxLayout(g4)
        self.btn_sac = QtWidgets.QPushButton("导出 SAC 文件…")
        self.btn_png = QtWidgets.QPushButton("导出当前图为 PNG…")
        self.btn_csv = QtWidgets.QPushButton("导出分析结果 CSV…")
        self.btn_report = QtWidgets.QPushButton("导出分析报告…")
        for b in (self.btn_sac, self.btn_png, self.btn_csv, self.btn_report):
            f4.addWidget(b)
        pv.addWidget(g4)
        pv.addStretch(1)

        hint = QtWidgets.QLabel("提示：把文件或整个文件夹直接拖进窗口即可加载。")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        pv.addWidget(hint)

        self.response_path = ""
        self.instrument.currentIndexChanged.connect(self._sync_sens)
        self.ftype.currentIndexChanged.connect(self._sync_freq)
        self._sync_freq()
        self.time_mode.currentIndexChanged.connect(self.changed.emit)
        self.decim.currentIndexChanged.connect(self.changed.emit)

    def _sync_sens(self):
        inst = core.INSTRUMENTS[self.instrument.currentText()]
        self.sensitivity.setValue(inst["k"])

    def _sync_freq(self):
        t = self.ftype.currentData()
        self.fmin.setEnabled(t in ("bandpass", "highpass"))
        self.fmax.setEnabled(t in ("bandpass", "lowpass"))

    def params(self):
        p = core.ProcParams(
            unit=self.unit.currentData(), instrument=self.instrument.currentText(),
            sensitivity=self.sensitivity.value(), detrend=self.detrend.isChecked(),
            ftype=self.ftype.currentData(), fmin=self.fmin.value(), fmax=self.fmax.value(),
            order=self.order.value(), zerophase=self.zerophase.isChecked(),
            response_path=self.response_path)
        return p

    def set_files(self, files):
        import os
        self.file_list.clear()
        for f in files:
            self.file_list.addItem(f"{os.path.basename(f)}  ({os.path.getsize(f) / 1e6:.2f} MB)")
