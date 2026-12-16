"""SeisBench 适配层的离线测试；模拟后端不代表真实模型精度。"""
import csv
import os
from types import SimpleNamespace

import numpy as np
import pytest
from obspy import Stream, Trace, UTCDateTime

from epsapp import core, ml_pick


def _dataset(seconds=61.0, sps=50.0):
    n = int(seconds * sps)
    rng = np.random.default_rng(20261217)
    data = {c: rng.normal(1000, 20, n) for c in core.COMPONENTS}
    return core.Dataset(
        files=[], data=data, sps=sps, start=UTCDateTime("2026-01-01T00:00:00"),
        network="YZ", station="ML01", location="00",
        channels={"Z": "BHZ", "N": "BHN", "E": "BHE"},
    )


class FakeModel:
    """复现 annotate + classify_aggregate 合约，不加载 Torch 或模型权重。"""

    def __init__(self, with_detection=True):
        self.with_detection = with_detection
        self.default_args = {"overlap": 3000}
        self.calls = []
        self.argdicts = []

    def annotate(self, stream, **kwargs):
        self.calls.append((stream, kwargs))
        start = stream[0].stats.starttime
        duration = float(stream[0].stats.endtime - start)
        n = int(round(duration * 100.0)) + 1
        t = np.arange(n) / 100.0
        traces = []
        for phase, center in (("P", 12.5), ("S", 25.0)):
            values = 0.9 * np.exp(-0.5 * ((t - center) / 0.3) ** 2)
            traces.append(Trace(values, header={
                "network": "YZ", "station": "ML01", "location": "00",
                "channel": "FakeModel_" + phase, "sampling_rate": 100.0,
                "starttime": start,
            }))
        if self.with_detection:
            values = np.where((t >= 10.0) & (t <= 30.0), 0.8, 0.0)
            traces.append(Trace(values, header={
                "network": "YZ", "station": "ML01", "location": "00",
                "channel": "FakeModel_Detection", "sampling_rate": 100.0,
                "starttime": start,
            }))
        return Stream(traces)

    def classify_aggregate(self, annotations, argdict):
        self.argdicts.append(argdict)
        start = annotations[0].stats.starttime
        picks = [
            SimpleNamespace(phase="P", peak_time=start + 12.5, peak_value=0.82),
            SimpleNamespace(phase="S", peak_time=start + 25.0, peak_value=0.73),
        ]
        detections = []
        if self.with_detection:
            detections = [SimpleNamespace(start_time=start + 10.0, end_time=start + 30.0, peak_value=0.8)]
        return SimpleNamespace(picks=picks, detections=detections)


def test_eqtransformer_adapter_preserves_time_and_thresholds():
    ds = _dataset()
    original = ds.data["Z"].copy()
    model = FakeModel()
    result = ml_pick.detect_events(
        ds, model_name="EQTransformer", p_threshold=0.2, s_threshold=0.25,
        detection_threshold=0.4, model=model,
    )
    assert len(model.calls) == 1
    stream, kwargs = model.calls[0]
    assert [tr.stats.channel[-1] for tr in stream] == ["Z", "N", "E"]
    assert stream[0].stats.sampling_rate == 50.0  # 重采样由模型预处理完成
    assert kwargs["strict"] is True
    assert kwargs["P_threshold"] == 0.2
    assert kwargs["S_threshold"] == 0.25
    assert kwargs["detection_threshold"] == 0.4
    assert model.argdicts[0]["P_threshold"] == 0.2
    assert np.array_equal(ds.data["Z"], original)
    assert [(p["phase"], p["time"]) for p in result["picks"]] == [("P", 12.5), ("S", 25.0)]
    assert result["events"][0]["on"] == 10.0
    assert result["events"][0]["off"] == 30.0
    assert result["events"][0]["confidence"] == 0.8
    assert result["events"][0]["peak_h"] is None
    assert set(result["probabilities"]) == {"P", "S", "Detection"}
    assert result["probabilities"]["P"][0][0][0] == 0.0


def test_gap_and_short_segment_are_not_imputed():
    ds = _dataset(seconds=170.0)
    # 0~61 s 与 105~170 s 可用；80~95 s 只有 15 秒，必须跳过而不是补零。
    for values in ds.data.values():
        values[61 * 50:80 * 50] = np.nan
        values[95 * 50:105 * 50] = np.nan
    model = FakeModel()
    result = ml_pick.detect_events(ds, model=model)
    assert len(model.calls) == 2
    assert result["processed_segments"] == 2
    assert result["skipped_segments"] == 1
    starts = [float(call[0][0].stats.starttime - ds.start) for call in model.calls]
    assert starts == [0.0, 105.0]
    assert [p["time"] for p in result["picks"]] == [12.5, 25.0, 117.5, 130.0]
    assert all(not 60.0 < p["time"] < 105.0 for p in result["picks"])
    for series in result["probabilities"].values():
        assert len(series) == 2


def test_missing_component_and_short_record_are_rejected():
    ds = _dataset()
    ds.data["N"][:] = np.nan
    with pytest.raises(ValueError, match="三分量同时有效"):
        ml_pick.detect_events(ds, model=FakeModel())
    short = _dataset(seconds=20.0)
    with pytest.raises(ValueError, match="至少 60 秒"):
        ml_pick.detect_events(short, model=FakeModel())


def test_phasenet_does_not_invent_event_detections():
    ds = _dataset(seconds=35.0)
    model = FakeModel(with_detection=False)
    result = ml_pick.detect_events(ds, model_name="PhaseNet", model=model)
    assert result["events"] == []
    assert len(result["picks"]) == 2
    assert "detection_threshold" not in model.calls[0][1]
    assert result["thresholds"]["detection"] is None


def test_ml_summary_does_not_call_probability_an_amplitude():
    ds = _dataset()
    q = {c: {"clip": 0, "noise_um": 0.0} for c in core.COMPONENTS}
    result = ml_pick.detect_events(ds, model=FakeModel())
    text = "\n".join(core.summarize(ds, q, ev=result))
    assert "EQTransformer" in text
    assert "模型概率" in text
    assert "分量峰值" not in text


def test_ml_csv_exports_probabilities_and_model_metadata(tmp_path, monkeypatch):
    from epsapp.main import MainWindow
    from PyQt5 import QtWidgets

    ds = _dataset()
    result = ml_pick.detect_events(ds, model=FakeModel())
    q = {c: {"unit_name": "counts", "offset": 0.0, "raw_min": 0.0, "raw_max": 0.0,
             "clip": 0, "rms_um": 0.0, "noise_um": 0.0, "pgv_um": 0.0}
         for c in core.COMPONENTS}
    output = tmp_path / "ml.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *args, **kwargs: (str(output), "CSV (*.csv)"))
    owner = SimpleNamespace(
        _need_data=lambda: True, ds=ds, q=q,
        tab_hv=SimpleNamespace(result=None), tab_evt=SimpleNamespace(result=result),
        status=SimpleNamespace(showMessage=lambda _text: None),
    )
    MainWindow.export_csv(owner)
    with output.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    assert ["模型", "EQTransformer", "预训练权重", "instance"] in rows
    assert ["事件开始(s)", "结束(s)", "时长(s)", "检测置信度", "审核状态", "原开始(s)", "原结束(s)"] in rows
    assert ["震相", "到时(s)", "拾取置信度", "模型", "权重", "审核状态", "原到时(s)", "人工修改"] in rows
    assert ["P", "12.5", "0.82", "EQTransformer", "instance", "candidate", "12.5", "False"] in rows
    assert ["S", "25.0", "0.73", "EQTransformer", "instance", "candidate", "25.0", "False"] in rows


def test_event_tab_displays_ml_picks_and_probabilities():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5 import QtWidgets
    from epsapp.tabs import EventTab

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tab = EventTab()
    ds = _dataset()
    tab.set_data(ds, core.ProcParams(unit="counts"))
    tab.method.setCurrentIndex(1)
    result = ml_pick.detect_events(ds, model=FakeModel())
    received = []
    tab.result_ready.connect(received.append)
    tab._done(result)
    assert tab.table.rowCount() == 3
    assert tab._jump_times == [10.0 + 10.0, 12.5, 25.0]
    assert len(tab.pick_items) == 2
    assert len(tab.prob_curves["P"].getData()[0]) > 10
    y0, y1 = tab.p_cft.getViewBox().viewRange()[1]
    assert -1.0 < y0 < y1 < 2.0  # 到时秒数不得进入概率纵轴范围
    assert received and received[0] is result
    tab._dbl(1, 0)  # 只检查不会越界；实际跳转由 MainWindow 接收
    tab.close()
    app.processEvents()


def test_wave_tab_marks_event_region_and_both_phases(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pyqtgraph as pg
    from PyQt5 import QtWidgets
    from epsapp import widgets
    monkeypatch.setattr(widgets, "user_cmap_dir", lambda: str(tmp_path))
    from epsapp.tabs import WaveTab

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ds = _dataset()
    result = ml_pick.detect_events(ds, model=FakeModel())
    tab = WaveTab()
    tab.refresh(ds, ds.data, result, unit="counts")
    regions = [item for item in tab.event_items if isinstance(item, pg.LinearRegionItem)]
    lines = [item for item in tab.event_items if isinstance(item, pg.InfiniteLine)]
    assert len(regions) == 1
    assert len(lines) == 2
    assert sorted(float(line.value()) for line in lines) == [12.5, 25.0]
    tab.close()
    app.processEvents()
