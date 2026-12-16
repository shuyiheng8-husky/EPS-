"""新增数据处理与人工复核界面的离屏测试。"""
import os
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
import pytest
from obspy import UTCDateTime
from PyQt5 import QtWidgets

from epsapp import core, dataproc
from epsapp.datatab import DataProcessTab
from epsapp.tabs import EventTab, WaveTab


def _ds():
    n = 2000
    rng = np.random.default_rng(7)
    return core.Dataset(files=[], data={c: rng.normal(1000, 3, n) for c in core.COMPONENTS},
                        sps=100.0, start=UTCDateTime("2026-01-01T00:00:00"),
                        network="YZ", station="GUI1", location="00",
                        channels={"Z": "BHZ", "N": "BHN", "E": "BHE"})


def _result():
    return {"kind": "ml", "model": "EQTransformer", "weights": "instance",
            "events": [{"on": 2.0, "off": 5.0, "duration": 3.0, "peak_t": 3.5,
                        "confidence": .8, "fdom": np.nan}],
            "picks": [{"phase": "P", "time": 3.0, "peak_t": 3.0, "confidence": .9},
                      {"phase": "S", "time": 4.2, "peak_t": 4.2, "confidence": .8}],
            "probabilities": {"P": [], "S": [], "Detection": []}, "cft": None, "cft_t": None,
            "start_index": 0, "end_index": 2000, "processed_segments": 1, "skipped_segments": 0,
            "thresholds": {"P": .1, "S": .1, "detection": .3}}


def test_event_review_preserves_original_and_emits_changes(monkeypatch):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tab = EventTab()
    ds = _ds()
    tab.set_data(ds, core.ProcParams(unit="counts"))
    result = _result()
    tab._done(result)
    emitted = []
    tab.result_ready.connect(emitted.append)
    tab.table.selectRow(1)  # P
    tab._set_review_status("accepted")
    assert result["picks"][0]["status"] == "accepted"
    assert result["picks"][0]["history"][-1]["previous"] == "candidate"
    monkeypatch.setattr(QtWidgets.QInputDialog, "getDouble", lambda *args, **kwargs: (3.25, True))
    tab.table.selectRow(1)
    tab._edit_selected_pick()
    assert result["picks"][0]["time"] == 3.25
    assert result["picks"][0]["original_time"] == 3.0
    assert result["picks"][0]["review_edited"] is True
    tab.table.selectRow(0)
    tab._delete_selected()
    assert result["events"] == []
    assert len(emitted) == 3
    tab.close()
    app.processEvents()


def test_quality_layer_is_separate_and_keeps_absolute_slice_offset():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ds = _ds()
    wave = WaveTab()
    wave.refresh(ds, ds.data, _result(), unit="counts")
    event_count = len(wave.event_items)
    wave.set_quality([{"kind": "尖峰候选", "code": "spike", "comp": "N",
                       "t0": 12.0, "seconds": .02, "i0": 1200, "i1": 1202}])
    assert len(wave.event_items) == event_count
    assert len(wave.quality_items) == 1
    region = wave.quality_items[0]
    assert isinstance(region, pg.LinearRegionItem)
    assert [float(v) for v in region.getRegion()] == [12.0, 12.02]
    assert region in wave.plots[1].items
    assert region not in wave.plots[0].items
    wave.btn_quality.setChecked(False)
    assert wave.quality_items == []
    wave.close()
    app.processEvents()


def test_data_tab_evaluation_and_association_widgets():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tab = DataProcessTab()
    ds = _ds()
    tab.set_data(ds, core.ProcParams(unit="counts"))
    result = _result()
    tab.current_result_provider = lambda: result
    tab.reference_picks = [{"phase": "P", "time": 3.1}, {"phase": "S", "time": 4.0}]
    tab.eval_tolerance.setValue(.5)
    tab._evaluate()
    assert tab.eval_table.rowCount() == 5
    assert tab.evaluation["default_threshold"]["tp"] == 2
    assert tab.evaluation["default_threshold"]["fp"] == 0
    tab.records_provider = lambda: [
        {"station": "A", "start": str(ds.start), "result": result},
        {"station": "B", "start": str(ds.start + 10),
         "result": {"events": [{"on": -7.0, "off": -4.0, "peak_t": -6.5}], "picks": []}},
    ]
    tab._associate()
    assert len(tab.associations) == 1
    assert tab.assoc_table.rowCount() == 1
    tab.close()
    app.processEvents()


def test_main_window_syncs_response_and_retains_derived_source(monkeypatch):
    from epsapp.main import MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = MainWindow()
    ds = _ds()
    window.ds = ds
    monkeypatch.setattr(window, "apply", lambda: None)
    shifted = dataproc.shift_dataset_time(ds, 2.5)
    window._use_derived_dataset(shifted)
    assert window.ds is shifted
    assert window._retained_ds[-1] is ds
    assert float(ds.start - UTCDateTime("2026-01-01T00:00:00")) == 0
    assert float(window.ds.start - UTCDateTime("2026-01-01T00:00:00")) == 2.5
    monkeypatch.setattr("epsapp.dataproc.load_response",
                        lambda path: SimpleNamespace(kind="paz", data={}))
    window._response_selected("example.pz")
    assert window.side.response_path == "example.pz"
    assert window.tab_research.ppsd.inventory_path == ""
    window.close()
    app.processEvents()
