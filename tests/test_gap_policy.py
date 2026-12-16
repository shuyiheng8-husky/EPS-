"""未采集间隔不得被线性插值后送进分析。"""
import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from obspy import Stream, Trace, UTCDateTime

from epsapp import core, longrec


def _trace(start, n, value, channel="BHZ"):
    data = np.full(n, value, dtype=np.float64)
    return Trace(data, header=dict(
        network="YZ", station="S1638", location="04", channel=channel,
        starttime=UTCDateTime(start), sampling_rate=100.0,
    ))


def test_long_gap_is_not_a_line():
    mm = np.zeros(1000, np.float32)
    mm[:100] = 10
    mm[400:] = 50
    gaps = []
    longrec._fill_gaps(mm, [(0, 100), (400, 1000)], "Z", UTCDateTime(0), 100.0, gaps)
    assert len(gaps) == 1
    assert gaps[0]["samples"] == 300
    assert abs(gaps[0]["seconds"] - 3.0) < 1e-9
    assert np.isnan(mm[100:400]).all()
    line = np.linspace(10, 50, 300, endpoint=False)
    assert not np.any(np.isfinite(mm[100:400]) & (np.abs(mm[100:400] - line) < 1))


def _trio(start, n, value):
    return [_trace(start, n, value, channel) for channel in ("BHZ", "BHN", "BHE")]


def test_load_keeps_shutdown_gap():
    sps = 100
    folder = tempfile.mkdtemp()
    p1 = os.path.join(folder, "a.mseed")
    p2 = os.path.join(folder, "b.mseed")
    Stream(_trio("2026-01-01T00:00:00", 20 * sps, 1000.0)).write(p1, format="MSEED")
    Stream(_trio("2026-01-01T00:01:00", 20 * sps, 3000.0)).write(p2, format="MSEED")
    ds = core.load_dataset([p1, p2])
    z = np.asarray(ds.data["Z"])
    assert ds.gaps, "停机间隔必须被记下来"
    assert any(g["seconds"] > 30 for g in ds.gaps)
    assert np.isnan(z).any()
    assert not np.any((z > 1000) & (z < 3000) & np.isfinite(z))
    # 缺口里的窗口不能因为“最安静”被选进 H/V
    params = core.ProcParams(detrend=False, ftype="none", unit="counts")
    hp = core.HVParams(win=2.0, fmin=0.5, fmax=20.0, antitrigger=False, reject_clip=False, nfreq=40)
    # 两侧各补一点噪声，避免整段常数在去趋势后变成零
    rng = np.random.default_rng(1)
    for c in core.COMPONENTS:
        x = np.asarray(ds.data[c], dtype=np.float64)
        finite = np.isfinite(x)
        x[finite] = rng.normal(0, 100, int(finite.sum()))
        ds.data[c] = x
    result = core.compute_hvsr(ds, params, hp)
    gap = next(g for g in ds.gaps if str(g["channel"]).endswith("Z"))
    nwin = int(hp.win * ds.sps)
    kept = 0
    for t, ok in zip(np.asarray(result["starts"]), np.asarray(result["keep"])):
        if not ok:
            continue
        kept += 1
        i = int(round(float(t) * ds.sps))
        assert i + nwin <= gap["i0"] or i >= gap["i1"]
    assert kept >= 3


def test_short_record_is_unchanged():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    files = [os.path.join(root, "E16385T0.314"), os.path.join(root, "E16385T2.355")]
    if not all(os.path.isfile(p) for p in files):
        try:
            pytest.skip("80 分钟测试文件不在项目上一级目录，跳过这条回归，不把它当成失败。")
        except ImportError:
            print("SKIP short record: files missing")
            return
    ds = core.load_dataset(files)
    z = np.asarray(ds.data["Z"])
    assert int(np.isfinite(z).sum()) == 480241
    assert np.isfinite(z[:480241]).all()
    assert int(np.isfinite(ds.data["N"]).sum()) >= 480241
    assert int(np.isfinite(ds.data["E"]).sum()) >= 480241
    params = core.ProcParams()
    q = core.quality_stats(ds, params)
    hv = core.compute_hvsr(ds, params, core.HVParams())
    ev = core.detect_events(ds, params)
    assert abs(q["Z"]["rms_um"] - 0.8380025349156173) < 1e-6
    assert abs(hv["f0"] - 3.1055308448004206) < 1e-6
    assert hv["nwin"] == 37
    assert len(ev["events"]) == 12
    print("short record ok", hv["f0"], hv["nwin"], len(ev["events"]), q["Z"]["rms_um"])


def test_missing_component_is_not_zero():
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "zonly.mseed")
    Stream([_trace("2026-01-01T00:00:00", 5000, 10.0, "BHZ")]).write(path, format="MSEED")
    ds = core.load_dataset([path])
    assert np.isfinite(ds.data["Z"]).all()
    assert not np.isfinite(ds.data["N"]).any()
    assert not np.isfinite(ds.data["E"]).any()
    assert not np.any(ds.data["N"] == 0)
    text = " ".join(ds.errors)
    assert "0" in text and "没有" in text
    try:
        core.compute_hvsr(ds, core.ProcParams(detrend=False, ftype="none"), core.HVParams(win=2.0))
    except ValueError as exc:
        assert "N" in str(exc)
    else:
        raise AssertionError("缺分量时不应该算出三分量 H/V")


def test_sta_lta_restarts_after_gap():
    x = np.r_[np.ones(100), np.full(10, np.nan), np.ones(200)]
    ratio = core.classic_sta_lta(x, 5, 20)
    assert np.allclose(ratio[20:100], 1.0)
    assert np.isnan(ratio[100:130]).all()
    assert np.allclose(ratio[140:], 1.0, atol=1e-6)
    whole = core.classic_sta_lta(np.ones(300), 5, 20)
    assert np.allclose(whole[20:], 1.0)


def test_spectrogram_keeps_gap_on_the_time_axis():
    x = np.sin(np.arange(5000) * 0.1)
    x[2000:3000] = np.nan
    f, t, db = core.spectrogram(x, 100, 0.5, 0.5)
    assert np.isfinite(db).any()
    assert np.isnan(db).any()
    assert t[-1] - t[0] > 40
    f2, t2, db2 = longrec.spectrogram(x, 100, 0.5, 0.5)
    assert db2.shape == db.shape
    assert np.allclose(t, t2)
    same = np.isfinite(db) & np.isfinite(db2)
    assert same.any()
    assert np.allclose(db[same], db2[same])
    clean = np.sin(np.arange(5000) * 0.1)
    fc, tc, dbc = core.spectrogram(clean, 100, 0.5, 0.5)
    assert np.isfinite(dbc).all()
    assert len(tc) == len(t)


def test_new_firmware_config_roundtrip():
    from epsapp import instrument
    folder = tempfile.mkdtemp()
    text = (
        "************************************************************\r\n"
        "Sample rate(SPS)          :100\r\n"
        "Time (Data) of the length :1\r\n"
        "Sample startup mode       :Time\r\n"
        "GPS Operation mode        :Continue\r\n"
        "Default interact mode     :None\r\n"
        "Adjust MiniLevel          :10\r\n"
        "GPS interval time(hour)   :1\r\n"
        "************************************************************\r\n"
    )
    with open(os.path.join(folder, "syscfg.lst"), "wb") as f:
        f.write(text.encode("gbk"))
    data = instrument.read_card(folder)
    assert data["syscfg"]["length_kind"] == "time"
    assert data["syscfg"]["link"] == "None"
    assert data["syscfg"]["gps_interval"] == "1"
    data["syscfg"]["rate"] = "100"
    instrument.write_card(folder, data["syscfg"], {"loc": "04", "sta": "S1638", "net": "YZ"}, [], data["extras"])
    again = instrument.read_card(folder)
    assert again["syscfg"]["length_kind"] == "time"
    assert "Length of the data file" not in open(os.path.join(folder, "syscfg.lst"), "rb").read().decode("gbk")


def test_stream_spectrogram_keeps_gap():
    x = np.sin(np.arange(20000) * 0.05)
    x[8000:12000] = np.nan
    f, t, db, note = longrec._spectrogram_stream(x, 100, 0.5, 0.5, max_cols=30)
    assert note == "最大能量"
    assert np.isnan(db).any() and np.isfinite(db).any()
    assert t[-1] > t[0]
    assert len(t) <= 30


def test_log_axis_line_uses_log10():
    from PyQt5 import QtWidgets
    import pyqtgraph as pg
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    plot = pg.PlotWidget()
    item = plot.getPlotItem()
    item.setLogMode(x=True, y=True)
    freq = pg.InfiniteLine(angle=90, movable=False)
    level = pg.InfiniteLine(angle=0, movable=False)
    item.addItem(freq)
    item.addItem(level)
    freq.setPos(float(np.log10(3.0)))
    level.setPos(float(np.log10(2.0)))
    assert abs(float(freq.value()) - np.log10(3.0)) < 1e-9
    assert abs(float(level.value()) - np.log10(2.0)) < 1e-9
    assert abs(10 ** float(freq.value()) - 3.0) < 1e-9
    assert abs(10 ** float(level.value()) - 2.0) < 1e-9


def test_three_stations_all_kept():
    folder = tempfile.mkdtemp()
    specs = [("YZ", "A01", 1000), ("XX", "A01", 1500), ("YZ", "B02", 800)]
    files = []
    for net, sta, n in specs:
        path = os.path.join(folder, f"{net}_{sta}.mseed")
        traces = []
        for ch in ("BHZ", "BHN", "BHE"):
            tr = _trace("2026-01-01T00:00:00", n, 1.0, ch)
            tr.stats.network = net
            tr.stats.station = sta
            traces.append(tr)
        Stream(traces).write(path, format="MSEED")
        files.append(path)
    ds = core.load_dataset(files)
    names = {(s.network, s.station, int(s.npts)) for s in ds.stations}
    assert names == {("YZ", "A01", 1000), ("XX", "A01", 1500), ("YZ", "B02", 800)}
    assert (ds.network, ds.station) == ("XX", "A01")


def test_event_range_skips_the_other_span():
    n = 8000
    z = np.zeros(n)
    z[500:700] = 80
    z[6000:6200] = 80
    ds = core.Dataset(
        files=[], data={"Z": z, "N": np.zeros(n), "E": np.zeros(n)}, sps=100.0,
        start=UTCDateTime(0), network="YZ", station="T1",
    )
    params = core.ProcParams(detrend=False, ftype="bandpass", fmin=1.0, fmax=20.0, unit="counts")
    kw = dict(fmin=1.0, fmax=20.0, sta=0.2, lta=2.0, thr_on=3.0, thr_off=1.2, min_dur=0.2, comp="Z")
    late = core.detect_events(ds, params, start_index=4000, end_index=8000, **kw)
    early = core.detect_events(ds, params, start_index=0, end_index=3000, **kw)
    assert late["events"] and all(e["on"] >= 40 for e in late["events"])
    assert early["events"] and all(e["on"] < 30 for e in early["events"])
    assert late["start_index"] == 4000


def test_spectrogram_slices_before_choosing_path():
    class Series:
        is_series = True

        def __init__(self, data):
            self.data = data

    x = np.sin(np.arange(8000) * 0.05)
    x[3000:4000] = np.nan
    f1, _t1, db1 = core.spectrogram(np.asarray(x[1000:7000]), 100, 0.5, 0.5)
    f2, _t2, db2 = longrec.spectrogram(Series(x), 100, 0.5, 0.5, 1000, 7000)[:3]
    assert f1.shape == f2.shape and db1.shape == db2.shape
    same = np.isfinite(db1) & np.isfinite(db2)
    assert same.any()
    assert np.allclose(db1[same], db2[same])


def test_stream_chunk_does_not_need_the_whole_matrix():
    n = 2_100_000
    x = np.sin(np.arange(n) * 0.02)
    x[900_000:1_300_000] = np.nan
    _f, t, db, note = longrec._spectrogram_stream(x, 100, 0.5, 0.5, max_cols=40, chunk_windows=64)
    assert note == "最大能量"
    assert db.shape[1] == len(t) <= 40
    assert np.isnan(db).any() and np.isfinite(db).any()


if __name__ == "__main__":
    test_long_gap_is_not_a_line()
    test_load_keeps_shutdown_gap()
    test_missing_component_is_not_zero()
    test_sta_lta_restarts_after_gap()
    test_spectrogram_keeps_gap_on_the_time_axis()
    test_log_axis_line_uses_log10()
    test_new_firmware_config_roundtrip()
    test_stream_spectrogram_keeps_gap()
    test_three_stations_all_kept()
    test_event_range_skips_the_other_span()
    test_spectrogram_slices_before_choosing_path()
    test_stream_chunk_does_not_need_the_whole_matrix()
    try:
        test_short_record_is_unchanged()
    except BaseException as exc:
        if exc.__class__.__name__ != "Skipped":
            raise
        print("short record skipped")
    print("all gap checks passed")
