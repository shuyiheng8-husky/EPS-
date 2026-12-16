"""数据可信化处理的离线数值测试。"""
import os

import numpy as np
import pytest
from obspy import UTCDateTime, read_inventory

from epsapp import core, dataproc


def _dataset(seconds=20, sps=50.0):
    n = int(seconds * sps)
    t = np.arange(n) / sps
    return core.Dataset(
        files=[], sps=sps, start=UTCDateTime("2026-01-01T00:00:00"),
        network="YZ", station="ML01", location="00",
        channels={"Z": "BHZ", "N": "BHN", "E": "BHE"},
        data={"Z": np.sin(t), "N": np.cos(t), "E": np.sin(t + 0.3)},
    )


def _stationxml(path, start="2025-01-01T00:00:00", end="2027-01-01T00:00:00"):
    text = f'''<?xml version="1.0" encoding="UTF-8"?>
<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/1" schemaVersion="1.1">
 <Source>EPS test</Source><Created>2026-01-01T00:00:00</Created>
 <Network code="YZ"><Station code="ML01"><Latitude>30</Latitude><Longitude>110</Longitude>
 <Elevation>0</Elevation><Site><Name>test</Name></Site>
 <Channel code="BHZ" locationCode="00" startDate="{start}" endDate="{end}">
 <Latitude>30</Latitude><Longitude>110</Longitude><Elevation>0</Elevation><Depth>0</Depth>
 <Azimuth>0</Azimuth><Dip>-90</Dip><SampleRate>50</SampleRate><Response>
 <InstrumentSensitivity><Value>1000</Value><Frequency>1</Frequency>
 <InputUnits><Name>M/S</Name></InputUnits><OutputUnits><Name>COUNTS</Name></OutputUnits>
 </InstrumentSensitivity><Stage number="1"><PolesZeros>
 <InputUnits><Name>M/S</Name></InputUnits><OutputUnits><Name>COUNTS</Name></OutputUnits>
 <PzTransferFunctionType>LAPLACE (RADIANS/SECOND)</PzTransferFunctionType>
 <NormalizationFactor>1</NormalizationFactor><NormalizationFrequency>1</NormalizationFrequency>
 <Zero number="0"><Real>0</Real><Imaginary>0</Imaginary></Zero>
 <Pole number="0"><Real>-6.2831853</Real><Imaginary>0</Imaginary></Pole>
 </PolesZeros><StageGain><Value>1000</Value><Frequency>1</Frequency></StageGain></Stage>
 </Response></Channel></Station></Network></FDSNStationXML>'''
    path.write_text(text, encoding="utf-8")
    return path


def test_stationxml_response_selection_curve_and_core_integration(tmp_path):
    path = _stationxml(tmp_path / "response.xml")
    source = dataproc.load_response(path)
    ds = _dataset()
    curve = dataproc.response_curve(source, ds, sps=50)
    assert np.isfinite(curve["amplitude"][1:]).all()
    assert "不再除" in curve["note"]
    params = core.ProcParams(unit="vel", ftype="none", response_path=str(path))
    out = core.to_physical(ds.data["Z"], ds.sps, params, ds=ds, comp="Z")
    assert np.isfinite(out).all()
    assert not np.allclose(out, ds.data["Z"])
    ds.data["Z"][100:110] = np.nan
    with_gap = core.to_physical(ds.data["Z"], ds.sps, params, ds=ds, comp="Z")
    assert np.isnan(with_gap[100:110]).all()
    assert np.isfinite(with_gap[:100]).all()


def _stationxml_three(path):
    _stationxml(path)
    text = path.read_text(encoding="utf-8")
    start = text.index(' <Channel code="BHZ"')
    end = text.index("</Channel>", start) + len("</Channel>")
    block = text[start:end]
    channels = "".join(block.replace('code="BHZ"', f'code="BH{comp}"') for comp in core.COMPONENTS)
    path.write_text(text[:start] + channels + text[end:], encoding="utf-8")
    return path


def test_external_response_reaches_spectra_events_and_gap_quality(tmp_path):
    path = _stationxml_three(tmp_path / "three.xml")
    ds = _dataset()
    params = core.ProcParams(unit="vel", ftype="none", response_path=str(path))
    spectra = core.compute_spectra(ds, params, i0=100, i1=900, seg_seconds=2.0)
    assert all(np.isfinite(spectra[c]["psd"]).all() for c in core.COMPONENTS)
    events = core.detect_events(ds, params, fmin=1, fmax=10, sta=.2, lta=1,
                                start_index=100, end_index=900)
    assert events["start_index"] == 100 and events["end_index"] == 900
    ds.data["Z"][200:210] = np.nan
    quality = core.quality_stats(ds, params)
    assert np.isfinite(quality["Z"]["pgv_t"])
    with_gap = core.detect_events(ds, params, fmin=1, fmax=10, sta=.2, lta=1)
    assert np.isnan(with_gap["cft"][200:210]).all()


def test_response_rejects_wrong_station_and_cross_epoch(tmp_path):
    path = _stationxml(tmp_path / "response.xml", start="2026-01-01T00:00:10", end="2027-01-01T00:00:00")
    source = dataproc.load_response(path)
    ds = _dataset()
    with pytest.raises(ValueError, match="匹配到 0 个通道"):
        dataproc.response_curve(source, ds)
    other = _dataset()
    other.station = "OTHER"
    with pytest.raises(ValueError, match="匹配到 0 个通道"):
        dataproc.response_curve(source, other)


def test_sacpz_read_curve_and_correction(tmp_path):
    path = tmp_path / "BHZ.pz"
    path.write_text("ZEROS 1\n0 0\nPOLES 1\n-6.2831853 0\nCONSTANT 1000\n", encoding="utf-8")
    source = dataproc.load_response(path)
    ds = _dataset()
    curve = dataproc.response_curve(source, ds)
    assert len(curve["freq"]) > 10
    original = ds.data["Z"].copy()
    out = dataproc.correct_response(original, ds.sps, ds.start, ds, "Z", source)
    assert np.isfinite(out).all()
    assert np.array_equal(original, ds.data["Z"])
    bad = original.copy()
    bad[5] = np.nan
    with pytest.raises(ValueError, match="不能跨缺口"):
        dataproc.correct_response(bad, ds.sps, ds.start, ds, "Z", source)


def test_parse_log_and_clock_drift(tmp_path):
    path = tmp_path / "EPS.LOG"
    path.write_text(
        "@2026-01-01 00:00:00 EPS:Ver:ABC SPS=50\n"
        "#2026-01-01 00:00:00 Clk_Err=10 GPS=LOCK\n"
        "#2026-01-01 01:00:00 Clk_Err=20 GPS=LOCK\n", encoding="gbk")
    log = core.parse_log(str(path))
    ds = _dataset()
    ds.log = log
    rows = dataproc.timing_report(ds)
    assert sum(r["kind"] == "时钟误差记录" for r in rows) == 2
    drift = dataproc.estimate_clock_drift(ds, clock_unit="ms")
    assert drift["samples"] == 2
    assert drift["drift_ppm"] == pytest.approx(0.01 / 3600 * 1e6)
    with pytest.raises(ValueError, match="单位"):
        dataproc.estimate_clock_drift(ds, clock_unit="unknown")


def test_time_shift_returns_copy_and_does_not_change_original():
    ds = _dataset()
    out = dataproc.shift_dataset_time(ds, 2.5)
    assert float(out.start - ds.start) == 2.5
    assert out.data["Z"] is ds.data["Z"]
    assert not hasattr(ds, "time_correction")


def test_anomaly_scan_and_short_repair_preserve_original_gap():
    sps = 100.0
    rng = np.random.default_rng(42)
    x = rng.normal(size=2000)
    x[500] += 1000
    x[100:110] = np.nan
    expected = x.copy()
    result = dataproc.scan_anomalies(x, sps, spike_window=0.1)
    assert any(r["code"] == "spike" and r["i0"] <= 500 < r["i1"] for r in result["rows"])
    assert any(r["code"] == "gap" and r["i0"] == 100 for r in result["rows"])
    out, repaired = dataproc.repair_anomalies(x, result["masks"]["spike"], sps, max_seconds=0.02)
    assert repaired[500]
    assert abs(out[500]) < 100
    assert np.isnan(out[100:110]).all()
    assert np.array_equal(x, expected, equal_nan=True)  # 调用方原始数组没有被修改


def test_flat_step_and_manual_step_correction():
    x = np.random.default_rng(7).normal(size=1000)
    x[200:220] = 3.0
    x[600:] += 50.0
    result = dataproc.scan_anomalies(x, 100.0, flat_seconds=0.1, step_sigma=8)
    assert any(r["code"] == "flat" and r["i0"] <= 200 < r["i1"] for r in result["rows"])
    out, step = dataproc.correct_step(x, 600, 100.0, window_seconds=0.5)
    assert abs(step - 50.0) < 0.5  # 前后中位数含随机噪声，不是理想阶跃的精确真值
    assert np.median(out[600:650]) == pytest.approx(np.median(x[600:650]) - step)
    assert x[600] == out[600] + step


def test_notch_reduces_50_hz_and_preserves_gap():
    sps = 200.0
    t = np.arange(2000) / sps
    x = np.sin(2 * np.pi * 50 * t) + 0.1 * np.sin(2 * np.pi * 5 * t)
    x[100:110] = np.nan
    y = dataproc.notch_mains(x, sps, frequency=50, harmonics=False)
    before = np.abs(np.fft.rfft(x[300:1300]))
    after = np.abs(np.fft.rfft(y[300:1300]))
    k = np.argmin(np.abs(np.fft.rfftfreq(1000, 1 / sps) - 50))
    assert after[k] < before[k] * 1e-3  # 50 Hz 至少衰减 1000 倍
    k5 = np.argmin(np.abs(np.fft.rfftfreq(1000, 1 / sps) - 5))
    assert after[k5] > before[k5] * 0.99  # 5 Hz 分量保留
    assert np.isnan(y[100:110]).all()


def test_rotation_and_component_diagnostics():
    n = np.linspace(-1, 1, 100)
    e = np.linspace(1, -1, 100)
    r, t = dataproc.rotate_ne_rt(n, e, 0)
    # ObsPy rotate_ne_rt 的反方位角约定：baz=0 时 R=-N、T=-E。
    assert np.allclose(r, -n)
    assert np.allclose(t, -e)
    info = dataproc.component_diagnostics(n, n, e)
    assert info["common_samples"] == 100
    assert info["n_e_rms_ratio"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="不跨缺口"):
        dataproc.rotate_ne_rt(np.r_[np.nan, n], np.r_[np.nan, e], 0)
