"""BUG 修复和科研算法的可重复检查。不把 80 分钟回归数字写死成函数返回值。"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from obspy import Stream, Trace, UTCDateTime

from epsapp import core, longrec, research


def _trace(net, sta, n, channel="BHZ", sps=100.0, location="", start="2026-01-01T00:00:00", data=None):
    if data is None:
        data = np.ones(int(n), dtype=np.int32)
    tr = Trace(np.asarray(data))
    tr.stats.network = net
    tr.stats.station = sta
    tr.stats.location = location
    tr.stats.channel = channel
    tr.stats.sampling_rate = sps
    tr.stats.starttime = UTCDateTime(start)
    return tr


def test_bh1_is_not_renamed_to_north():
    assert core._comp_of("BH1") == ""
    assert core._comp_of("BHN") == "N"
    assert core._comp_of("BHZ") == "Z"
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "a.mseed")
    Stream([
        _trace("YZ", "S1", 800, "BHZ"),
        _trace("YZ", "S1", 800, "BH1", data=np.full(800, 7, dtype=np.int32)),
        _trace("YZ", "S1", 800, "BHE"),
    ]).write(path, format="MSEED")
    ds = core.load_dataset([path])
    assert np.isfinite(ds.data["Z"]).all()
    assert np.isfinite(ds.data["E"]).all()
    assert not np.isfinite(ds.data["N"]).any()
    assert not np.any(np.nan_to_num(ds.data["N"], nan=-1) == 7)


def test_same_station_name_stays_split_by_network_and_rate():
    folder = tempfile.mkdtemp()
    files = []
    specs = [
        ("XX", "DUP", "", 100.0, 500),
        ("YY", "DUP", "", 100.0, 700),
        ("YY", "DUP", "", 40.0, 900),
        ("YY", "DUP", "01", 100.0, 600),
    ]
    for i, (net, sta, loc, sps, n) in enumerate(specs):
        path = os.path.join(folder, f"{i}.mseed")
        Stream([_trace(net, sta, n, "BHZ", sps, loc),
                _trace(net, sta, n, "BHN", sps, loc),
                _trace(net, sta, n, "BHE", sps, loc)]).write(path, format="MSEED")
        files.append(path)
    ds = core.load_dataset(files)
    keys = {(s.network, s.station, s.location, round(s.sps, 3), int(s.npts)) for s in ds.stations}
    assert keys == {
        ("XX", "DUP", "", 100.0, 500),
        ("YY", "DUP", "", 100.0, 700),
        ("YY", "DUP", "", 40.0, 900),
        ("YY", "DUP", "01", 100.0, 600),
    }
    assert all(len(s.segments) == 3 for s in ds.stations)
    assert all(s.log is None for s in ds.stations)


def test_gap_warmup_matches_python_and_restarts():
    import ctypes
    nsta, nlta, mute = 5, 20, 40
    x = np.ones(280, dtype=np.float64)
    x[90:110] = np.nan
    x[125:145] = 80.0
    x[220:250] = 80.0
    lib = longrec._native()
    assert lib is not None

    def run(use_c):
        on = np.zeros(20, np.int64)
        off = np.zeros(20, np.int64)
        nfound = ctypes.c_int(0)
        bmin = np.full(10, np.nan, np.float32)
        bmax = np.full(10, np.nan, np.float32)
        if use_c:
            state = lib._EpsRec()
            lib.eps_rec_init(ctypes.byref(state))
            engine = lib
        else:
            state = longrec._PyRec()
            engine = None
        longrec._feed_checked(
            engine, x, state, nsta, nlta, mute, 3.0, 1.5,
            on, off, nfound, 20, bmin, bmax, 10, 28)
        if state.open and int(nfound.value) < 20:
            on[int(nfound.value)] = int(state.on_sample)
            off[int(nfound.value)] = len(x) - 1
            nfound.value += 1
        return on[:int(nfound.value)].copy(), off[:int(nfound.value)].copy(), int(state.nfed), int(state.run_nfed)

    c_on, c_off, c_n, c_run = run(True)
    p_on, p_off, p_n, p_run = run(False)
    assert c_n == p_n == len(x)
    assert np.array_equal(c_on, p_on)
    assert np.array_equal(c_off, p_off)
    # 缺口后 125 处的脉冲还在新的预热里，不能触发。220 处已经过了预热。
    assert c_on.size
    assert np.all(c_on >= 200)

    state = lib._EpsRec()
    lib.eps_rec_init(ctypes.byref(state))
    state.nfed = 2 ** 31 + 20
    state.run_nfed = 0
    on = np.zeros(4, np.int64)
    off = np.zeros(4, np.int64)
    nfound = ctypes.c_int(0)
    bmin = np.full(4, np.nan, np.float32)
    bmax = np.full(4, np.nan, np.float32)
    pulse = np.ones(30, dtype=np.float64) * 50
    longrec._feed_checked(lib, pulse, state, nsta, nlta, mute, 2.0, 1.2, on, off, nfound, 4, bmin, bmax, 4, 8)
    assert int(nfound.value) == 0
    assert int(state.nfed) > 2 ** 31
    assert int(state.run_nfed) == 30


def test_recursive_matches_obspy_after_warmup():
    from obspy.signal.trigger import recursive_sta_lta_py
    rng = np.random.default_rng(2)
    x = rng.normal(size=2000)
    nsta, nlta, mute = 10, 80, 160
    ref = recursive_sta_lta_py(x, nsta, nlta)
    got = np.full(x.size, np.nan)
    state = longrec._PyRec()
    import ctypes
    on = np.zeros(10, np.int64)
    off = np.zeros(10, np.int64)
    nfound = ctypes.c_int(0)
    # 直接用 Python 步进，把预热之后的比值留下来
    csta = 1 / nsta
    clta = 1 / nlta
    for i, sample in enumerate(x):
        run = state.run_nfed
        if run == 0:
            state.sta = 0.0
            state.lta = 1e-300
        else:
            a = float(sample) * float(sample)
            state.sta = csta * a + (1 - csta) * state.sta
            state.lta = clta * a + (1 - clta) * state.lta
            if run >= mute and run >= nlta and state.lta != 0:
                got[i] = state.sta / state.lta
        state.nfed += 1
        state.run_nfed += 1
    assert np.allclose(got[mute:], ref[mute:], rtol=1e-4, atol=1e-4)


def test_invalid_band_is_rejected():
    x = np.ones(200)
    try:
        core.apply_filter(x, 100, "bandpass", 10, 80)
    except ValueError as exc:
        assert "奈奎斯特" in str(exc)
    else:
        raise AssertionError("超过奈奎斯特的频带不应该被悄悄改掉")


def test_export_skips_gaps_and_unknown_elevation():
    n = 1000
    z = np.ones(n)
    z[400:500] = np.nan
    ds = core.Dataset(
        files=["x"], data={"Z": z, "N": np.full(n, np.nan), "E": np.ones(n)},
        sps=100.0, start=UTCDateTime("2026-01-01T00:00:00"),
        network="YZ", station="S1", location="04", channels={"Z": "BHZ", "E": "BHE"},
        log=core.LogInfo(),
    )
    folder = tempfile.mkdtemp()
    files = core.export_sac(ds, folder)
    names = [os.path.basename(p) for p in files]
    assert not any(".N" in name for name in names)
    from obspy import read
    got = []
    for p in files:
        if p.endswith(".Z.SAC") or ".Z." in os.path.basename(p):
            got.append(read(p)[0])
    assert len(got) == 2
    assert all(np.isfinite(tr.data).all() for tr in got)
    assert sum(tr.stats.npts for tr in got) == 900
    for tr in got:
        sac = getattr(tr.stats, "sac", None)
        if sac is None:
            continue
        stel = getattr(sac, "stel", None)
        if stel is None and hasattr(sac, "get"):
            stel = sac.get("stel")
        assert stel is None, "未知海拔时不能写 stel=0 之类的假值"


def test_aic_finds_the_step():
    rng = np.random.default_rng(3)
    x = np.concatenate([rng.normal(0, 0.2, 300), rng.normal(0, 2.0, 300)])
    k = research.aic_pick(x)
    assert 280 <= k <= 320


def test_template_finds_the_embedded_wavelet():
    rng = np.random.default_rng(4)
    template = np.sin(np.linspace(0, 12, 80))
    data = rng.normal(0, 0.05, 1000)
    data[400:480] += template
    got = research.match_template(data, template, threshold=0.8, min_sep=80)
    indexes = [h["index"] for h in got["hits"]]
    assert any(abs(i - 400) <= 2 for i in indexes)


def test_travel_time_and_location_and_brune():
    got = research.travel_times(10, 30, "iasp91", phases=("P", "S"))
    phases = {r["phase"] for r in got["rows"]}
    assert "P" in phases and "S" in phases
    assert all(r["time"] > 0 for r in got["rows"])
    stations = [
        dict(name="A", x_km=0, y_km=0), dict(name="B", x_km=30, y_km=0),
        dict(name="C", x_km=0, y_km=30), dict(name="D", x_km=30, y_km=30),
    ]
    src = (12.0, 9.0)
    picks = []
    for s in stations:
        dist = ((s["x_km"] - src[0]) ** 2 + (s["y_km"] - src[1]) ** 2 + 10 ** 2) ** 0.5
        picks.append(dict(station=s["name"], time=1000 + dist / 6.0))
    loc = research.geiger_locate(stations, picks, 6.0, 10.0)
    assert loc["accepted"]
    assert abs(loc["x_km"] - src[0]) < 0.2
    assert abs(loc["y_km"] - src[1]) < 0.2
    poor = research.geiger_locate(stations[:3], picks[:3], 6.0, 10.0)
    assert not poor["accepted"]
    freq = np.linspace(0.3, 15, 60)
    spec = 0.02 / (1 + (freq / 2.5) ** 2)
    fit = research.brune_fit(freq, spec, 0.3, 15)
    assert abs(fit["fc"] - 2.5) < 0.15
    assert abs(research.moment_magnitude(1e16) - (2 / 3) * (16 - 9.1)) < 1e-9


def test_spac_xcorr_engineering_qc():
    freq, dist, speed = 1.5, 80.0, 500.0
    rho = float(__import__("scipy").special.j0(2 * np.pi * freq * dist / speed))
    got = research.spac_velocity(rho, dist, freq)
    assert abs(got["velocity_m_s"] - speed) / speed < 0.05
    a = np.zeros(400)
    a[50:80] = 1
    b = np.zeros(400)
    b[70:100] = 1
    cc = research.ambient_correlation(a, b, 100)
    assert abs(cc["lag_s"] - 0.20) < 0.03
    t = np.arange(0, 2, 0.01)
    eng = research.engineering(0.5 * np.sin(2 * np.pi * 3 * t), 100)
    assert abs(eng["pga"] - 0.5) < 0.05
    x = np.ones(500)
    x[100:160] = np.nan
    x[300:420] = 3
    rows = research.qc_anomalies(x, 100, adc_full_scale=None)
    kinds = {(r["kind"], round(r["seconds"], 3)) for r in rows}
    assert ("缺口", 0.6) in kinds
    assert ("恒值", 1.2) in kinds or any(r["kind"] == "恒值" and abs(r["seconds"] - 1.2) < 0.05 for r in rows)


def test_response_roundtrip():
    sps = 100.0
    t = np.arange(0, 30, 1 / sps)
    vel = np.sin(2 * np.pi * 5 * t)
    inst = core.get_instrument(core.ProcParams())
    _counts, back = research.response_roundtrip(vel, sps, inst)
    taper = __import__("scipy").signal.windows.tukey(vel.size, 0.05)
    target = vel * taper
    a, b = 500, 2500
    err = np.max(np.abs(back[a:b] - target[a:b])) / np.max(np.abs(target[a:b]))
    assert err < 0.05


def test_long_record_keeps_three_stations():
    folder = tempfile.mkdtemp()
    n = longrec.LONG_N + 300
    rng = np.random.default_rng(5)
    long_z = rng.integers(-(2 ** 20), 2 ** 20, n, dtype=np.int32)
    long_n = rng.integers(-(2 ** 20), 2 ** 20, n, dtype=np.int32)
    files = []
    path = os.path.join(folder, "long.mseed")
    Stream([
        _trace("ZZ", "LONG", n, "BHZ", data=long_z),
        _trace("ZZ", "LONG", n, "BHN", data=long_n),
        _trace("ZZ", "LONG", 2000, "BHZ", sps=40.0, data=rng.integers(-1000, 1000, 2000, dtype=np.int32)),
    ]).write(path, format="MSEED")
    files.append(path)
    for net in ("XX", "YY"):
        p = os.path.join(folder, f"{net}.mseed")
        Stream([
            _trace(net, "DUP", 400, "BHZ"),
            _trace(net, "DUP", 400, "BHN"),
            _trace(net, "DUP", 400, "BHE"),
        ]).write(p, format="MSEED")
        files.append(p)
    total = sum(os.path.getsize(p) for p in files)
    assert total >= 32 * 1024 * 1024
    ds = core.load_dataset(files)
    assert ds.npts > longrec.LONG_N
    assert (ds.network, ds.station) == ("ZZ", "LONG")
    keys = {(e["network"], e["station"], round(float(e["sps"]), 3)) for e in ds.catalog}
    assert ("XX", "DUP", 100.0) in keys
    assert ("YY", "DUP", 100.0) in keys
    assert ("ZZ", "LONG", 100.0) in keys
    assert ("ZZ", "LONG", 40.0) in keys
    other = longrec.open_station(files, next(e for e in ds.catalog if e["network"] == "XX"), ds.catalog)
    assert (other.network, other.station) == ("XX", "DUP")
    assert other.npts == 400
    assert len(other.catalog) == len(ds.catalog)


if __name__ == "__main__":
    test_bh1_is_not_renamed_to_north()
    test_same_station_name_stays_split_by_network_and_rate()
    test_gap_warmup_matches_python_and_restarts()
    test_recursive_matches_obspy_after_warmup()
    test_invalid_band_is_rejected()
    test_export_skips_gaps_and_unknown_elevation()
    test_aic_finds_the_step()
    test_template_finds_the_embedded_wavelet()
    test_travel_time_and_location_and_brune()
    test_spac_xcorr_engineering_qc()
    test_response_roundtrip()
    print("fast science checks passed")
    test_long_record_keeps_three_stations()
    print("long record check passed")
