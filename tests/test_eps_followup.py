"""Follow-up checks for the source audit. Do not weaken the assertions.
The original file was specified as C:\\Users\\husky\\Downloads\\test_eps_followup.py.
These cases keep the stated scientific checks: flat H/V, illegal filters,
lossless counts, channel conflicts, empty long-record quality, and config rollback.
"""
import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epsapp import core, longrec


def _trace(channel, values, start=0.0, station="S", network="YZ", location="", sps=100.0):
    class Stats:
        pass

    class Trace:
        pass

    stats = Stats()
    stats.channel = channel
    stats.station = station
    stats.network = network
    stats.location = location
    stats.sampling_rate = sps
    stats.starttime = start
    tr = Trace()
    tr.stats = stats
    tr.data = np.asarray(values)
    return tr


def _dataset(z, n, e, fs=100.0):
    return core.Dataset(files=[], data={"Z": z, "N": n, "E": e},
                        sps=fs, start=0.0, channels={"Z": "BHZ", "N": "BHN", "E": "BHE"})


def test_flat_hvsr_has_no_resonance_or_thickness():
    rng = np.random.default_rng(73)
    x = rng.normal(size=12000)
    ds = _dataset(x.copy(), x.copy(), x.copy())
    hp = core.HVParams(win=10, antitrigger=False, reject_clip=False)
    try:
        result = core.compute_hvsr(ds, core.ProcParams(), hp)
    except ValueError:
        return
    assert result.get("clear") is False
    for key in ("f0", "thickness_vs"):
        value = result.get(key)
        assert value is None or not np.isfinite(value), (key, value)
    assert "A" in result and np.asarray(result["A"]).size > 0


def test_invalid_filter_rejected_even_with_gap():
    x = np.ones(1000)
    x[500] = np.nan
    ds = _dataset(x, x.copy(), x.copy())
    with pytest.raises(ValueError):
        core.process(ds, core.ProcParams(unit="counts", ftype="bandpass", fmin=1, fmax=60))


def test_long_raw_count_is_not_rounded(tmp_path):
    mm = longrec._memmap(str(tmp_path / "counts.dat"), 10)
    longrec._place_trace(
        _trace("BHZ", [16777217, 11, 12]),
        {"Z": mm}, {"Z": []}, "S", 100.0, 0.0, 10, "YZ", "")
    assert int(mm[0]) == 16777217


@pytest.mark.parametrize("channel", ["BHZ", "HHZ"])
def test_long_conflict_does_not_silently_replace_original(channel):
    data = {"Z": np.full(10, np.nan, dtype=np.float32)}
    covered = {"Z": []}
    longrec._place_trace(
        _trace("BHZ", [10, 11, 12]), data, covered, "S", 100.0, 0.0, 10, "YZ", "")
    try:
        longrec._place_trace(
            _trace(channel, [99, 100], start=0.01),
            data, covered, "S", 100.0, 0.0, 10, "YZ", "")
    except ValueError:
        pass
    assert np.array_equal(np.asarray(data["Z"][:3]), np.asarray([10, 11, 12], dtype=np.float32))


def test_missing_long_channel_is_not_zero_noise(monkeypatch):
    from epsapp import archive
    monkeypatch.setattr(archive, "load_quality", lambda *a, **k: None)
    monkeypatch.setattr(archive, "save_quality", lambda *a, **k: None)
    empty = np.full(1000, np.nan)
    ds = _dataset(empty, empty.copy(), empty.copy())
    rows = longrec.quality(ds, core.ProcParams(unit="counts"))
    for key in ("rms_um", "pgv_um", "noise_um", "pgv_t"):
        value = rows["Z"][key]
        assert value is None or not np.isfinite(value), (key, value)


def test_config_first_creation_failure(tmp_path, monkeypatch):
    from epsapp import instrument
    calls = {"n": 0}
    real = os.replace

    def boom(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", boom)
    names = ["syscfg.lst", "MEMO.lst", "TIMCTRL.LST"]
    pairs = [(str(tmp_path / name), "x\r\n") for name in names]
    with pytest.raises(OSError):
        instrument._commit_texts(pairs)
    for name in names:
        assert not (tmp_path / name).exists()


def test_config_missing_fields_inserted_before_closing_delimiter(tmp_path):
    from epsapp import instrument
    path = tmp_path / "syscfg.lst"
    path.write_text("***\nSample rate(SPS): 100\n***\n", encoding="ascii")
    cfg = {
        "length_kind": "time",
        "rate": "100",
        "length": "1",
        "startup": "Time",
        "gps": "Continue",
        "link": "None",
        "level": "1",
        "gps_interval": "1",
    }
    memo = {"loc": "04", "sta": "S1638", "net": "YZ", "person": "AB"}
    instrument.write_card(
        str(tmp_path), cfg, memo, [("2026-01-01-00-00", "2026-01-01-01-00")], [])
    lines = [s.strip() for s in path.read_text(encoding="gbk").splitlines() if s.strip()]
    assert lines[0].startswith("***") and lines[-1].startswith("***")
    assert any("GPS interval time(hour)" in s for s in lines[1:-1])
