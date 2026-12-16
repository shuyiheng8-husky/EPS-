"""EPS Analyzer release-blocking regressions from the source audit.
Copy into tests/ and run: python -m pytest -q tests/test_eps_acceptance_regression.py
These tests are expected to expose failures in the audited version. Do not weaken
the assertions to make the old implementation pass. If an API changes, adapt only
the call site while keeping the scientific invariants.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epsapp import core, research
from epsapp.kit import classical_kernels as ck


def _dataset(z, n, e, fs=100.0):
    return core.Dataset(files=[], data={"Z": z, "N": n, "E": e},
                        sps=fs, start=0.0, channels={"Z": "BHZ", "N": "BHN", "E": "BHE"})


def test_short_missing_channel_and_gap_are_not_fatal():
    rng = np.random.default_rng(10)
    z = rng.normal(size=4000)
    z[1000:1100] = np.nan
    e = rng.normal(size=4000)
    ds = _dataset(z, np.full(4000, np.nan), e)
    out = core.process(ds, core.ProcParams(unit="counts", ftype="none"))
    assert np.isfinite(out["Z"][:1000]).all()
    assert np.isnan(out["Z"][1000:1100]).all()
    assert np.isfinite(out["Z"][1100:]).all()
    assert np.isnan(out["N"]).all()
    assert np.isfinite(out["E"]).all()


def test_zero_vertical_hvsr_cannot_produce_physical_peak_or_thickness():
    rng = np.random.default_rng(11)
    ds = _dataset(np.zeros(12000), rng.normal(size=12000), rng.normal(size=12000))
    hp = core.HVParams(win=10, antitrigger=False, reject_clip=False)
    try:
        result = core.compute_hvsr(ds, core.ProcParams(), hp)
    except ValueError:
        return  # explicit rejection of an undefined scientific result
    for key in ("f0", "thickness_vs", "thickness_emp"):
        value = result.get(key)
        assert value is None or not np.isfinite(value), (key, value)
    assert not result.get("reliable", False)


@pytest.mark.parametrize("destination", [1.0, 3.0, 7.0, 123.0])
def test_resampling_metadata_matches_actual_grid(destination):
    fs = 100.0
    x = np.sin(2*np.pi*0.2*np.arange(3000)/fs)
    y, actual_fs = research.preprocess(x, fs, kind="none", taper=0,
                                       resample_to=destination)
    # Allow explicitly documented rational approximation, not false metadata.
    assert actual_fs == pytest.approx(destination, rel=1e-6)
    assert abs(len(y) - len(x)*actual_fs/fs) <= 1


def test_correlation_peak_and_time_axis_use_same_sign():
    a = np.zeros(400)
    b = np.zeros(400)
    a[50:80] = 1
    b[70:100] = 1
    result = research.ambient_correlation(a, b, 100)
    peak_lag = result["lags"][np.argmax(result["cc"])]
    assert result["lag_s"] == pytest.approx(0.2, abs=0.01)
    assert peak_lag == pytest.approx(result["lag_s"], abs=0.01)


def test_actual_qc_page_reports_missing_not_finite_intervals():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt5")
    pytest.importorskip("pyqtgraph")
    from PyQt5 import QtWidgets
    from epsapp.worktabs import QcPage
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    rng = np.random.default_rng(12)
    z, n, e = [rng.normal(size=1000) for _ in range(3)]
    n[300:400] = np.nan
    page = QcPage()
    page.set_data(_dataset(z, n, e), core.ProcParams())
    page.run()
    gaps = [r for r in page.rows if r["kind"] in ("缺口", "边缘空白")]
    assert len(gaps) == 1, gaps
    assert gaps[0]["comp"] == "N"
    assert gaps[0]["t0"] == pytest.approx(3.0)
    assert gaps[0]["seconds"] == pytest.approx(1.0)
    page.close()


def test_kit_aic_template_hvsr_reference():
    rng = np.random.default_rng(3)
    x = np.r_[rng.normal(0, .2, 300), rng.normal(0, 2., 300)]
    assert 280 <= ck.aic_pick(x)[0] <= 320
    t = np.sin(np.linspace(0, 12, 80))
    x = rng.normal(0, .05, 1000)
    x[400:480] += t
    c = ck.normalized_template(x, t)
    assert abs(np.nanargmax(c) - 400) <= 2
    z = np.ones((3,3))
    assert np.allclose(ck.hvsr_stats(z, 2*z, 2*z)["mean"], 2)


def test_kit_location_brune_arias_reference():
    a = np.array([[-1000,-1000,0],[1000,-1000,0],[1000,1000,0],
                  [-1000,1000,0],[0,2000,0],[2000,0,0]], float)
    src = np.array([130,-170,850,2.])
    t = src[3] + np.linalg.norm(a-src[:3],axis=1)/2500
    fit = ck.local_location(a,t,2500,.01,[0,0,600,2.],
                            ([-4000,-4000,1,0],[4000,4000,5000,4]))
    assert np.allclose(fit["origin"], src, atol=1e-4)
    f = np.geomspace(.1,30,100)
    r = ck.brune_fit(f,3/(1+(f/2)**2),.01)
    assert r["corner_hz"] == pytest.approx(2, rel=1e-5)
    assert ck.ground_motion(np.ones(101),100)["arias_m_s"] == pytest.approx(np.pi/(2*9.80665))
