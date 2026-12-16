"""可复现批处理与连续段导出的离线测试。"""
import csv
import json
from dataclasses import asdict

import numpy as np
from obspy import Trace, UTCDateTime, read

from epsapp import core, pipeline


def _write_station(folder, seconds=8.0, sps=100.0):
    folder.mkdir(exist_ok=True)
    n = int(seconds * sps)
    t = np.arange(n) / sps
    start = UTCDateTime("2026-01-02T03:04:05")
    for comp in core.COMPONENTS:
        values = 1000.0 + 10.0 * np.sin(2 * np.pi * 2.0 * t)
        Trace(values, header={
            "network": "YZ", "station": "BAT1", "location": "00",
            "channel": "BH" + comp, "sampling_rate": sps, "starttime": start,
        }).write(str(folder / (comp + ".msd")), format="MSEED", encoding="FLOAT64")
    # 非波形文件必须进入忽略规则，不能被当成地震数据。
    (folder / "station.LOG").write_text("not waveform", encoding="utf-8")
    (folder / "README.TXT").write_text("not waveform", encoding="utf-8")
    return start


def _config(export=True):
    cfg = pipeline.default_pipeline()
    cfg["params"] = asdict(core.ProcParams(unit="counts", ftype="none"))
    cfg["export_sac"] = export
    return cfg


def test_pipeline_roundtrip_manifest_and_unknown_field(tmp_path):
    folder = tmp_path / "record"
    _write_station(folder)
    cfg = _config()
    cfg["hash_content"] = True
    path = pipeline.save_pipeline(tmp_path / "template.json", cfg)
    loaded = pipeline.load_pipeline(path)
    assert pipeline.pipeline_digest(loaded) == pipeline.pipeline_digest(cfg)
    manifest = pipeline.file_manifest([str(folder)], hash_content=True)
    assert len(manifest) == 3
    assert {row["path"].rsplit(".", 1)[-1] for row in manifest} == {"msd"}
    assert all(len(row["sha256"]) == 64 for row in manifest)


def test_run_batch_keeps_folder_together_and_resume(tmp_path):
    folder = tmp_path / "record"
    _write_station(folder)
    bad = tmp_path / "broken.sac"
    bad.write_text("not a waveform", encoding="utf-8")
    output = tmp_path / "out"
    report = pipeline.run_batch([str(folder), str(bad)], _config(), output, resume=True)
    assert (report["done"], report["failed"]) == (1, 1)
    assert report["results"][0]["source"] == str(folder)
    complete = output / "YZ.BAT1.00.100" / "complete.json"
    assert complete.is_file()
    metadata = json.loads(complete.read_text(encoding="utf-8"))
    assert metadata["npts"] == 800  # 文件夹整体读取，不是只读一个 MSD 文件后重复处理
    assert len(metadata["sac"]["files"]) == 3
    with (complete.parent / "quality.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["component"] for row in rows] == ["Z", "N", "E"]
    assert all(row["unit_name"] == "μm/s" for row in rows)
    again = pipeline.run_batch([str(folder), str(bad)], _config(), output, resume=True)
    assert (again["done"], again["skipped"], again["failed"]) == (0, 1, 1)


def test_export_sac_splits_gap_without_modifying_input(tmp_path):
    sps, n = 100.0, 1000
    t = np.arange(n) / sps
    data = {c: (1000.0 + np.sin(2 * np.pi * t)).astype(float) for c in core.COMPONENTS}
    for values in data.values():
        values[400:450] = np.nan
        values[200] += 10000.0
    ds = core.Dataset(files=[], data=data, sps=sps,
                      start=UTCDateTime("2026-01-02T00:00:00"), network="YZ",
                      station="GAP1", location="00",
                      channels={"Z": "BHZ", "N": "BHN", "E": "BHE"})
    before = {c: values.copy() for c, values in data.items()}
    scan_only = pipeline.run_pipeline(ds, _config(export=False))
    assert any(row["code"] == "gap" for row in scan_only["anomalies"])
    assert scan_only["repaired_samples"] == {}
    cfg = _config()
    cfg.update(repair_short_spikes=True, repair_max_seconds=0.2,
               notch=True, notch_frequency=40.0, notch_harmonics=False)
    result = pipeline.run_pipeline(ds, cfg)
    for comp in core.COMPONENTS:
        np.testing.assert_equal(ds.data[comp], before[comp])  # 同时比较 NaN 位置
        assert np.isnan(result["processed"][comp][400:450]).all()
    out = pipeline.export_processed_sac(ds, result["processed"], str(tmp_path / "sac"), "counts")
    zfiles = sorted(path for path in out["files"] if ".BHZ." in path)
    assert len(zfiles) == 2
    first, second = [read(path)[0] for path in zfiles]
    assert first.stats.npts == 400
    assert second.stats.npts == 550
    assert float(second.stats.starttime - ds.start) == 4.5
    assert np.isfinite(first.data).all() and np.isfinite(second.data).all()


def test_stop_on_error_and_invalid_template(tmp_path):
    bad = tmp_path / "bad.sac"
    bad.write_text("bad", encoding="utf-8")
    cfg = _config(export=False)
    cfg["on_error"] = "stop"
    report = pipeline.run_batch([str(bad)], cfg, tmp_path / "out")
    assert report["failed"] == 1
    cfg = _config()
    cfg["params"]["ftype"] = "bandpass"
    cfg["params"]["fmin"] = 2.0
    cfg["params"]["fmax"] = 1.0
    try:
        pipeline.validate_pipeline(cfg)
    except ValueError as exc:
        assert "频带" in str(exc)
    else:
        raise AssertionError("非法带通模板必须被拒绝")
