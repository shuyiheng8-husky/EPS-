"""可复现、可恢复的批处理流程；输入文件和原始 Dataset 不被覆盖。"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from dataclasses import asdict

import numpy as np

from . import core, dataproc

PIPELINE_VERSION = 1


def default_pipeline():
    return {
        "version": PIPELINE_VERSION,
        "name": "EPS 数据处理",
        "params": asdict(core.ProcParams()),
        "repair_short_spikes": False,
        "repair_max_seconds": 0.2,
        "notch": False,
        "notch_frequency": 50.0,
        "notch_harmonics": True,
        "export_sac": True,
        "hash_content": False,
        "on_error": "continue",
    }


def validate_pipeline(config):
    if not isinstance(config, dict):
        raise ValueError("处理模板必须是 JSON 对象。")
    merged = default_pipeline()
    unknown = set(config) - set(merged)
    if unknown:
        raise ValueError(f"处理模板包含未知字段：{sorted(unknown)}")
    merged.update(config)
    if int(merged["version"]) != PIPELINE_VERSION:
        raise ValueError(f"不支持的处理模板版本 {merged['version']}。")
    merged["params"] = {**asdict(core.ProcParams()), **dict(merged["params"])}
    allowed_params = set(asdict(core.ProcParams()))
    if set(merged["params"]) - allowed_params:
        raise ValueError("处理模板包含未知 ProcParams 参数。")
    params = core.ProcParams(**merged["params"])
    if params.unit not in core.UNITS:
        raise ValueError("处理模板物理量无效。")
    if params.ftype != "none" and params.fmin >= params.fmax and params.ftype in ("bandpass", "bandstop"):
        raise ValueError("处理模板滤波频带无效。")
    if params.response_path:
        dataproc.load_response(params.response_path)  # 在批处理开始前失败，而不是跑一半才失败
    if merged["on_error"] not in ("continue", "stop"):
        raise ValueError("on_error 只能是 continue 或 stop。")
    if not 0 < float(merged["repair_max_seconds"]) <= 5:
        raise ValueError("短异常修复上限必须在 0–5 秒之间。")
    return merged


def save_pipeline(path, config):
    config = validate_pipeline(config)
    path = os.path.abspath(os.fspath(path))
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, path)
    return path


def load_pipeline(path):
    with open(path, "r", encoding="utf-8-sig") as handle:
        return validate_pipeline(json.load(handle))


def pipeline_digest(config):
    blob = json.dumps(validate_pipeline(config), ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def file_manifest(paths, hash_content=False):
    """记录绝对路径、大小、修改时间；可选 SHA-256 内容摘要。"""
    manifest = []
    for path in core.collect_paths(list(paths)):
        suffix = os.path.splitext(path)[1].upper()
        if suffix in core.SKIP_EXT or suffix == ".LOG":
            continue
        path = os.path.abspath(path)
        stat = os.stat(path)
        row = {"path": path, "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
        if hash_content:
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                while True:
                    chunk = handle.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
            row["sha256"] = digest.hexdigest()
        manifest.append(row)
    if not manifest:
        raise ValueError("没有可处理的波形文件。")
    return sorted(manifest, key=lambda r: r["path"])


def _repair_and_notch(ds, config):
    # 扫描与修复独立：即使全部修复开关关闭，也输出异常候选供审核。
    needs_copy = config["repair_short_spikes"] or config["notch"]
    working = __import__("copy").copy(ds) if needs_copy else ds
    if needs_copy:
        working.data = {c: np.asarray(ds.data[c], dtype=np.float64).copy() for c in core.COMPONENTS}
    rows, repaired_counts = [], {}
    for c in core.COMPONENTS:
        scanned = dataproc.scan_anomalies(working.data[c], ds.sps, comp=c)
        rows.extend(scanned["rows"])
        if config["repair_short_spikes"]:
            working.data[c], repaired = dataproc.repair_anomalies(
                working.data[c], scanned["masks"]["spike"], ds.sps,
                max_seconds=config["repair_max_seconds"])
            repaired_counts[c] = int(repaired.sum())
        if config["notch"]:
            working.data[c] = dataproc.notch_mains(
                working.data[c], ds.sps, frequency=config["notch_frequency"],
                harmonics=config["notch_harmonics"])
    return working, rows, repaired_counts


def run_pipeline(ds, config):
    """执行一个台站的处理。可选修复只针对短尖峰，不自动补缺口或修正阶跃。"""
    config = validate_pipeline(config)
    params = core.ProcParams(**config["params"])
    working, anomalies, repaired = _repair_and_notch(ds, config)
    processed = core.process(working, params)
    quality = core.quality_stats(working, params)
    return {"ds": ds, "processed": processed, "quality": quality,
            "anomalies": anomalies, "repaired_samples": repaired, "config": config}


def _safe_name(value):
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or ""))
    return text.strip("._") or "unknown"


def export_processed_sac(ds, processed, folder, unit):
    """按真实连续段导出处理结果，不跨缺口，不把 NaN 写成零。"""
    from obspy import Trace, UTCDateTime

    os.makedirs(folder, exist_ok=True)
    files = []
    scale_name = core.UNITS[unit][1]
    for c in core.COMPONENTS:
        values = np.asarray(processed[c], dtype=np.float64)
        for number, (a, b) in enumerate(core._finite_runs(values), 1):
            trace = Trace(values[a:b].copy(), header={
                "network": ds.network or "", "station": ds.station or "",
                "location": ds.location or "", "channel": (ds.channels or {}).get(c) or ("BH" + c),
                "sampling_rate": float(ds.sps), "starttime": UTCDateTime(ds.start) + a / float(ds.sps),
            })
            name = f"{_safe_name(ds.network)}.{_safe_name(ds.station)}.{_safe_name(ds.location)}." \
                   f"{_safe_name(trace.stats.channel)}.{number:04d}.sac"
            path = os.path.join(folder, name)
            trace.write(path, format="SAC")
            files.append(path)
    return {"files": files, "display_unit": scale_name,
            "note": "SAC 标准头没有统一物理单位字段；单位和处理参数见同目录 metadata.json。"}


def _write_result(result, folder):
    ds = result["ds"]
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "quality.csv"), "w", newline="", encoding="utf-8-sig") as handle:
        fields = ["component", "offset", "raw_min", "raw_max", "clip", "rms_um", "noise_um", "pgv_um", "unit_name"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for c in core.COMPONENTS:
            writer.writerow({"component": c, **{
                k: result["quality"].get(c, {}).get(k) for k in fields if k != "component"}})
    with open(os.path.join(folder, "anomalies.csv"), "w", newline="", encoding="utf-8-sig") as handle:
        fields = ["kind", "comp", "t0", "seconds", "i0", "i1"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in result["anomalies"]:
            writer.writerow({k: row.get(k) for k in fields})
    metadata = {
        "station": f"{ds.network}.{ds.station}.{ds.location}", "start": str(ds.start),
        "sps": float(ds.sps), "npts": int(ds.npts), "repaired_samples": result["repaired_samples"],
        "pipeline_digest": pipeline_digest(result["config"]), "config": result["config"],
    }
    if result["config"]["export_sac"]:
        metadata["sac"] = export_processed_sac(
            ds, result["processed"], folder, result["config"]["params"]["unit"])
        metadata["sac"]["files"] = [os.path.basename(p) for p in metadata["sac"]["files"]]
    with open(os.path.join(folder, "metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2, default=str)
    return metadata


def run_batch(paths, config, output_dir, resume=True, progress=None):
    """顺序处理多个文件／文件夹；某台失败可记录并继续，完成标识支持断点跳过。"""
    config = validate_pipeline(config)
    manifest = file_manifest(paths, hash_content=config["hash_content"])
    output_dir = os.path.abspath(os.fspath(output_dir))
    os.makedirs(output_dir, exist_ok=True)
    digest = pipeline_digest(config)
    source_digest = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    save_pipeline(os.path.join(output_dir, "pipeline.json"), config)
    with open(os.path.join(output_dir, "sources.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    rows = []
    # 任务边界与用户选择的文件／文件夹一致。文件夹内多个 MSD 文件属于同一条记录，
    # 不能按 manifest 逐文件拆开；manifest 只负责记录全部输入文件的来源摘要。
    sources = [os.path.abspath(os.fspath(path)) for path in paths]
    for index, path in enumerate(sources, 1):
        ds = None
        try:
            if progress:
                progress(f"正在读取 {index}/{len(sources)}：{os.path.basename(path)}")
            loaded = core.load_dataset([path])
            ds = loaded
            stations = list(getattr(loaded, "stations", None) or []) or [loaded]
            for station in stations:
                ident = f"{station.network}.{station.station}.{station.location}.{station.sps:g}"
                folder = os.path.join(output_dir, _safe_name(ident))
                complete = os.path.join(folder, "complete.json")
                if resume and os.path.isfile(complete):
                    with open(complete, "r", encoding="utf-8") as handle:
                        old = json.load(handle)
                    if old.get("pipeline_digest") == digest and old.get("source_digest") == source_digest:
                        rows.append({"source": path, "station": ident, "status": "skipped", "output": folder})
                        continue
                result = run_pipeline(station, config)
                metadata = _write_result(result, folder)
                metadata.update({"source_digest": source_digest})
                with open(complete + ".tmp", "w", encoding="utf-8") as handle:
                    json.dump(metadata, handle, ensure_ascii=False, indent=2, default=str)
                os.replace(complete + ".tmp", complete)
                rows.append({"source": path, "station": ident, "status": "done", "output": folder})
        except Exception as exc:
            rows.append({"source": path, "station": "", "status": "failed", "error": str(exc)})
            if config["on_error"] == "stop":
                break
        finally:
            if ds is not None:
                from . import longrec
                longrec.close_dataset(ds)
        if progress:
            progress(f"批处理进度 {index}/{len(sources)}")
    report = {"pipeline_digest": digest, "source_digest": source_digest, "results": rows,
              "done": sum(r["status"] == "done" for r in rows),
              "skipped": sum(r["status"] == "skipped" for r in rows),
              "failed": sum(r["status"] == "failed" for r in rows)}
    with open(os.path.join(output_dir, "batch_report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    return report
