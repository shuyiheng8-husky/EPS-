"""多台站候选关联、人工复核序列化与参考到时评估。

关联只说明候选在时间窗内相符，不等同于同一地震或可靠定位。评估要求调用者
提供独立人工参考；合成数据上的测试结果不能称为本地模型精度。
"""
from __future__ import annotations

import copy
import json
import os

import numpy as np
from scipy.optimize import linear_sum_assignment


def _utc_seconds(value):
    from obspy import UTCDateTime
    return float(UTCDateTime(value).timestamp)


def station_name(record):
    station = record.get("station")
    if isinstance(station, str):
        return station
    if station is not None:
        return ".".join(str(getattr(station, key, "") or "") for key in ("network", "station", "location"))
    return str(record.get("name") or "unknown")


def association_anchors(record, include_rejected=False):
    """把单台结果转换成绝对 UTC 秒；没有事件区间时可用 P 候选作明确标记的锚点。"""
    result = record.get("result") or {}
    start = _utc_seconds(record["start"])
    station = station_name(record)
    rows = []
    for index, event in enumerate(result.get("events") or []):
        if not include_rejected and event.get("status") == "rejected":
            continue
        relative = event.get("peak_t")
        if relative is None:
            on, off = event.get("on"), event.get("off")
            if on is not None and off is not None:
                relative = (float(on) + float(off)) / 2.0
        if relative is None or not np.isfinite(float(relative)):
            continue
        rows.append({"station": station, "absolute": start + float(relative),
                     "relative": float(relative), "kind": "event", "index": index,
                     "anchor": "event", "item": event})
    if not rows and not (result.get("events") or []):
        for index, pick in enumerate(result.get("picks") or []):
            if pick.get("phase") != "P":
                continue
            if not include_rejected and pick.get("status") == "rejected":
                continue
            relative = pick.get("time")
            if relative is None or not np.isfinite(float(relative)):
                continue
            rows.append({"station": station, "absolute": start + float(relative),
                         "relative": float(relative), "kind": "pick", "index": index,
                         "anchor": "P pick (no event output)", "item": pick})
    return rows


def associate_stations(records, window_seconds=10.0, min_stations=2, include_rejected=False):
    """按时间窗贪心聚类；每个簇中同一台站最多占一个席位。"""
    window_seconds = float(window_seconds)
    min_stations = int(min_stations)
    if not np.isfinite(window_seconds) or window_seconds < 0:
        raise ValueError("关联时间窗必须是有限的非负秒数。")
    if min_stations < 1:
        raise ValueError("最少台站数必须至少为 1。")
    anchors = [a for record in records for a in association_anchors(record, include_rejected)]
    anchors.sort(key=lambda a: (a["absolute"], a["station"], a["kind"], a["index"]))
    clusters = []
    for anchor in anchors:
        candidates = []
        for index, cluster in enumerate(clusters):
            if any(m["station"] == anchor["station"] for m in cluster["members"]):
                continue
            distance = abs(anchor["absolute"] - cluster["time"])
            if distance <= window_seconds:
                candidates.append((distance, index))
        if candidates:
            _distance, index = min(candidates)
            cluster = clusters[index]
            cluster["members"].append(anchor)
            cluster["time"] = float(np.mean([m["absolute"] for m in cluster["members"]]))
        else:
            clusters.append({"time": anchor["absolute"], "members": [anchor]})
    output = []
    for cluster in clusters:
        members = sorted(cluster["members"], key=lambda m: (m["station"], m["absolute"]))
        if len(members) < min_stations:
            continue
        members_out = []
        for member in members:
            row = {key: value for key, value in member.items() if key != "item"}
            row["status"] = member["item"].get("status", "candidate")
            row["method"] = member["item"].get("method", "")
            row["confidence"] = member["item"].get("confidence")
            members_out.append(row)
        from obspy import UTCDateTime
        output.append({
            "time_utc": str(UTCDateTime(cluster["time"])),
            "time_unix": cluster["time"], "station_count": len(members),
            "members": members_out,
            "note": "时间窗内的候选关联，不是震源定位；需检查方位、震相和台站时钟。",
        })
    output.sort(key=lambda row: row["time_unix"])
    for index, row in enumerate(output, 1):
        row["id"] = f"ASSOC-{index:04d}"
    return output


def _valid_pick(pick, min_confidence=None):
    if pick.get("status") == "rejected":
        return False
    try:
        time = float(pick["time"])
    except (KeyError, TypeError, ValueError):
        return False
    if not np.isfinite(time):
        return False
    if min_confidence is not None:
        confidence = pick.get("confidence")
        if confidence is None or not np.isfinite(float(confidence)) or float(confidence) < min_confidence:
            return False
    return True


def _residual_stats(values):
    if not values:
        return {"mean_s": None, "median_s": None, "std_s": None, "mae_s": None, "max_abs_s": None}
    array = np.asarray(values, dtype=float)
    return {"mean_s": float(np.mean(array)), "median_s": float(np.median(array)),
            "std_s": float(np.std(array)), "mae_s": float(np.mean(np.abs(array))),
            "max_abs_s": float(np.max(np.abs(array)))}


def evaluate_picks(predicted, reference, tolerance_seconds=2.0, phases=("P", "S"), min_confidence=None):
    """同震相、容差内一一匹配。残差定义为模型到时减人工参考到时。"""
    tolerance_seconds = float(tolerance_seconds)
    if not np.isfinite(tolerance_seconds) or tolerance_seconds < 0:
        raise ValueError("评估容差必须是有限的非负秒数。")
    if min_confidence is not None:
        min_confidence = float(min_confidence)
        if not np.isfinite(min_confidence) or not 0 <= min_confidence <= 1:
            raise ValueError("置信度阈值必须是 0–1 之间的有限数。")
    pred = [dict(p, _input_index=i) for i, p in enumerate(predicted or [])
            if _valid_pick(p, min_confidence)]
    ref = [dict(p, _input_index=i) for i, p in enumerate(reference or [])
           if p.get("phase") in phases and np.isfinite(float(p.get("time", np.nan)))]
    matches, pred_used, ref_used = [], set(), set()
    per_phase = {}
    for phase in phases:
        pp = [(i, p) for i, p in enumerate(pred) if p.get("phase") == phase]
        rr = [(i, p) for i, p in enumerate(ref) if p.get("phase") == phase]
        phase_matches = []
        if pp and rr:
            pred_times = np.array([float(p["time"]) for _i, p in pp])
            ref_times = np.array([float(p["time"]) for _i, p in rr])
            costs = np.abs(pred_times[:, None] - ref_times[None, :])
            # 大代价保证不会为了减小总数而优先选择窗口外匹配；最后仍按容差过滤。
            allowed = costs <= tolerance_seconds
            work = np.where(allowed, costs, tolerance_seconds + 1e6)
            rows, cols = linear_sum_assignment(work)
            for row, col in zip(rows, cols):
                if not allowed[row, col]:
                    continue
                pi, p = pp[row]
                ri, r = rr[col]
                residual = float(p["time"]) - float(r["time"])
                match = {"phase": phase, "predicted_time": float(p["time"]),
                         "reference_time": float(r["time"]), "residual_s": residual,
                         "predicted_index": p["_input_index"], "reference_index": r["_input_index"],
                         "confidence": p.get("confidence")}
                matches.append(match)
                phase_matches.append(match)
                pred_used.add(pi)
                ref_used.add(ri)
        per_phase[phase] = {
            "predicted": len(pp), "reference": len(rr), "tp": len(phase_matches),
            "fp": len(pp) - len(phase_matches), "fn": len(rr) - len(phase_matches),
            **_residual_stats([m["residual_s"] for m in phase_matches]),
        }
    false_predictions = [p for i, p in enumerate(pred) if i not in pred_used]
    missed = [r for i, r in enumerate(ref) if i not in ref_used]
    tp, fp, fn = len(matches), len(false_predictions), len(missed)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall > 0 else (0.0 if precision == 0.0 and recall == 0.0 else None)
    return {
        "tolerance_seconds": tolerance_seconds, "min_confidence": min_confidence,
        "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1,
        "matches": sorted(matches, key=lambda m: (m["reference_time"], m["phase"])),
        "false_predictions": false_predictions, "missed_references": missed,
        "per_phase": per_phase, **_residual_stats([m["residual_s"] for m in matches]),
        "note": "统计仅针对调用者提供的独立参考到时；不能外推为整个本地台网的模型性能。",
    }


def threshold_sweep(predicted, reference, thresholds, tolerance_seconds=2.0, phases=("P", "S")):
    rows = []
    for threshold in thresholds:
        threshold = float(threshold)
        if not 0 <= threshold <= 1:
            raise ValueError("扫描阈值必须在 0–1 之间。")
        result = evaluate_picks(predicted, reference, tolerance_seconds, phases, threshold)
        rows.append({key: result[key] for key in
                     ("min_confidence", "tp", "fp", "fn", "precision", "recall", "f1",
                      "mean_s", "median_s", "std_s", "mae_s")})
    return rows


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_review(path, result, ds=None):
    """保存可复核结果，不把大型概率曲线或波形重复写进 JSON。"""
    path = os.path.abspath(os.fspath(path))
    content = {key: value for key, value in result.items() if key != "probabilities"}
    payload = {
        "schema": "eps-event-review-v1",
        "station": None if ds is None else f"{ds.network}.{ds.station}.{ds.location}",
        "start": None if ds is None else str(ds.start),
        "result": _json_safe(copy.deepcopy(content)),
    }
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temporary, path)
    return path
