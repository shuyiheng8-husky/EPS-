"""SeisBench 三分量事件检测与 P/S 震相拾取。

Torch 和 SeisBench 是可选依赖，只在用户真正运行机器学习模型时导入。
数据缺口按连续段分别推理；缺测样点绝不填零后当作实测波形。
"""
from __future__ import annotations

import threading

import numpy as np

from . import core

MODELS = {
    "EQTransformer": {"weights": "instance", "min_seconds": 60.0, "detection": True},
    "PhaseNet": {"weights": "instance", "min_seconds": 30.0, "detection": False},
}

_MODEL_CACHE = {}
_MODEL_LOCK = threading.Lock()


def dependencies_available():
    """不导入 Torch，只检查可选依赖是否已经安装。"""
    import importlib.util
    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("seisbench") is not None


def load_model(name="EQTransformer", weights="instance"):
    """加载并缓存 CPU 模型；首次使用时由 SeisBench 下载预训练权重。"""
    if name not in MODELS:
        raise ValueError(f"不支持的机器学习模型：{name}")
    key = (name, str(weights))
    with _MODEL_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        try:
            import seisbench.models as sbm
        except (ImportError, ModuleNotFoundError) as exc:
            raise ValueError(
                "当前环境没有安装机器学习依赖。请在项目虚拟环境中安装 CPU 版 PyTorch 和 "
                "SeisBench 0.13.0；原有 STA/LTA 不受影响。"
            ) from exc
        cls = getattr(sbm, name)
        try:
            model = cls.from_pretrained(weights)
        except Exception as exc:
            raise ValueError(
                f"无法加载 {name} 的 {weights} 预训练权重：{exc}\n"
                "首次使用需要联网下载；请检查网络或 SeisBench 模型缓存后重试。"
            ) from exc
        model.to("cpu")
        model.eval()
        _MODEL_CACHE[key] = model
        return model


def _origin_time(value):
    from obspy import UTCDateTime
    return UTCDateTime(value)


def _relative_seconds(value, origin):
    if value is None:
        return None
    return float(_origin_time(value) - origin)


def _stream_for_segment(ds, a, b):
    """建立严格的 Z/N/E 三分量 Stream；调用方已保证区间内全部样点有限。"""
    from obspy import Stream, Trace

    origin = _origin_time(ds.start)
    traces = []
    for comp in core.COMPONENTS:
        values = np.asarray(ds.data[comp][a:b], dtype=np.float64)
        # 输入副本可以去趋势，原始 Dataset 不变。模型自身负责重采样与归一化。
        values = values - float(np.mean(values))
        channel = (ds.channels or {}).get(comp) or ("BH" + comp)
        traces.append(Trace(values.copy(), header={
            "network": ds.network or "XX",
            "station": ds.station or "EPS",
            "location": ds.location or "",
            "channel": channel,
            "sampling_rate": float(ds.sps),
            "starttime": origin + a / float(ds.sps),
        }))
    return Stream(traces)


def _probability_curve(trace, origin):
    """把 SeisBench annotation 的绝对时间转换为相对 Dataset.start 的秒。"""
    start = trace.stats.starttime + float(getattr(trace.stats, "t_offset", 0.0) or 0.0)
    t0 = float(start - origin)
    sps = float(trace.stats.sampling_rate)
    values = np.asarray(trace.data, dtype=np.float64)
    times = t0 + np.arange(len(values), dtype=np.float64) / sps
    return times, values


def _annotation_label(trace):
    channel = str(getattr(trace.stats, "channel", ""))
    label = channel.rsplit("_", 1)[-1].lower()
    return {"p": "P", "s": "S", "detection": "Detection"}.get(label)


def _convert_output(output, origin, model_name, weights):
    """把 SeisBench Pick/Detection 对象转换为本项目可序列化的字典。"""
    picks = []
    for item in getattr(output, "picks", None) or []:
        phase = str(getattr(item, "phase", "") or "").upper()
        if phase not in ("P", "S"):
            continue
        t = _relative_seconds(getattr(item, "peak_time", None), origin)
        confidence = getattr(item, "peak_value", None)
        if t is None or not np.isfinite(t):
            continue
        picks.append({
            "phase": phase,
            "time": float(t),
            "peak_t": float(t),
            "confidence": None if confidence is None else float(confidence),
            "method": model_name,
            "weights": weights,
            "status": "candidate",
        })
    picks.sort(key=lambda p: (p["time"], p["phase"]))

    events = []
    for item in getattr(output, "detections", None) or []:
        on = _relative_seconds(getattr(item, "start_time", None), origin)
        off = _relative_seconds(getattr(item, "end_time", None), origin)
        if on is None or off is None or not np.isfinite(on) or not np.isfinite(off) or off <= on:
            continue
        confidence = getattr(item, "peak_value", None)
        confidence = np.nan if confidence is None else float(confidence)
        events.append({
            "on": float(on), "off": float(off), "duration": float(off - on),
            "peak_t": float((on + off) / 2.0),
            # peak/ratio 在机器学习结果中表示检测概率，不是波形振幅或 STA/LTA 比值。
            "peak": confidence, "peak_h": None, "ratio": confidence,
            "confidence": confidence, "component": "ZNE", "method": model_name,
            "weights": weights, "fdom": np.nan, "fdom_fft": None,
        })
    events.sort(key=lambda e: (e["on"], e["off"]))
    return picks, events


def detect_events(ds, params=None, model_name="EQTransformer", weights="instance",
                  p_threshold=0.1, s_threshold=0.1, detection_threshold=0.3,
                  start_index=None, end_index=None, progress=None, model=None):
    """在当前范围内运行 SeisBench，返回概率曲线、P/S 到时和可选事件区间。

    model 参数供离线单元测试注入模拟后端；正常运行时不要传入。
    """
    if model_name not in MODELS:
        raise ValueError(f"不支持的机器学习模型：{model_name}")
    for label, value in (("P", p_threshold), ("S", s_threshold), ("检测", detection_threshold)):
        if not 0.0 < float(value) < 1.0:
            raise ValueError(f"{label} 阈值必须在 0 和 1 之间。")
    n = int(ds.npts)
    if start_index is None and end_index is None:
        start_index, end_index = core.focus_range(ds)
    i0 = max(0, int(start_index or 0))
    i1 = n if end_index is None else min(n, int(end_index))
    if i1 <= i0:
        raise ValueError("当前分析范围为空。")

    spec = MODELS[model_name]
    arrays = [np.asarray(ds.data[c][i0:i1], dtype=np.float64) for c in core.COMPONENTS]
    complete = np.logical_and.reduce([np.isfinite(x) for x in arrays])
    # _finite_runs 接受数值数组；布尔 False 经 np.isfinite 后仍是 True，
    # 因而必须显式把不完整样点转成 NaN，不能直接把布尔掩膜传进去。
    runs = core._finite_runs(np.where(complete, 1.0, np.nan))
    # ObsPy endtime 是最后一个样点，不是右开区间终点；多留一个样点覆盖完整模型窗口。
    min_samples = int(np.ceil(spec["min_seconds"] * float(ds.sps))) + 1
    usable = [(i0 + a, i0 + b) for a, b in runs if b - a >= min_samples]
    skipped = len(runs) - len(usable)
    if not usable:
        if not runs:
            raise ValueError("机器学习拾取需要 Z、N、E 三分量同时有效；当前范围没有完整的三分量记录。")
        raise ValueError(
            f"{model_name} 要求每个连续段至少 {spec['min_seconds']:g} 秒。"
            f"当前 {len(runs)} 个完整三分量连续段都太短，未运行模型。"
        )

    if progress:
        progress(f"正在加载 {model_name}（{weights}）预训练模型；首次使用需下载权重…")
    if model is None:
        model = load_model(model_name, weights)
    origin = _origin_time(ds.start)
    probabilities = {"P": [], "S": [], "Detection": []}
    picks, events = [], []
    for number, (a, b) in enumerate(usable, 1):
        if progress:
            progress(f"{model_name}：正在分析第 {number}/{len(usable)} 个完整三分量连续段…")
        stream = _stream_for_segment(ds, a, b)
        kwargs = {
            "strict": True,
            "batch_size": 16,
            "P_threshold": float(p_threshold),
            "S_threshold": float(s_threshold),
        }
        if spec["detection"]:
            kwargs["detection_threshold"] = float(detection_threshold)
        # 与 WaveformModel.classify 相同：先 annotate，再聚合。这样只推理一次，
        # 同时保留概率曲线和离散到时，不为画图再跑一遍模型。
        annotations = model.annotate(stream, **kwargs)
        argdict = dict(getattr(model, "default_args", {}) or {})
        argdict.update(kwargs)
        output = model.classify_aggregate(annotations, argdict)
        for trace in annotations:
            label = _annotation_label(trace)
            if label is None or len(trace.data) < 2:
                continue
            times, values = _probability_curve(trace, origin)
            probabilities[label].append((times, values))
        segment_picks, segment_events = _convert_output(output, origin, model_name, weights)
        # 只接收当前连续段内的结果，防止模型边缘 padding 越界到缺测区。
        lo, hi = a / float(ds.sps), b / float(ds.sps)
        picks.extend(p for p in segment_picks if lo <= p["time"] <= hi)
        events.extend(e for e in segment_events if lo <= e["on"] and e["off"] <= hi)

    picks.sort(key=lambda p: (p["time"], p["phase"]))
    events.sort(key=lambda e: (e["on"], e["off"]))
    return {
        "kind": "ml", "model": model_name, "weights": weights,
        "method": model_name, "events": events, "picks": picks,
        "probabilities": probabilities, "cft": None, "cft_t": None,
        "start_index": i0, "end_index": i1,
        "processed_segments": len(usable), "skipped_segments": skipped,
        "thresholds": {"P": float(p_threshold), "S": float(s_threshold),
                       "detection": float(detection_threshold) if spec["detection"] else None},
    }
