"""可复用的数据可信化处理：响应、时钟、异常、质量标记与坐标旋转。

所有函数都不修改调用方数组。缺口保持 NaN；异常候选和自动修复是两个独立步骤。
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal

from . import core


@dataclass(frozen=True)
class ResponseSource:
    path: str
    kind: str                 # inventory 或 paz
    data: object
    signature: str


_RESPONSE_CACHE = {}


def _path_signature(path):
    st = os.stat(path)
    return f"{st.st_size}:{st.st_mtime_ns}"


def parse_sacpz(path):
    """读取 SAC 零极点文本。常数必须显式存在，不能擅自设为 1。"""
    zeros, poles = [], []
    mode = None
    constant = None
    with open(path, "r", encoding="utf-8-sig", errors="strict") as handle:
        for raw in handle:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            fields = line.split()
            key = fields[0].upper()
            if key in ("ZEROS", "POLES"):
                mode = key
                continue
            if key == "CONSTANT":
                if len(fields) != 2:
                    raise ValueError("SAC PZ 的 CONSTANT 行格式无效。")
                constant = float(fields[1])
                mode = None
                continue
            if mode is None:
                continue
            values = [float(v) for v in fields]
            if len(values) == 1:
                value = complex(values[0], 0.0)
            elif len(values) == 2:
                value = complex(values[0], values[1])
            else:
                raise ValueError(f"SAC PZ 零极点行不是实部/虚部：{line}")
            (zeros if mode == "ZEROS" else poles).append(value)
    if constant is None or not np.isfinite(constant) or constant == 0:
        raise ValueError("SAC PZ 缺少有效且非零的 CONSTANT。")
    if not poles:
        raise ValueError("SAC PZ 没有极点，不能作为仪器响应。")
    return {"poles": poles, "zeros": zeros, "gain": float(constant), "sensitivity": 1.0}


def load_response(path):
    """读取 StationXML／RESP／SEED 或 SAC PZ；文件变化后缓存自动失效。"""
    path = os.path.abspath(os.fspath(path))
    signature = _path_signature(path)
    key = (path, signature)
    if key in _RESPONSE_CACHE:
        return _RESPONSE_CACHE[key]
    suffix = os.path.splitext(path)[1].lower()
    if suffix in (".pz", ".sacpz"):
        source = ResponseSource(path, "paz", parse_sacpz(path), signature)
    else:
        from obspy import read_inventory
        try:
            inventory = read_inventory(path)
        except Exception as exc:
            raise ValueError(f"无法读取响应文件 {path}：{exc}") from exc
        channels = [ch for net in inventory for sta in net for ch in sta]
        if not channels:
            raise ValueError("响应文件中没有通道。")
        source = ResponseSource(path, "inventory", inventory, signature)
    _RESPONSE_CACHE.clear()  # 只保留一个当前响应，避免批量任务长期占用内存
    _RESPONSE_CACHE[key] = source
    return source


def _utc(value):
    from obspy import UTCDateTime
    return UTCDateTime(value)


def response_channel(source, ds, comp, when=None):
    """严格按 NSLC、通道和时间选响应；找不到或跨重叠时段都拒绝猜测。"""
    if source.kind == "paz":
        return None
    if comp not in core.COMPONENTS:
        raise ValueError(f"未知分量 {comp}")
    when = _utc(when if when is not None else ds.start)
    channel = (ds.channels or {}).get(comp) or ("BH" + comp)
    selected = source.data.select(
        network=ds.network or "", station=ds.station or "",
        location=ds.location or "", channel=channel, time=when,
    )
    channels = [ch for net in selected for sta in net for ch in sta]
    if len(channels) != 1:
        raise ValueError(
            f"响应文件在 {when} 对 {ds.network}.{ds.station}.{ds.location}.{channel} "
            f"匹配到 {len(channels)} 个通道；必须恰好一个，不能套用其他台站或时段。"
        )
    return channels[0]


def _pre_filt(pre_filt, sps):
    values = (0.05, 0.1, sps * 0.45, sps * 0.48) if pre_filt is None else tuple(map(float, pre_filt))
    if len(values) != 4 or not (0 < values[0] < values[1] < values[2] < values[3] < sps / 2):
        raise ValueError(f"响应预滤波频带必须满足 0<f1<f2<f3<f4<{sps / 2:g} Hz。")
    return values


def response_curve(source, ds, comp="Z", sps=None, nfft=4096, output="VEL"):
    """返回频响振幅和相位。这里只画响应，不对波形做任何处理。"""
    from obspy.signal.invsim import paz_to_freq_resp

    sps = float(sps or ds.sps)
    nfft = int(nfft)
    if nfft < 64 or sps <= 0:
        raise ValueError("频响曲线的采样率或 FFT 点数无效。")
    output = output.upper()
    if output not in ("VEL", "DISP", "ACC"):
        raise ValueError("响应输出单位无效。")
    if source.kind == "inventory":
        channel = response_channel(source, ds, comp)
        if channel.response is None:
            raise ValueError("匹配通道没有响应信息。")
        values = channel.response.get_evalresp_response(1.0 / sps, nfft, output=output)
        freq = np.fft.rfftfreq(nfft, 1.0 / sps)
        label = f"{channel.code} · {output}"
        note = "响应来自 StationXML／RESP；校正时不再除说明书灵敏度。"
    else:
        freq, values = paz_to_freq_resp(
            source.data["poles"], source.data["zeros"], source.data["gain"],
            1.0 / sps, nfft, freq=True)
        label = f"SAC PZ · {output}"
        note = "SAC PZ 没有完整台站与响应时段元数据；使用前必须核对它属于当前通道，且单位约定正确。"
    return {"freq": np.asarray(np.real(freq), float), "amplitude": np.abs(values),
            "phase": np.angle(values), "label": label, "note": note}


def correct_response(x, sps, start, ds, comp, source, unit="vel", pre_filt=None, water_level=60.0):
    """对一段完整有限记录去响应，输出 SI 单位；拒绝跨响应历元。"""
    from obspy import Trace

    x = np.asarray(x, dtype=np.float64)
    if x.size < 16 or not np.isfinite(x).all():
        raise ValueError("响应校正需要至少 16 个连续有限样点，不能跨缺口。")
    unit = unit.lower()
    outputs = {"vel": "VEL", "disp": "DISP", "acc": "ACC"}
    if unit not in outputs:
        raise ValueError("响应校正输出只能是 counts、vel、disp 或 acc。")
    pre_filt = _pre_filt(pre_filt, sps)
    start = _utc(start)
    trace = Trace(x.copy(), header={
        "network": ds.network or "", "station": ds.station or "",
        "location": ds.location or "", "channel": (ds.channels or {}).get(comp) or ("BH" + comp),
        "sampling_rate": float(sps), "starttime": start,
    })
    if source.kind == "inventory":
        channel = response_channel(source, ds, comp, start)
        end_channel = response_channel(source, ds, comp, trace.stats.endtime)
        if channel is not end_channel and channel != end_channel:
            raise ValueError("当前连续段跨响应历元。必须先按响应生效时段拆分，不能混用两套响应。")
        selected = source.data.select(
            network=ds.network or "", station=ds.station or "", location=ds.location or "",
            channel=trace.stats.channel, time=start)
        trace.remove_response(
            inventory=selected, output=outputs[unit], pre_filt=pre_filt,
            water_level=float(water_level), zero_mean=False, taper=False)
    else:
        # Trace.simulate 的 paz_remove 约定先恢复到速度，没有 output 参数。
        trace.simulate(
            paz_remove=source.data, pre_filt=pre_filt,
            water_level=float(water_level), zero_mean=False, taper=False)
        if unit == "disp":
            trace.integrate()
        elif unit == "acc":
            trace.differentiate()
    return np.asarray(trace.data, dtype=np.float64)


def shift_dataset_time(ds, offset_seconds):
    """返回只改变起始时刻的浅副本；波形、原始文件和原 Dataset 均不修改。"""
    offset = float(offset_seconds)
    if not np.isfinite(offset):
        raise ValueError("时间偏移必须是有限秒数。")
    out = copy.copy(ds)
    out.start = _utc(ds.start) + offset
    out._times = None
    out.time_correction = {
        "offset_seconds": offset, "previous_start": str(ds.start), "new_start": str(out.start),
        "mode": "manual", "note": "人工指定整体偏移，不是自动估计的采样率漂移。",
    }
    return out


def estimate_clock_drift(ds, clock_unit="ms"):
    """用带时间的 Clk_Err 估计线性钟漂；单位必须由调用者明确给出。"""
    scales = {"s": 1.0, "ms": 1e-3, "us": 1e-6}
    if clock_unit not in scales:
        raise ValueError("Clk_Err 单位必须明确为 s、ms 或 us。")
    status = list(getattr(getattr(ds, "log", None), "status", None) or [])
    rows = [(s.get("time"), s.get("clk_err")) for s in status]
    rows = [(t, float(v)) for t, v in rows if t and v is not None and np.isfinite(float(v))]
    if len(rows) < 2:
        raise ValueError("日志中至少需要两条带时间和 Clk_Err 的状态记录。")
    times = np.array([float(_utc(t)) for t, _v in rows])
    errors = np.array([v for _t, v in rows]) * scales[clock_unit]
    if np.ptp(times) <= 0:
        raise ValueError("时钟状态记录的时间没有跨度。")
    slope, intercept = np.polyfit(times - times[0], errors, 1)
    elapsed = float(_utc(ds.start) - times[0])
    return {
        "unit": clock_unit, "samples": len(rows), "slope_s_per_s": float(slope),
        "drift_ppm": float(slope * 1e6), "offset_at_start_s": float(intercept + slope * elapsed),
        "note": "这是日志 Clk_Err 的线性拟合；符号含义和是否代表真实钟漂须由仪器说明书确认，不自动改正时间轴。",
    }


def timing_report(ds):
    """汇总可由数据直接证明的时间问题；没有日志时不生成虚构 GPS 结论。"""
    rows = []
    for gap in list(getattr(ds, "gaps", None) or []):
        rows.append({"kind": "记录间断", "comp": gap.get("channel", ""),
                     "time": gap.get("start", ""), "seconds": gap.get("seconds", np.nan),
                     "value": gap.get("end", ""), "note": "首尾时钟跨度不等于连续观测时长。"})
    log = getattr(ds, "log", None)
    if log is None:
        rows.append({"kind": "日志缺失", "comp": "", "time": "", "seconds": np.nan,
                     "value": "—", "note": "没有 LOG，不能评价 GPS 锁定、Clk_Err 或钟漂。"})
    else:
        if log.sps and abs(float(log.sps) - float(ds.sps)) > 1e-6:
            rows.append({"kind": "采样率不一致", "comp": "", "time": log.start,
                         "seconds": np.nan, "value": f"LOG {log.sps} / 数据 {ds.sps:g} Hz",
                         "note": "不以 LOG 覆盖数据采样率，需检查来源。"})
        for item in log.status:
            if "clk_err" in item:
                rows.append({"kind": "时钟误差记录", "comp": "", "time": item.get("time", ""),
                             "seconds": np.nan, "value": item["clk_err"],
                             "note": "保留 LOG 原始数值；单位未确认前不换算、不校正。"})
            gps = item.get("gps")
            if gps and str(gps).lower() not in ("1", "ok", "lock", "locked", "yes", "true"):
                rows.append({"kind": "GPS 状态", "comp": "", "time": item.get("time", ""),
                             "seconds": np.nan, "value": gps, "note": "原始状态字段，请结合仪器说明书确认。"})
    for message in list(getattr(ds, "errors", None) or []):
        if "格点" in message or "起始时刻" in message:
            rows.append({"kind": "采样格点", "comp": "", "time": "", "seconds": np.nan,
                         "value": message, "note": "原始文件未改。"})
    return rows


def _constant_mask(x, min_run):
    mask = np.zeros(len(x), bool)
    if len(x) < min_run:
        return mask
    equal = np.diff(x) == 0
    starts = np.where(equal & ~np.r_[False, equal[:-1]])[0]
    ends = np.where(equal & ~np.r_[equal[1:], False])[0] + 1
    for a, b in zip(starts, ends):
        if b - a + 1 >= min_run:
            mask[a:b + 1] = True
    return mask


def scan_anomalies(x, sps, comp="Z", spike_sigma=8.0, spike_window=1.0,
                   flat_seconds=1.0, clip_level=None, step_sigma=8.0):
    """返回异常候选及布尔掩膜。候选不是仪器故障的确定判据。"""
    x = np.asarray(x, dtype=np.float64)
    sps = float(sps)
    masks = {k: np.zeros(len(x), bool) for k in ("gap", "flat", "spike", "clip", "step")}
    masks["gap"] = ~np.isfinite(x)
    for a, b in core._finite_runs(x):
        y = x[a:b]
        n = len(y)
        if n < 8:
            continue
        min_run = max(3, int(round(flat_seconds * sps)))
        masks["flat"][a:b] = _constant_mask(y, min_run)
        if clip_level is not None and float(clip_level) > 0:
            masks["clip"][a:b] = np.abs(y) >= float(clip_level)
        width = max(3, int(round(spike_window * sps)))
        width = min(width, n if n % 2 else n - 1)
        if width >= 3:
            baseline = ndimage.median_filter(y, size=width, mode="nearest")
            residual = y - baseline
            center = np.median(residual)
            mad = np.median(np.abs(residual - center))
            if mad > 0:
                masks["spike"][a:b] = np.abs(residual - center) > float(spike_sigma) * 1.4826 * mad
        if n >= 16:
            diff = np.diff(y)
            dc = np.median(diff)
            dm = np.median(np.abs(diff - dc))
            if dm > 0:
                candidates = np.where(np.abs(diff - dc) > float(step_sigma) * 1.4826 * dm)[0]
                half = min(max(4, int(round(0.25 * sps))), n // 4)
                for k in candidates:
                    if k + 1 < half or k + 1 + half > n:
                        continue
                    before = np.median(y[k + 1 - half:k + 1])
                    after = np.median(y[k + 1:k + 1 + half])
                    if abs(after - before) > float(step_sigma) * 1.4826 * dm:
                        masks["step"][a + k + 1] = True
    names = {"gap": "缺口", "flat": "恒值", "spike": "尖峰候选", "clip": "超量程", "step": "阶跃候选"}
    rows = []
    for kind, mask in masks.items():
        numeric = np.where(mask, 1.0, np.nan)
        for a, b in core._finite_runs(numeric):
            rows.append({"kind": names[kind], "code": kind, "comp": comp,
                         "i0": int(a), "i1": int(b), "t0": a / sps, "seconds": (b - a) / sps})
    rows.sort(key=lambda r: (r["t0"], r["comp"], r["code"]))
    return {"rows": rows, "masks": masks}


def repair_anomalies(x, mask, sps, max_seconds=0.2):
    """只线性修补被选中的短异常，不外插端点，也绝不填补原始 NaN 缺口。"""
    x = np.asarray(x, dtype=np.float64)
    mask = np.asarray(mask, bool)
    if x.shape != mask.shape:
        raise ValueError("异常掩膜与波形长度不一致。")
    out = x.copy()
    repaired = np.zeros(len(x), bool)
    max_samples = max(1, int(round(float(max_seconds) * float(sps))))
    original_valid = np.isfinite(x)
    for a, b in core._finite_runs(np.where(mask & original_valid, 1.0, np.nan)):
        if b - a > max_samples or a == 0 or b >= len(x):
            continue
        left, right = a - 1, b
        if not (original_valid[left] and original_valid[right]) or mask[left] or mask[right]:
            continue
        out[a:b] = np.interp(np.arange(a, b), [left, right], [x[left], x[right]])
        repaired[a:b] = True
    return out, repaired


def correct_step(x, index, sps, window_seconds=0.25):
    """在指定样点估计前后中位数差，并减去该阶跃；原数组不变。"""
    x = np.asarray(x, dtype=np.float64)
    index = int(index)
    half = max(4, int(round(float(window_seconds) * float(sps))))
    if index - half < 0 or index + half > len(x):
        raise ValueError("阶跃两侧没有足够样点。")
    before, after = x[index - half:index], x[index:index + half]
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError("阶跃估计窗口不能包含缺口。")
    step = float(np.median(after) - np.median(before))
    out = x.copy()
    following = core._finite_runs(x[index:])
    if not following:
        raise ValueError("阶跃之后没有有效记录。")
    _a, b = following[0]
    out[index:index + b] -= step
    return out, step


def notch_mains(x, sps, frequency=50.0, quality=35.0, harmonics=True):
    """逐连续段做零相位陷波；缺口保持 NaN。"""
    x = np.asarray(x, dtype=np.float64)
    nyq = float(sps) / 2.0
    if not 0 < frequency < nyq or quality <= 0:
        raise ValueError("陷波频率或品质因数无效。")
    freqs = [float(frequency)]
    if harmonics:
        freqs = list(np.arange(float(frequency), nyq, float(frequency)))
    out = x.copy()
    for a, b in core._finite_runs(x):
        y = out[a:b]
        for freq in freqs:
            b_notch, a_notch = signal.iirnotch(freq, float(quality), fs=float(sps))
            if len(y) <= 12:
                raise ValueError("连续段太短，不能陷波。")
            y = signal.filtfilt(b_notch, a_notch, y)
        out[a:b] = y
    return out


def rotate_ne_rt(n, e, back_azimuth_deg):
    """按 ObsPy 约定将 N/E 转为 R/T；反方位角单位为度。"""
    from obspy.signal.rotate import rotate_ne_rt as _rotate
    n, e = np.asarray(n, dtype=np.float64), np.asarray(e, dtype=np.float64)
    if n.shape != e.shape or len(n) < 2 or not np.isfinite(n).all() or not np.isfinite(e).all():
        raise ValueError("坐标旋转需要等长、连续且有限的 N/E 记录，不跨缺口。")
    if not np.isfinite(back_azimuth_deg):
        raise ValueError("必须提供实测或有来源的反方位角。")
    r, t = _rotate(n, e, float(back_azimuth_deg))
    return np.asarray(r), np.asarray(t)


def component_diagnostics(z, n, e):
    """给出分量质量指标；相关系数和增益比只作异常提示，不自动改极性。"""
    arrays = [np.asarray(v, dtype=np.float64) for v in (z, n, e)]
    if len({len(v) for v in arrays}) != 1:
        raise ValueError("三分量长度不一致。")
    good = np.logical_and.reduce([np.isfinite(v) for v in arrays])
    if good.sum() < 16:
        raise ValueError("三分量共同有效样点不足。")
    z, n, e = [v[good] for v in arrays]
    centered = [v - np.mean(v) for v in (z, n, e)]
    rms = [float(np.sqrt(np.mean(v * v))) for v in centered]
    corr = np.corrcoef(centered)
    return {
        "common_samples": int(good.sum()), "rms": dict(zip(core.COMPONENTS, rms)),
        "correlation": corr, "ne_correlation": float(corr[1, 2]),
        "n_e_rms_ratio": float(rms[1] / rms[2]) if rms[2] > 0 else np.nan,
        "note": "相关或 RMS 比例异常只能提示检查方向、极性和增益，不能据此自动翻转或归一化原始记录。",
    }
