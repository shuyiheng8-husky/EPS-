"""经典地震学计算。界面和测试调用同一套函数，不在这里训练模型。"""
from __future__ import annotations

import math
import sqlite3
from fractions import Fraction

import numpy as np
from scipy import optimize, signal, special


def _finite(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0 or not np.isfinite(x).any():
        raise ValueError("没有有效样点。")
    return x


def qc_anomalies(x, sps, t0=0.0, comp="Z", adc_full_scale=None):
    """缺口、恒值、削顶。时间是相对 t0 的秒。adc_full_scale 只在调用者提供真实量程时才用来判削顶。"""
    from . import core
    x = np.asarray(x, dtype=float)
    rows = []
    if x.size == 0:
        return rows
    good = np.isfinite(x)
    if not good.any():
        rows.append(dict(kind="全空", comp=comp, t0=t0, seconds=x.size / float(sps)))
        return rows
    runs = core._finite_runs(x)
    prev = 0
    for a, b in runs:
        if a > prev:
            gap_kind = "缺口" if prev > 0 else "边缘空白"
            rows.append(dict(kind=gap_kind, comp=comp, t0=t0 + prev / float(sps),
                             seconds=(a - prev) / float(sps)))
        prev = b
    if prev < x.size:
        rows.append(dict(kind="边缘空白", comp=comp, t0=t0 + prev / float(sps),
                         seconds=(x.size - prev) / float(sps)))
    # 恒值：连续相同且长度至少 1 秒，并且不是单个采样。
    if good.any():
        d = np.diff(x)
        flat = np.isfinite(x[:-1]) & np.isfinite(x[1:]) & (d == 0)
        i = 0
        need = max(2, int(round(float(sps))))
        while i < flat.size:
            if not flat[i]:
                i += 1
                continue
            j = i + 1
            while j < flat.size and flat[j]:
                j += 1
            n = j - i + 1
            if n >= need:
                rows.append(dict(kind="恒值", comp=comp, t0=t0 + i / float(sps), seconds=n / float(sps)))
            i = j
    if adc_full_scale is not None and good.any():
        level = float(adc_full_scale)
        hit = good & (np.abs(x) >= 0.98 * level)
        if hit.any():
            for a, b in core._finite_runs(np.where(hit, 0.0, np.nan)):
                rows.append(dict(kind="削顶", comp=comp, t0=t0 + a / float(sps), seconds=(b - a) / float(sps),
                                 note="阈值来自调用者给出的 ADC 量程，不是猜测值"))
    finite = x[good]
    rows.append(dict(
        kind="统计", comp=comp, t0=t0, seconds=float(good.sum()) / float(sps),
        rms=float(np.sqrt(np.mean(finite ** 2))),
        mad=float(np.median(np.abs(finite - np.median(finite)))),
        coverage=float(good.mean()),
    ))
    return rows


def qc_scan(x, sps, i0=0, i1=None, comp="Z", adc_full_scale=None, chunk=1_000_000):
    """分块扫描 [i0, i1)。只有无效样点才记成缺口，跨块的缺口和恒值会接上。

    规则与 qc_anomalies 相同。界面调用这一份，不再自己判断哪一段是缺口。
    """
    x = np.asarray(x)
    n_all = int(x.shape[0])
    i0 = 0 if i0 is None else max(0, min(int(i0), n_all))
    i1 = n_all if i1 is None else max(i0, min(int(i1), n_all))
    n = i1 - i0
    sps = float(sps)
    if n <= 0 or sps <= 0:
        return []
    rows = []
    need = max(2, int(round(sps)))
    gap_from = None
    flat_from = None
    flat_len = 0
    last = None
    count = 0
    sumsq = 0.0
    finite_parts = []
    keep_values = n <= 2_000_000
    clip_from = None
    level = None if adc_full_scale is None else 0.98 * float(adc_full_scale)

    def emit_gap(end):
        nonlocal gap_from
        if gap_from is None:
            return
        a, b = gap_from, int(end)
        gap_from = None
        if b <= a:
            return
        if a == 0 and b == n:
            kind = "全空"
        elif a == 0 or b == n:
            kind = "边缘空白"
        else:
            kind = "缺口"
        rows.append(dict(kind=kind, comp=comp, t0=(i0 + a) / sps, seconds=(b - a) / sps))

    def emit_flat():
        nonlocal flat_from, flat_len, last
        if flat_from is not None and flat_len >= need:
            rows.append(dict(kind="恒值", comp=comp, t0=(i0 + flat_from) / sps, seconds=flat_len / sps))
        flat_from = None
        flat_len = 0
        last = None

    def emit_clip(end):
        nonlocal clip_from
        if clip_from is None:
            return
        a, b = clip_from, int(end)
        clip_from = None
        if b > a:
            rows.append(dict(kind="削顶", comp=comp, t0=(i0 + a) / sps, seconds=(b - a) / sps,
                             note="阈值来自调用者给出的 ADC 量程，不是猜测值"))

    def take_finite(seg, abs_start):
        nonlocal flat_from, flat_len, last, count, sumsq, clip_from
        if seg.size == 0:
            return
        count += int(seg.size)
        sumsq += float(np.dot(seg, seg))
        if keep_values:
            finite_parts.append(np.array(seg, dtype=float, copy=True))
        if last is None or flat_from is None or seg[0] != last:
            emit_flat()
            flat_from = abs_start
            flat_len = 0
            last = None
        change = np.flatnonzero(seg[1:] != seg[:-1]) + 1 if seg.size > 1 else np.array([], dtype=int)
        bounds = np.r_[0, change, seg.size]
        cursor = abs_start
        for p, q in zip(bounds[:-1], bounds[1:]):
            val = float(seg[p])
            length = int(q - p)
            if last is not None and val == last and flat_from is not None:
                flat_len += length
            else:
                if flat_from is not None and flat_len >= need:
                    rows.append(dict(kind="恒值", comp=comp, t0=(i0 + flat_from) / sps, seconds=flat_len / sps))
                flat_from = cursor
                flat_len = length
                last = val
            cursor += length
        last = float(seg[-1])
        if level is None:
            return
        hit = np.abs(seg) >= level
        k = 0
        while k < hit.size:
            if not hit[k]:
                emit_clip(abs_start + k)
                k += 1
                continue
            if clip_from is None:
                clip_from = abs_start + k
            k2 = k + 1
            while k2 < hit.size and hit[k2]:
                k2 += 1
            k = k2

    pos = 0
    step = max(1, int(chunk))
    while pos < n:
        piece = np.asarray(x[i0 + pos:i0 + min(n, pos + step)], dtype=float)
        good = np.isfinite(piece)
        m = int(piece.size)
        if m == 0:
            break
        k = 0
        while k < m:
            if not good[k]:
                emit_flat()
                emit_clip(pos + k)
                if gap_from is None:
                    gap_from = pos + k
                k += 1
                while k < m and not good[k]:
                    k += 1
                continue
            emit_gap(pos + k)
            k2 = k + 1
            while k2 < m and good[k2]:
                k2 += 1
            take_finite(piece[k:k2], pos + k)
            k = k2
        pos += m
    emit_gap(n)
    emit_flat()
    emit_clip(n)
    if count == 0:
        return [dict(kind="全空", comp=comp, t0=i0 / sps, seconds=n / sps)]
    if finite_parts:
        finite = np.concatenate(finite_parts)
        med = float(np.median(finite))
        mad = float(np.median(np.abs(finite - med)))
    else:
        mad = float("nan")
    rows.append(dict(
        kind="统计", comp=comp, t0=i0 / sps, seconds=count / sps,
        rms=float(np.sqrt(sumsq / count)), mad=mad, coverage=float(count / n),
    ))
    return rows


def preprocess(x, sps, kind="bandpass", fmin=0.1, fmax=20.0, detrend=True, taper=0.05, resample_to=None):
    """去趋势、余弦渐消、SOS 滤波、按整数比重采样。不跨缺口。"""
    y = _finite(x)
    if not np.isfinite(y).all():
        raise ValueError("预处理不跨缺口。请先取一段连续记录。")
    if y.size < 16:
        raise ValueError("记录太短。")
    if detrend:
        y = signal.detrend(y, type="linear")
    else:
        y = y - np.mean(y)
    if taper and taper > 0:
        y = y * signal.windows.tukey(y.size, float(taper))
    nyq = float(sps) / 2.0
    if kind != "none":
        if kind == "bandpass" and not (0 < fmin < fmax < nyq):
            raise ValueError(f"带通超出奈奎斯特频率 {nyq:g} Hz。")
        if kind == "highpass" and not (0 < fmin < nyq):
            raise ValueError(f"高通超出奈奎斯特频率 {nyq:g} Hz。")
        if kind == "lowpass" and not (0 < fmax < nyq):
            raise ValueError(f"低通超出奈奎斯特频率 {nyq:g} Hz。")
        if kind == "bandstop" and not (0 < fmin < fmax < nyq):
            raise ValueError(f"带阻超出奈奎斯特频率 {nyq:g} Hz。")
        btype = {"bandpass": "band", "highpass": "high", "lowpass": "low", "bandstop": "bandstop"}[kind]
        wn = {"high": fmin / nyq, "low": fmax / nyq}.get(btype, [fmin / nyq, fmax / nyq])
        sos = signal.butter(4, wn, btype=btype, output="sos")
        y = signal.sosfiltfilt(sos, y)
    out_sps = float(sps)
    if resample_to and abs(float(resample_to) - out_sps) > 1e-9:
        up, down = _resample_ratio(out_sps, float(resample_to))
        y = signal.resample_poly(y, int(up), int(down))
        out_sps = float(sps) * int(up) / int(down)
    return y, out_sps


def _resample_ratio(src, dst, max_den=1_000_000):
    """真实整数比。输出采样率只能是输入采样率乘 up/down，不能把目标值写进元数据。"""
    src = float(src)
    dst = float(dst)
    if not (src > 0 and dst > 0):
        raise ValueError("采样率必须是正数。")
    frac = Fraction(dst / src).limit_denominator(int(max_den))
    if frac.numerator < 1 or frac.denominator < 1:
        raise ValueError("重采样比例无效。")
    actual = src * frac.numerator / frac.denominator
    rel = abs(actual - dst) / dst
    if rel > 1e-6:
        raise ValueError(
            f"在分母 {max_den} 以内无法把 {src:g} Hz 变到 {dst:g} Hz。"
            f"最接近的结果是 {actual:.8g} Hz（{frac.numerator}/{frac.denominator}）。"
            "不会把目标采样率写到实际仍是原来的数据上。"
        )
    return int(frac.numerator), int(frac.denominator)


def response_roundtrip(vel, sps, inst, water_level=None):
    """把速度乘上仪器响应再校正回来。返回恢复后的速度。灵敏度只含在传递函数里，不除第二次。"""
    from . import core
    vel = np.asarray(vel, dtype=float)
    n = vel.size
    nfft = 1 << int(np.ceil(np.log2(max(n, 8))))
    taper = signal.windows.tukey(n, 0.05)
    V = np.fft.rfft(vel * taper, nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / sps)
    H = core.instrument_response(f, inst)
    H = np.asarray(H, dtype=complex)
    H[0] = H[1] if H.size > 1 else 1.0
    counts = np.fft.irfft(V * H, nfft)[:n]
    return counts, recover_velocity(counts, sps, inst, water_level=water_level)


def recover_velocity(counts, sps, inst, water_level=None):
    """频域反卷积。water_level 是相对最大振幅的比例，None 表示不加水准。"""
    from . import core
    x = np.asarray(counts, dtype=float)
    if x.size < 8 or not np.isfinite(x).all():
        raise ValueError("响应校正需要一段连续记录。")
    n = x.size
    nfft = 1 << int(np.ceil(np.log2(n)))
    X = np.fft.rfft(x - np.mean(x), nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / sps)
    H = np.asarray(core.instrument_response(f, inst), dtype=complex)
    if water_level is not None and float(water_level) > 0 and H.size > 1:
        mag = np.abs(H)
        floor = float(water_level) * float(np.max(mag[1:]))
        small = mag < floor
        phase = np.exp(1j * np.angle(H))
        H = np.array(H, copy=True)
        H[small] = floor * phase[small]
    H[0] = H[1] if H.size > 1 else 1.0
    Y = X / H
    return np.fft.irfft(Y, nfft)[:n]


def ppsd_curve(x, sps, start, network="XX", station="STA", channel="BHZ",
               ppsd_length=10.0, overlap=0.5, paz=None):
    """ObsPy PPSD。没有仪器响应时只返回计数谱，并标明不能和 Peterson 模型比较。"""
    from obspy import Trace, UTCDateTime
    from obspy.signal import PPSD
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("PPSD 这一段里有缺口。请先切开，或让 skip_on_gaps 跳过。")
    tr = Trace(x)
    tr.stats.sampling_rate = float(sps)
    tr.stats.starttime = UTCDateTime(start)
    tr.stats.network = network or "XX"
    tr.stats.station = station or "STA"
    tr.stats.channel = channel or "BHZ"
    compared = paz is not None
    meta = paz if paz is not None else _flat_count_paz(sps)
    ppsd = PPSD(tr.stats, metadata=meta, ppsd_length=float(ppsd_length), overlap=float(overlap),
                skip_on_gaps=True, period_step_octaves=0.125)
    ppsd.add(tr)
    periods, mean = ppsd.get_mean()
    return dict(periods=np.asarray(periods, dtype=float), mean=np.asarray(mean, dtype=float),
                n_windows=len(ppsd.times_processed), compared_to_peterson=compared,
                note=("已做响应校正，可以和 NLNM/NHNM 对照。" if compared
                      else "没有可靠仪器响应，这是计数谱，不能和 Peterson 模型做定量比较。"))


def _flat_count_paz(sps):
    """单位增益，只为了让 PPSD 能算计数谱。不代表这台仪器。"""
    return {"poles": [-1.0], "zeros": [], "gain": 1.0, "sensitivity": 1.0}


def aic_pick(x):
    """Maeda (1985) AIC。零方差和两端样点不参与取最小值。"""
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all():
        from . import core
        runs = core._finite_runs(x)
        if not runs:
            return None
        a, b = max(runs, key=lambda ab: ab[1] - ab[0])
        k = aic_pick(x[a:b])
        return None if k is None else a + k
    n = int(x.size)
    if n < 8:
        return None
    c1 = np.cumsum(x)
    c2 = np.cumsum(x * x)
    aic = np.full(n, np.nan)
    for k in range(2, n - 2):
        n1 = k
        n2 = n - k
        m1 = c1[k - 1] / n1
        v1 = c2[k - 1] / n1 - m1 * m1
        m2 = (c1[-1] - c1[k - 1]) / n2
        v2 = (c2[-1] - c2[k - 1]) / n2 - m2 * m2
        if v1 <= 1e-20 or v2 <= 1e-20:
            continue
        aic[k] = n1 * math.log(v1) + (n2 - 1) * math.log(v2)
    if not np.isfinite(aic).any():
        return None
    return int(np.nanargmin(aic))


def auto_ps(z, n, e, sps, fmin=1.0, fmax=20.0):
    """ObsPy ar_pick：P 看垂直向，S 结合水平向。返回相对秒。"""
    from obspy.signal.trigger import ar_pick
    z = np.ascontiguousarray(z, dtype=np.float64)
    n = np.ascontiguousarray(n, dtype=np.float64)
    e = np.ascontiguousarray(e, dtype=np.float64)
    if min(z.size, n.size, e.size) < int(4 * sps):
        raise ValueError("三分量太短，不能做 AR-AIC 拾取。")
    if not (np.isfinite(z).all() and np.isfinite(n).all() and np.isfinite(e).all()):
        raise ValueError("拾取窗里有缺口。请换一段连续记录。")
    p_s, s_s = ar_pick(z, n, e, float(sps), float(fmin), float(fmax),
                       1.0, 0.1, 4.0, 1.0, 2, 8, 0.1, 0.2, s_pick=True)
    return dict(p_time=None if p_s is None else float(p_s),
                s_time=None if s_s is None else float(s_s),
                method="obspy.signal.trigger.ar_pick")


def match_template(data, template, threshold=0.6, min_sep=None):
    """归一化互相关。分块时由调用者保证重叠不小于模板长度。"""
    from obspy.signal.cross_correlation import correlate_template
    data = np.asarray(data, dtype=np.float64)
    template = np.asarray(template, dtype=np.float64)
    if template.size < 8 or data.size < template.size:
        raise ValueError("模板或记录太短。")
    if not np.isfinite(data).all() or not np.isfinite(template).all():
        raise ValueError("模板匹配不跨缺口。")
    ccc = correlate_template(data, template, mode="valid", normalize="full", demean=True, method="fft")
    sep = int(template.size if min_sep is None else min_sep)
    hits = []
    i = 0
    order = np.argsort(ccc)[::-1]
    used = np.zeros(ccc.size, dtype=bool)
    for i in order:
        if ccc[i] < threshold or used[max(0, i - sep):i + sep + 1].any():
            continue
        used[max(0, i - sep):min(ccc.size, i + sep + 1)] = True
        hits.append(dict(index=int(i), coefficient=float(ccc[i]), lag_samples=int(i)))
        if len(hits) >= 50:
            break
    hits.sort(key=lambda h: h["index"])
    return dict(ccc=ccc, hits=hits)


def travel_times(depth_km, distance_deg, model="iasp91", phases=("P", "S", "p", "s", "Pg", "Pn", "Sg", "Sn")):
    """TauP。近震不要把全球模型当成当地速度。"""
    from obspy.taup import TauPyModel
    if distance_deg < 0 or depth_km < 0:
        raise ValueError("震中距和深度不能是负的。")
    taup = TauPyModel(model)
    arrivals = taup.get_travel_times(source_depth_in_km=float(depth_km),
                                     distance_in_degree=float(distance_deg),
                                     phase_list=list(phases))
    rows = [dict(phase=a.name, time=float(a.time), ray_param=float(a.ray_param),
                 distance_deg=float(distance_deg), model=model) for a in arrivals]
    note = "iasp91 / ak135 是全球模型。震中距很小的时候，要用当地的区域速度，不能直接拿这个到时做精确定位。"
    return dict(rows=rows, note=note, model=model)


def geiger_locate(stations, picks, velocity_km_s=6.0, depth_km=10.0):
    """均匀介质教学定位。台站包不住震中时不给高可信结果。

    stations: list of dict(name, x_km, y_km)
    picks: list of dict(station, time) 绝对秒
    """
    if len(picks) < 3:
        return dict(accepted=False, reason="至少需要三个台的到时。")
    names = {s["name"]: s for s in stations}
    obs = []
    for p in picks:
        if p["station"] not in names:
            continue
        obs.append((names[p["station"]], float(p["time"])))
    if len(obs) < 3:
        return dict(accepted=False, reason="到时和台站对不上。")
    xy = np.array([[s["x_km"], s["y_km"]] for s, _t in obs], dtype=float)
    t = np.array([tt for _s, tt in obs])

    def residual(m):
        x, y, t0 = m
        d = np.sqrt((xy[:, 0] - x) ** 2 + (xy[:, 1] - y) ** 2 + depth_km ** 2)
        return (t0 + d / float(velocity_km_s)) - t

    x0 = float(np.mean(xy[:, 0]))
    y0 = float(np.mean(xy[:, 1]))
    t0 = float(np.min(t) - 1.0)
    fit = optimize.least_squares(residual, np.array([x0, y0, t0]), loss="linear")
    pred = residual(fit.x)
    rms = float(np.sqrt(np.mean(pred ** 2)))
    gap = _azimuth_gap(xy, fit.x[:2])
    accepted = bool(fit.success and gap < 180 and len(obs) >= 4 and rms < 1.0)
    reason = "" if accepted else "台站方位缺口大或台数少，这个均匀介质解不能当成高可信定位。"
    return dict(accepted=accepted, reason=reason, x_km=float(fit.x[0]), y_km=float(fit.x[1]),
                t0=float(fit.x[2]), depth_km=float(depth_km), velocity_km_s=float(velocity_km_s),
                rms=rms, azimuth_gap=gap, n=len(obs),
                model="homogeneous; not a layered or NonLinLoc solution")


def _azimuth_gap(xy, origin=None):
    center = np.mean(xy, axis=0) if origin is None else np.asarray(origin, dtype=float)
    ang = np.sort(np.arctan2(xy[:, 1] - center[1], xy[:, 0] - center[0]))
    if ang.size < 2:
        return 360.0
    step = np.diff(np.concatenate([ang, ang[:1] + 2 * np.pi]))
    return float(np.max(step) * 180.0 / np.pi)


def brune_fit(freq, displacement, fmin, fmax):
    """Ω(f) = Ω0 / (1+(f/fc)^2)。Mw 只在调用者另行给出地震矩时计算。"""
    f = np.asarray(freq, dtype=float)
    o = np.asarray(displacement, dtype=float)
    m = np.isfinite(f) & np.isfinite(o) & (f >= fmin) & (f <= fmax) & (o > 0)
    if int(m.sum()) < 6:
        raise ValueError("有效频点不够，不能拟合 Brune 谱。")
    ff, oo = f[m], o[m]

    def model(x, omega0, fc):
        return omega0 / (1.0 + (x / fc) ** 2)

    omega0 = float(np.median(oo[: max(1, oo.size // 5)]))
    fit = optimize.curve_fit(model, ff, oo, p0=[max(omega0, 1e-12), float(np.median(ff))],
                             bounds=([0, ff.min() * 0.2], [np.inf, ff.max() * 2]), maxfev=2000)
    o0, fc = [float(v) for v in fit[0]]
    pred = model(ff, o0, fc)
    return dict(omega0=o0, fc=fc, freq=ff, observed=oo, predicted=pred,
                rms=float(np.sqrt(np.mean((oo - pred) ** 2))),
                formula="Ω(f)=Ω0/[1+(f/fc)^2]")


def moment_magnitude(m0_nm):
    if m0_nm <= 0:
        raise ValueError("地震矩必须是正的，单位 N·m。")
    return (2.0 / 3.0) * (math.log10(m0_nm) - 9.1)


def b_value(magnitudes):
    """Aki (1965) 最大似然。只对已经审核的目录使用。"""
    m = np.asarray(magnitudes, dtype=float)
    m = m[np.isfinite(m)]
    if m.size < 8:
        raise ValueError("震级太少，不能估计 b 值。")
    mc = float(np.percentile(m, 20))
    use = m[m >= mc]
    if use.size < 8:
        raise ValueError("完备震级以上的事件太少。")
    dm = 0.1
    b = math.log10(math.e) / max(float(np.mean(use) - (mc - dm / 2.0)), 1e-6)
    return dict(b=float(b), mc=mc, n=int(use.size), note="只统计已审核目录。Mc 这里用样本的 20% 分位，不是正式完备性检验。")


def polarization(z, n, e):
    """协方差特征值。方位有 180° 歧义。"""
    a = np.vstack([np.asarray(z, float), np.asarray(n, float), np.asarray(e, float)])
    if not np.isfinite(a).all():
        raise ValueError("偏振分析不跨缺口。")
    a = a - a.mean(axis=1, keepdims=True)
    cov = (a @ a.T) / max(a.shape[1] - 1, 1)
    val, vec = np.linalg.eigh(cov)
    order = np.argsort(val)[::-1]
    val = val[order]
    vec = vec[:, order]
    rect = float(1.0 - val[1] / val[0]) if val[0] > 0 else 0.0
    plan = float(1.0 - val[2] / val[1]) if val[1] > 0 else 0.0
    az = math.degrees(math.atan2(vec[2, 0], vec[1, 0]))
    return dict(azimuth_deg=az, rectilinearity=rect, planarity=plan,
                eigenvalues=[float(v) for v in val],
                note="方位加 180° 是同一个轴。没有用台站方位验证之前，BH1/BH2 不能当成北和东。")


def spac_velocity(rho, distance_m, freq_hz):
    """ρ = J0(2π f r / c)。在第一个波瓣里找相速度。"""
    target = float(np.clip(rho, -0.2, 0.99))
    if not (0 < freq_hz and distance_m > 0):
        raise ValueError("频率和台站距必须是正的。")

    def fun(c):
        return special.j0(2 * math.pi * freq_hz * distance_m / c[0]) - target

    grid = np.linspace(100.0, 3000.0, 80)
    pred = special.j0(2 * math.pi * freq_hz * distance_m / grid)
    c0 = float(grid[np.argmin(np.abs(pred - target))])
    fit = optimize.least_squares(fun, np.array([c0]), bounds=([80.0], [4000.0]))
    return dict(velocity_m_s=float(fit.x[0]), rho=target, distance_m=float(distance_m), freq_hz=float(freq_hz))


def ambient_correlation(a, b, sps):
    """与 kit.noise_correlation 同一约定：正时延表示 b 比 a 晚到。曲线峰值和 lag_s 用同一个符号。"""
    from .kit import classical_kernels as ck
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size != b.size or a.size < 16:
        raise ValueError("两条记录要一样长，并且不能太短。")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("互相关不跨缺口。")
    maxlag = (a.size - 1) / float(sps)
    lags, cc = ck.noise_correlation(a, b, float(sps), maxlag)
    k = int(np.argmax(cc))
    lag_s = float(lags[k])
    return dict(lags=lags, cc=cc, lag_s=lag_s, peak=float(cc[k]),
                note="lag_s>0 表示 b 相对 a 晚到。定义与 classical_kernels.noise_correlation 相同。")


def engineering(acc, sps):
    """PGA、PGV、Arias。加速度单位 m/s²。积分前去掉均值，不把缺口当零。"""
    a = _finite(acc)
    if not np.isfinite(a).all():
        raise ValueError("强震动参数不跨缺口，也不能用已经饱和的记录冒充。")
    a = a - np.mean(a)
    dt = 1.0 / float(sps)
    v = np.cumsum(a) * dt
    v = v - np.mean(v)
    d = np.cumsum(v) * dt
    arias = float(math.pi / (2 * 9.80665) * np.sum(a ** 2) * dt)
    return dict(pga=float(np.max(np.abs(a))), pgv=float(np.max(np.abs(v))),
                pgd=float(np.max(np.abs(d))), arias=arias, n=int(a.size))


def save_project(path, ds):
    """把当前台站和时间范围记进 SQLite。原始波形仍只读，不写进库。"""
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS station (network, station, location, sps, start, npts)")
        conn.execute("DELETE FROM station")
        conn.execute(
            "INSERT INTO station VALUES (?,?,?,?,?,?)",
            (ds.network, ds.station, ds.location, float(ds.sps), str(ds.start), int(ds.npts)),
        )
        conn.commit()
    finally:
        conn.close()
    return path
