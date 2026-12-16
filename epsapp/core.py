"""EPS 地震仪数据读取与分析核心算法（与界面无关）。"""
from __future__ import annotations

import os
import sys
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

# 数值问题要在计算处单独处理。不要在这里把全部警告吞掉。

# obspy 体积大，拖慢窗口出现。只在真正读数据、写 SAC 时再导入。

COMPONENTS = ("Z", "N", "E")
COMP_NAMES = {"Z": "垂直向 Z", "N": "北南向 N", "E": "东西向 E"}

# 仪器传递函数（来自《EPS系列说明书》附录：系统传递函数及灵敏度），速度响应，单位 counts/(m/s)
INSTRUMENTS = {
    "EPS-2 (M6Q, 5s~150Hz)": dict(
        k=1.0796e10, zeros=[0, 0, -264.3, -3.927], poles=[-262.8, -3.042, -1.131, -1.023]),
    "EPS-3 (10s~150Hz)": dict(
        k=2.0685e10, zeros=[0, 0, -264.3, -3.909], poles=[-262.8, -3.042, -0.7518, -0.4449]),
}

UNITS = {
    "counts": ("原始计数", "counts", 1.0),
    "vel": ("速度", "μm/s", 1e6),
    "disp": ("位移", "μm", 1e6),
    "acc": ("加速度", "mm/s²", 1e3),
}

ADC_FULL_SCALE = 2 ** 21  # 观测到的饱和值 ±2097152

SKIP_EXT = {".LST", ".TXT", ".PY", ".M", ".PDF", ".DOCX", ".DOC", ".EXE", ".CSV", ".PNG", ".JPG",
            ".HTML", ".ZIP", ".RAR", ".MD", ".INI", ".DS_STORE", ".PRJ", ".XLSX"}


# ----------------------------------------------------------------------------
# 数据结构
# ----------------------------------------------------------------------------
@dataclass
class LogInfo:
    start: str = ""
    device: str = ""
    version: str = ""
    sps: str = ""
    lat: float = None
    lon: float = None
    alt: float = None
    status: list = field(default_factory=list)  # 每条: dict(battery, temp, pressure, pitch, roll, az, clk_err)


@dataclass
class Dataset:
    files: list
    data: dict            # comp -> np.ndarray(float64) counts
    sps: float
    start: UTCDateTime
    network: str = ""
    station: str = ""
    location: str = ""
    channels: dict = field(default_factory=dict)
    gaps: list = field(default_factory=list)
    log: LogInfo = None
    file_list: list = field(default_factory=list)  # DATAFILE.LST 条目
    errors: list = field(default_factory=list)
    tmpdir: str = ""
    owned: list = field(default_factory=list)
    sessions: list = field(default_factory=list)
    focus: tuple = (0, None)
    stations: list = field(default_factory=list)
    segments: list = field(default_factory=list)
    catalog: list = field(default_factory=list)
    source_paths: list = field(default_factory=list)

    @property
    def npts(self):
        return len(self.data["Z"])

    @property
    def duration(self):
        return self.npts / self.sps

    @property
    def end(self):
        return self.start + (self.npts - 1) / self.sps

    def times(self):
        # 五百多万点以上不再分配整条时间轴，两个月大约会有 4 GB。
        if self.npts > 5_000_000:
            from .longrec import SampleTime
            cached = getattr(self, "_times", None)
            if not isinstance(cached, SampleTime) or cached.n != self.npts:
                self._times = SampleTime(self.npts, self.sps)
            return self._times
        cached = getattr(self, "_times", None)
        if cached is None or len(cached) != self.npts:
            self._times = np.arange(self.npts, dtype=np.float64) * (1.0 / self.sps)
        return self._times


# ----------------------------------------------------------------------------
# 读取
# ----------------------------------------------------------------------------
def _dm_to_deg(v, hemi):
    v = float(v)
    deg = int(v // 100)
    d = deg + (v - deg * 100) / 60.0
    return -d if hemi in ("S", "W") else d


def parse_log(path):
    info = LogInfo()
    with open(path, "r", encoding="gbk", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    for ln in lines:
        if ln.startswith("@") and "EPS" in ln:
            m = re.match(r"@(\S+ \S+)\s+(\S+?):Ver:(\w+)", ln)
            if m:
                info.start, info.device, info.version = m.groups()
            m = re.search(r"SPS=(\d+)", ln)
            if m:
                info.sps = m.group(1)
            m = re.search(r"Alt=([-\d.]+)", ln)
            if m:
                info.alt = float(m.group(1))
            m = re.search(r"Pos=([\d.]+),([NS]),([\d.]+),([EW])", ln)
            if m:
                info.lat = _dm_to_deg(m.group(1), m.group(2))
                info.lon = _dm_to_deg(m.group(3), m.group(4))
        elif ln.startswith("#"):
            st = {}
            stamp = re.match(r"#\s*(\d{4}[-/]\d{2}[-/]\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)", ln)
            if stamp:
                st["time"] = stamp.group(1)
            gps = re.search(r"(?:GPS(?:_STATUS|_STATE)?|LOCK)\s*[=:]\s*([A-Za-z]+|\d+)", ln, re.I)
            if gps:
                st["gps"] = gps.group(1)
            for key, pat, scale in [
                ("battery", r"BAT_V=([-\d.]+)", 1.0),
                ("temp", r"T=([-\d.]+)", 0.1),
                ("pressure", r"P=([-\d.]+)", 1e-4),
                ("pitch", r"Theta=([-\d.]+)", 1.0),
                ("roll", r"Gamma=([-\d.]+)", 1.0),
                ("az", r"Az=([-\d.]+)", 0.1),
                ("clk_err", r"Clk_Err=([-\d.]+)", 1.0),
            ]:
                m = re.search(pat, ln)
                if m:
                    st[key] = float(m.group(1)) * scale
            if st:
                info.status.append(st)
    return info


def parse_datafile_lst(path):
    rows = []
    with open(path, "r", encoding="gbk", errors="ignore") as f:
        for ln in f:
            m = re.match(r"\s*(\d+)\s+(\S+ \S+)\s+\d+:(\S+)\s+(\d+)sps", ln)
            if m:
                rows.append(dict(index=m.group(1), time=m.group(2), file=m.group(3), sps=int(m.group(4))))
    return rows


def collect_paths(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for name in sorted(os.listdir(p)):
                fp = os.path.join(p, name)
                if os.path.isfile(fp):
                    out.append(fp)
        elif os.path.isfile(p):
            out.append(p)
    return out


def _comp_of(channel):
    """只认已经写明方向的 Z/N/E。BH1、BH2 在没有方位资料时不改叫北向或东向。"""
    c = (channel or "")[-1:].upper()
    if c in ("Z", "N", "E"):
        return c
    if c == "3":
        return "Z"
    return ""


def _finite_runs(x):
    """连续有效样点的左闭右开区间。整段都有效时只返回一段。"""
    good = np.isfinite(np.asarray(x))
    n = int(good.size)
    if n == 0 or bool(good.all()):
        return [(0, n)] if n else []
    if not bool(good.any()):
        return []
    diff = np.diff(good.astype(np.int8))
    starts = list(np.flatnonzero(diff == 1) + 1)
    ends = list(np.flatnonzero(diff == -1) + 1)
    if bool(good[0]):
        starts.insert(0, 0)
    if bool(good[-1]):
        ends.append(n)
    return list(zip(starts, ends))


def _gaps_from_array(x, sps, start, channel):
    """数组里的空缺就是未采集，不把空缺算进有效样点。"""
    n = len(x)
    runs = _finite_runs(x)
    if runs == [(0, n)]:
        return []
    gaps = []
    cursor = 0
    spans = runs or []
    if not spans and n:
        spans = []
        cursor = n
        gaps.append(_gap_record(0, n, sps, start, channel))
        return gaps
    for a, b in spans:
        if a > cursor:
            gaps.append(_gap_record(cursor, a, sps, start, channel))
        cursor = b
    if cursor < n:
        gaps.append(_gap_record(cursor, n, sps, start, channel))
    return gaps


def focus_range(ds):
    """当前分析用的样点区间。没有单独指定时就是整段。"""
    n = int(ds.npts)
    focus = getattr(ds, "focus", None) or (0, None)
    i0 = 0 if focus[0] is None else int(focus[0])
    i1 = n if len(focus) < 2 or focus[1] is None else int(focus[1])
    i0 = min(max(0, i0), n)
    i1 = min(max(i0, i1), n)
    return i0, i1


def attach_sessions(ds, min_gap=600.0):
    """停机超过 min_gap 秒就分成不同观测任务。默认分析最长的那一段。"""
    n = int(ds.npts)
    sps = float(ds.sps)
    chosen = [g for g in ds.gaps if g.get("seconds", 0) >= min_gap and "i0" in g
              and str(g.get("channel", "")).endswith("Z")]
    if not chosen:
        chosen = [g for g in ds.gaps if g.get("seconds", 0) >= min_gap and "i0" in g]
    cuts = sorted((int(g["i0"]), int(g["i1"])) for g in chosen)
    merged = []
    for a, b in cuts:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    spans = []
    cursor = 0
    for a, b in merged:
        if a > cursor:
            spans.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < n:
        spans.append((cursor, n))
    sessions = []
    origin = ds.start
    for a, b in spans:
        if b - a < int(60 * sps):
            continue
        hours = (b - a) / sps / 3600.0
        begin = origin + a / sps + 8 * 3600
        sessions.append(dict(
            i0=int(a), i1=int(b),
            label=f"任务 {len(sessions) + 1} · {begin.strftime('%m-%d %H:%M')} 起 · {hours:.2f} 小时",
        ))
    ds.sessions = sessions
    if len(sessions) > 1:
        longest = max(sessions, key=lambda s: s["i1"] - s["i0"])
        ds.focus = (longest["i0"], longest["i1"])
    else:
        ds.focus = (0, n)
    return ds


def _gap_record(i0, i1, sps, start, channel):
    return dict(
        channel=channel,
        start=str(start + i0 / sps)[:22],
        end=str(start + i1 / sps)[:22],
        seconds=float((i1 - i0) / sps),
        samples=int(i1 - i0),
        i0=int(i0),
        i1=int(i1),
    )


def load_dataset(paths):
    from . import longrec
    from obspy import Stream, read

    clear_physical_cache()
    loaded = longrec.try_load(paths)
    if loaded is not None:
        return loaded
    paths = collect_paths(paths)
    st = Stream()
    log = None
    lst = []
    used, errors = [], []
    for p in paths:
        name = os.path.basename(p).upper()
        ext = os.path.splitext(name)[1]
        if ext == ".LOG":
            try:
                log = parse_log(p)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{name}: 日志解析失败 {e}")
            continue
        if ext in SKIP_EXT:
            if name == "DATAFILE.LST":
                lst = parse_datafile_lst(p)
            continue
        if os.path.getsize(p) < 512:
            continue
        try:
            fmt = "SAC" if ext == ".SAC" else "MSEED"
            s = read(p, format=fmt)
            st += s
            used.append(p)
        except Exception:
            try:
                st += read(p)
                used.append(p)
            except Exception:
                errors.append(f"{os.path.basename(p)}: 不是可识别的地震数据文件，已跳过")

    if len(st) == 0:
        raise ValueError("没有找到可用的地震数据文件（MiniSEED / MSD / SAC）。")

    groups = {}
    order = []
    for tr in st:
        key = (
            (tr.stats.network or "").strip(),
            (tr.stats.station or "").strip(),
            (tr.stats.location or "").strip(),
            round(float(tr.stats.sampling_rate), 6),
        )
        if key not in groups:
            order.append(key)
            groups[key] = []
        groups[key].append(tr)
    use_log = log
    if log is not None and len(groups) > 1:
        use_log = None
        errors.append("文件夹里有多台仪器或多种采样率。这份日志没有自动套用，避免把一台的坐标用到另一台上。")
    stations = [_assemble_station(Stream(groups[key]), used, use_log, lst, list(errors)) for key in order]
    primary = max(stations, key=lambda d: int(d.npts))
    for d in stations:
        d.stations = stations
    if len(stations) > 1:
        names = "、".join(f"{d.network}.{d.station}" for d in stations)
        primary.errors.append(
            f"这批文件包含 {len(stations)} 个台站（{names}）。"
            f"当前打开样点最多的 {primary.network}.{primary.station}，可以在左侧或台站页切换。"
        )
    return primary


def _assemble_station(st, used, log, lst, errors):
    sps_set = sorted({float(tr.stats.sampling_rate) for tr in st})
    if len(sps_set) > 1:
        raise ValueError(
            f"同一台站、同一位置里有多个采样率 {sps_set}。不同采样率要分开保存，不能删掉其中一路。"
        )
    segments = []
    for tr in st:
        segments.append(dict(
            network=tr.stats.network or "",
            station=tr.stats.station or "",
            location=tr.stats.location or "",
            channel=tr.stats.channel or "",
            start=str(tr.stats.starttime),
            npts=int(tr.stats.npts),
            sps=float(tr.stats.sampling_rate),
        ))

    st.sort(keys=["starttime"])
    gaps = []
    for ch in sorted({tr.stats.channel for tr in st}):
        trs = sorted([tr for tr in st if tr.stats.channel == ch], key=lambda t: t.stats.starttime)
        for a, b in zip(trs[:-1], trs[1:]):
            dt = b.stats.starttime - a.stats.endtime - a.stats.delta
            if dt > 1.5 * a.stats.delta:
                gaps.append(dict(channel=ch, start=str(a.stats.endtime)[:22], end=str(b.stats.starttime)[:22],
                                 seconds=float(dt)))
    for tr in st:
        tr.data = np.asarray(tr.data, dtype=np.float64)
    # 缺测保持为缺测。线性插值会把停机区间变成假波形，安静窗口会把它当成真实记录。
    st.merge(method=0, fill_value=np.nan)

    comps = {}
    chans = {}
    for tr in st:
        c = _comp_of(tr.stats.channel)
        if c in COMPONENTS and c not in comps:
            comps[c] = tr
            chans[c] = tr.stats.channel
    if not comps:
        raise ValueError("数据中没有识别到 Z/N/E 分量。")
    # 缺失分量用零补齐
    ref = next(iter(comps.values()))
    # 各分量保留自己的起止。统一数组取并集，缺的位置留空，不裁掉某一道多出来的样点。
    t0 = min(tr.stats.starttime for tr in comps.values())
    t1 = max(tr.stats.endtime for tr in comps.values())
    for c in COMPONENTS:
        if c not in comps:
            errors.append(f"缺少 {c} 分量，这一道没有采集，没有用 0 填充")
    sps = ref.stats.sampling_rate
    n = int(round((t1 - t0) * sps)) + 1
    data = {}
    for c in COMPONENTS:
        if c in comps:
            tr = comps[c]
            i0 = int(round((tr.stats.starttime - t0) * sps))
            samples = np.ma.filled(np.ma.asarray(tr.data), np.nan)
            samples = np.asarray(samples, dtype=np.float64)
            buf = np.full(n, np.nan)
            a = max(0, i0)
            b = min(n, i0 + len(samples))
            if b > a:
                buf[a:b] = samples[a - i0:b - i0]
            phase_ms = ((tr.stats.starttime - t0) - i0 / sps) * 1000.0
            if abs(phase_ms) > 0.5:
                errors.append(
                    f"{c} 分量原始起始时刻和统一格点相差 {phase_ms:.1f} ms。"
                    "原始文件没有改，对齐时取了最近的样点。"
                )
            data[c] = buf
        else:
            data[c] = np.full(n, np.nan)
    scanned = []
    for c in COMPONENTS:
        if c in data:
            scanned.extend(_gaps_from_array(data[c], sps, t0, chans.get(c, c)))
    if scanned:
        gaps = scanned

    ds = Dataset(files=used, data=data, sps=sps, start=t0, network=ref.stats.network,
                 station=ref.stats.station, location=ref.stats.location, channels=chans,
                 gaps=gaps, log=log, file_list=lst, errors=errors, segments=segments)
    return attach_sessions(ds)


# ----------------------------------------------------------------------------
# 预处理
# ----------------------------------------------------------------------------
def instrument_response(freqs, inst):
    s = 2j * np.pi * np.asarray(freqs, dtype=float)
    h = np.full_like(s, inst["k"], dtype=complex)
    for z in inst["zeros"]:
        h = h * (s - z)
    for p in inst["poles"]:
        h = h / (s - p)
    return h


def remove_response(x, sps, inst, unit="vel", pre_filt=(0.05, 0.1, None, None)):
    """频域去仪器响应，输出 SI 单位（m/s, m, m/s²）。"""
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(n)))
    x = x - np.mean(x)
    x = x * signal.windows.tukey(n, 0.02)
    X = np.fft.rfft(x, nfft)
    f = np.fft.rfftfreq(nfft, 1 / sps)
    H = instrument_response(f, inst)
    H[0] = 1.0
    Y = X / H
    w = 2j * np.pi * f
    if unit == "disp":
        w[0] = 1.0
        Y = Y / w
    elif unit == "acc":
        Y = Y * w
    # 预滤波（余弦锥），防止低频噪声被放大
    f1, f2, f3, f4 = pre_filt
    nyq = sps / 2
    f3 = f3 or nyq * 0.9
    f4 = f4 or nyq * 0.98
    taper = np.ones_like(f)
    taper[f <= f1] = 0
    m = (f > f1) & (f < f2)
    taper[m] = 0.5 * (1 - np.cos(np.pi * (f[m] - f1) / (f2 - f1)))
    m = (f > f3) & (f < f4)
    taper[m] = 0.5 * (1 + np.cos(np.pi * (f[m] - f3) / (f4 - f3)))
    taper[f >= f4] = 0
    Y = Y * taper
    return np.fft.irfft(Y, nfft)[:n]


def _require_filter_band(sps, ftype, fmin, fmax):
    """先检查频带，再碰数据。非法参数不能被后面的缺口处理吃掉。"""
    if ftype == "none":
        return
    nyq = float(sps) / 2.0
    if ftype == "bandpass":
        if not (0 < float(fmin) < float(fmax) < nyq):
            raise ValueError(f"带通 {fmin:g}–{fmax:g} Hz 无效。奈奎斯特频率是 {nyq:g} Hz，不能改到频带里面再当没事。")
    elif ftype == "highpass":
        if not (0 < float(fmin) < nyq):
            raise ValueError(f"高通 {fmin:g} Hz 无效。奈奎斯特频率是 {nyq:g} Hz。")
    elif ftype == "lowpass":
        if not (0 < float(fmax) < nyq):
            raise ValueError(f"低通 {fmax:g} Hz 无效。奈奎斯特频率是 {nyq:g} Hz。")
    elif ftype == "bandstop":
        if not (0 < float(fmin) < float(fmax) < nyq):
            raise ValueError(f"带阻 {fmin:g}–{fmax:g} Hz 无效。奈奎斯特频率是 {nyq:g} Hz。")
    else:
        raise ValueError(f"不认识的滤波类型：{ftype}")


def apply_filter(x, sps, ftype, fmin, fmax, order=4, zerophase=True):
    x = np.asarray(x, dtype=float)
    if ftype == "none":
        return x
    if x.size == 0:
        raise ValueError("滤波的时间窗是空的。")
    if not np.isfinite(x).any():
        raise ValueError("这一段没有有效样点，不能滤波。")
    _require_filter_band(sps, ftype, fmin, fmax)
    nyq = float(sps) / 2.0
    if ftype == "bandpass":
        sos = signal.butter(order, [fmin / nyq, fmax / nyq], btype="band", output="sos")
    elif ftype == "highpass":
        sos = signal.butter(order, fmin / nyq, btype="high", output="sos")
    elif ftype == "lowpass":
        sos = signal.butter(order, fmax / nyq, btype="low", output="sos")
    else:
        sos = signal.butter(order, [fmin / nyq, fmax / nyq], btype="bandstop", output="sos")
    if zerophase and x.size <= 3 * (order + 1):
        raise ValueError("记录太短，不能做零相位滤波。")
    return signal.sosfiltfilt(sos, x) if zerophase else signal.sosfilt(sos, x)


@dataclass
class ProcParams:
    unit: str = "vel"
    instrument: str = "EPS-2 (M6Q, 5s~150Hz)"
    sensitivity: float = 1.0796e10
    detrend: bool = True
    ftype: str = "bandpass"
    fmin: float = 0.2
    fmax: float = 30.0
    order: int = 4
    zerophase: bool = True
    # 外部 StationXML／RESP／SAC PZ。非空时不再使用说明书灵敏度。
    response_path: str = ""


def get_instrument(params):
    inst = dict(INSTRUMENTS[params.instrument])
    inst["k"] = params.sensitivity
    return inst


_POOL = None
_NATIVE = None
_NATIVE_TRIED = False


def _executor():
    """三个分量彼此独立，分到不同核心上同时算。"""
    global _POOL
    if _POOL is None:
        n = min(3, os.cpu_count() or 1)
        _POOL = ThreadPoolExecutor(max_workers=n) if n > 1 else False
    return _POOL or None


def _map_components(fn):
    ex = _executor()
    if ex is None:
        return {c: fn(c) for c in COMPONENTS}
    return dict(zip(COMPONENTS, ex.map(fn, COMPONENTS)))


def _native():
    global _NATIVE, _NATIVE_TRIED
    if _NATIVE_TRIED:
        return _NATIVE
    _NATIVE_TRIED = True
    try:
        import ctypes
        if getattr(sys, "frozen", False):
            path = os.path.join(sys._MEIPASS, "native", "eps_native.dll")
        else:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", "eps_native.dll")
        if not os.path.isfile(path):
            return None
        lib = ctypes.CDLL(path)
        lib.ko_apply.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
        lib.ko_apply.restype = None
        _NATIVE = lib
    except OSError:
        _NATIVE = None
    return _NATIVE


def _ko_apply(A, W):
    """用 C 计算 A @ W.T。库打不开时退回 NumPy，结果一致。"""
    A = np.ascontiguousarray(A, dtype=np.float64)
    W = np.ascontiguousarray(W, dtype=np.float64)
    lib = _native()
    if lib is None or A.size == 0 or W.size == 0:
        return A @ W.T
    out = np.empty((A.shape[0], W.shape[0]), dtype=np.float64)
    lib.ko_apply(
        A.ctypes.data_as(ctypes_ptr()), W.ctypes.data_as(ctypes_ptr()),
        int(A.shape[0]), int(A.shape[1]), int(W.shape[0]), out.ctypes.data_as(ctypes_ptr()))
    return out


def ctypes_ptr():
    import ctypes
    return ctypes.POINTER(ctypes.c_double)


def _detrend_windows(x, starts, nwin):
    """一次去掉所有窗口的直线趋势，和逐窗 scipy.signal.detrend 相同。"""
    starts = np.asarray(starts, dtype=np.int64)
    if len(starts) == 0:
        return np.empty((0, nwin))
    segs = np.asarray(x, dtype=float)[starts[:, None] + np.arange(nwin)]
    basis = np.empty((nwin, 2))
    basis[:, 0] = np.arange(1, nwin + 1) / nwin
    basis[:, 1] = 1.0
    coef, *_ = np.linalg.lstsq(basis, segs.T, rcond=None)
    return segs - (basis @ coef).T


_PHYS_CACHE = {}
_CACHE_LOCK = threading.Lock()


def clear_physical_cache():
    """不再按对象 id 和首尾样点缓存物理量。调用点保留，避免旧代码报错。"""
    with _CACHE_LOCK:
        _PHYS_CACHE.clear()


def _to_physical_finite(x, sps, params, unit, ds=None, comp=None, start=None):
    """一段已经确认连续、有限的记录。去趋势和去响应都不跨出这段。"""
    work = np.array(x, dtype=float, copy=True)
    if work.size == 0:
        return work
    if work.size < 2:
        work = work - np.mean(work)
    elif params.detrend:
        work = signal.detrend(work, type="linear")
    else:
        work = work - np.mean(work)
    if unit != "counts":
        response_path = getattr(params, "response_path", "")
        if response_path:
            if ds is None or comp not in COMPONENTS or start is None:
                raise ValueError("外部响应校正必须提供当前台站、分量和绝对起始时间。")
            from .dataproc import correct_response, load_response
            work = correct_response(work, sps, start, ds, comp, load_response(response_path), unit=unit)
        else:
            work = remove_response(work, sps, get_instrument(params), unit)
    return work


def to_physical(x, sps, params, unit=None, ds=None, comp=None, start=None):
    """counts -> SI。外部响应需要 ds、comp 和绝对 start；缺口保持 NaN。"""
    unit = unit or params.unit
    x = np.asarray(x, dtype=float)
    if x.size == 0 or not np.isfinite(x).any():
        return np.full(x.shape, np.nan, dtype=float)
    if start is None and ds is not None:
        start = ds.start
    if np.isfinite(x).all():
        return _to_physical_finite(x, sps, params, unit, ds, comp, start)
    out = np.full(x.shape, np.nan, dtype=float)
    for a, b in _finite_runs(x):
        part_start = None if start is None else start + a / float(sps)
        out[a:b] = _to_physical_finite(x[a:b], sps, params, unit, ds, comp, part_start)
    return out


def _filter_trace(x, sps, params):
    """先验证滤波参数，再按连续段计算。只有短到不能做零相位滤波的段保持 NaN。"""
    x = np.asarray(x, dtype=float)
    if x.size == 0 or params.ftype == "none":
        return x
    _require_filter_band(sps, params.ftype, params.fmin, params.fmax)
    if not np.isfinite(x).any():
        return np.full(x.shape, np.nan, dtype=float)
    if np.isfinite(x).all():
        return apply_filter(x, sps, params.ftype, params.fmin, params.fmax, params.order, params.zerophase)
    out = np.full(x.shape, np.nan, dtype=float)
    for a, b in _finite_runs(x):
        try:
            out[a:b] = apply_filter(
                x[a:b], sps, params.ftype, params.fmin, params.fmax, params.order, params.zerophase)
        except ValueError as exc:
            if "太短" not in str(exc):
                raise
    return out


def process(ds, params):
    """返回 comp -> 显示单位数据。缺测分量和缺口不参与滤波，其余分量照常返回。"""
    if ds.npts > 5_000_000:
        from . import longrec
        return longrec.process(ds, params)
    scale = UNITS[params.unit][2]

    def one(c):
        raw = ds.data.get(c)
        if raw is None:
            return np.full(int(ds.npts), np.nan, dtype=float)
        y = _filter_trace(to_physical(raw, ds.sps, params, ds=ds, comp=c), ds.sps, params)
        return np.asarray(y, dtype=float) * scale

    return _map_components(one)


# ----------------------------------------------------------------------------
# 统计与质量
# ----------------------------------------------------------------------------
def clip_mask(x, min_run=3):
    """削波检测：在信号极值附近出现 >= min_run 个完全相同的连续采样点。"""
    x = np.asarray(x)
    mask = np.zeros(len(x), bool)
    if len(x) and not np.isfinite(x).all():
        for a, b in _finite_runs(x):
            mask[a:b] = clip_mask(x[a:b], min_run)
        return mask
    if len(x) < min_run + 1:
        return mask
    med = np.median(x)
    dev = np.abs(x - med)
    lim = 0.5 * dev.max()
    eq = np.diff(x) == 0
    run = eq.copy()
    for k in range(1, min_run - 1):
        run[:-k] &= eq[k:]
        run[-k:] = False
    idx = np.where(run & (dev[:-1] > lim))[0]
    for i in idx:
        mask[i:i + min_run] = True
    return mask


def quality_stats(ds, params):
    if ds.npts > 5_000_000:
        from . import longrec
        return longrec.quality(ds, params)

    def one(c):
        raw = ds.data[c]
        if not np.isfinite(raw).all():
            return _quality_with_holes(ds, params, c)
        clip = int(clip_mask(raw).sum())
        vel = to_physical(raw, ds.sps, params, unit="vel", ds=ds, comp=c)
        vel = apply_filter(vel, ds.sps, "bandpass", 0.5, min(40, ds.sps * 0.45))
        absv = np.abs(vel)
        return dict(
            offset=float(np.mean(raw)),
            raw_min=float(raw.min()), raw_max=float(raw.max()),
            clip=clip,
            rms_um=float(np.sqrt(np.mean(vel ** 2))) * 1e6,
            pgv_um=float(absv.max()) * 1e6,
            pgv_t=float(np.argmax(absv) / ds.sps),
            noise_um=float(np.sqrt(np.median(vel ** 2))) * 1e6,
            quantity="velocity", unit_name="μm/s",
        )

    return _map_components(one)


def _quality_with_holes(ds, params, comp):
    """只统计真正采到的样点。缺口两侧分开滤波，状态不跨过去。"""
    raw = np.asarray(ds.data[comp], dtype=np.float64)
    valid = np.isfinite(raw)
    raw_v = raw[valid]
    clip = int(clip_mask(raw_v).sum()) if len(raw_v) else 0
    parts = []
    for a, b in _finite_runs(raw):
        if b - a < 8:
            continue
        try:
            vel = to_physical(raw[a:b], ds.sps, params, unit="vel", ds=ds, comp=comp,
                              start=ds.start + a / float(ds.sps))
            vel = apply_filter(vel, ds.sps, "bandpass", 0.5, min(40, ds.sps * 0.45))
        except ValueError:
            continue
        parts.append(vel)
    if not parts:
        return dict(
            offset=float("nan"), raw_min=float("nan"), raw_max=float("nan"), clip=0,
            rms_um=float("nan"), pgv_um=float("nan"), pgv_t=float("nan"), noise_um=float("nan"),
            quantity="velocity", unit_name="μm/s",
        )
    vel = np.concatenate(parts)
    absv = np.abs(vel)
    peak_t = 0.0
    peak_a = -1.0
    for a, b in _finite_runs(raw):
        if b - a < 8:
            continue
        try:
            piece = to_physical(raw[a:b], ds.sps, params, unit="vel", ds=ds, comp=comp,
                                start=ds.start + a / float(ds.sps))
            piece = apply_filter(piece, ds.sps, "bandpass", 0.5, min(40, ds.sps * 0.45))
        except ValueError:
            continue
        k = int(np.argmax(np.abs(piece)))
        amp = float(np.abs(piece[k]))
        if amp > peak_a:
            peak_a = amp
            peak_t = (a + k) / ds.sps
    return dict(
        offset=float(raw_v.mean()) if len(raw_v) else 0.0,
        raw_min=float(raw_v.min()) if len(raw_v) else 0.0,
        raw_max=float(raw_v.max()) if len(raw_v) else 0.0,
        clip=clip,
        rms_um=float(np.sqrt(np.mean(vel ** 2))) * 1e6,
        pgv_um=float(absv.max()) * 1e6,
        pgv_t=float(peak_t),
        noise_um=float(np.sqrt(np.median(vel ** 2))) * 1e6,
        quantity="velocity", unit_name="μm/s",
    )


# ----------------------------------------------------------------------------
# 频谱
# ----------------------------------------------------------------------------
def ko_matrix(freqs, centers, b=40.0):
    """Konno-Ohmachi 平滑权重矩阵 (len(centers), len(freqs))。"""
    f = np.asarray(freqs)[None, :]
    fc = np.asarray(centers)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = b * np.log10(f / fc)
        w = (np.sin(x) / x) ** 4
    w[~np.isfinite(w)] = 0.0
    w[np.isclose(f / fc, 1.0) & np.ones_like(w, dtype=bool)] = 1.0
    w[:, np.asarray(freqs) <= 0] = 0.0
    s = w.sum(axis=1, keepdims=True)
    s[s == 0] = 1
    return w / s


def psd_welch(x, sps, seg_seconds=60.0):
    nper = int(min(len(x), max(64, seg_seconds * sps)))
    f, p = signal.welch(x, fs=sps, nperseg=nper, noverlap=nper // 2, window="hann", detrend="linear")
    return f, p


def _psd_over_runs(raw, sps, params, seg_seconds, ds=None, comp=None, start=None):
    """Welch 只做在连续实测段上，不跨未采集间隔；每段保留自己的响应时间。"""
    nper = int(min(len(raw), max(64, seg_seconds * sps)))
    acc = None
    freq = None
    weight = 0
    hop = max(1, nper // 2)
    for a, b in _finite_runs(raw):
        if b - a < nper:
            continue
        seg = np.asarray(raw[a:b], dtype=np.float64)
        if params.unit == "counts":
            f, p = psd_welch(signal.detrend(seg), sps, seg_seconds)
        else:
            v = to_physical(seg, sps, params, unit="vel", ds=ds, comp=comp,
                            start=None if start is None else start + a / float(sps))
            f, p = psd_welch(v, sps, seg_seconds)
        segs = 1 + max(0, (len(seg) - nper) // hop)
        if acc is None:
            acc = np.zeros_like(p)
            freq = f
        m = min(len(acc), len(p))
        acc[:m] += p[:m] * segs
        weight += segs
    if acc is None or weight == 0:
        return None
    p = acc / weight
    if params.unit == "counts":
        return dict(f=freq, psd=p, db=10 * np.log10(np.maximum(p, 1e-30)), unit="counts²/Hz")
    acc_psd = p * (2 * np.pi * freq) ** 2
    return dict(f=freq, psd=p, db=10 * np.log10(np.maximum(acc_psd, 1e-30)),
                unit="dB (m/s²)²/Hz", vel_asd=np.sqrt(p))


def nlnm_nhnm():
    from obspy.signal.spectral_estimation import get_nlnm, get_nhnm
    p1, d1 = get_nlnm()
    p2, d2 = get_nhnm()
    return (1 / p1, d1), (1 / p2, d2)


def compute_spectra(ds, params, i0=0, i1=None, seg_seconds=60.0):
    """对 [i0, i1) 区段计算加速度 PSD(dB) 与速度振幅谱。"""
    if ds.npts > 5_000_000:
        from . import longrec
        return longrec.spectra(ds, params, i0, i1 if i1 is not None else ds.npts, seg_seconds)
    i1 = i1 or ds.npts
    if i1 - i0 < 64:
        return None

    def one(c):
        raw = ds.data[c][i0:i1]
        if not np.isfinite(raw).all():
            return _psd_over_runs(raw, ds.sps, params, seg_seconds, ds=ds, comp=c,
                                  start=ds.start + i0 / float(ds.sps))
        if params.unit == "counts":
            x = signal.detrend(raw)
            f, p = psd_welch(x, ds.sps, seg_seconds)
            return dict(f=f, psd=p, db=10 * np.log10(np.maximum(p, 1e-30)), unit="counts²/Hz")
        v = to_physical(raw, ds.sps, params, unit="vel", ds=ds, comp=c,
                        start=ds.start + i0 / float(ds.sps))
        f, p = psd_welch(v, ds.sps, seg_seconds)
        acc = p * (2 * np.pi * f) ** 2
        return dict(f=f, psd=p, db=10 * np.log10(np.maximum(acc, 1e-30)),
                    unit="dB (m/s²)²/Hz", vel_asd=np.sqrt(p))

    return _map_components(one)


def spectrogram(x, sps, win_seconds=10.0, overlap=0.5):
    """时频谱。整段都有效时与原来的算法相同；有缺口时只计算完全落在实测段内的窗口。"""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    nper = int(max(32, round(float(win_seconds) * float(sps))))
    nper = min(nper, n)
    if n < nper:
        raise ValueError("当前时间范围没有足够长度的有效记录。")
    nover = int(nper * float(overlap))
    if nover >= nper:
        nover = nper - 1
    if np.isfinite(x).all():
        f, t, S = signal.spectrogram(
            x, fs=sps, nperseg=nper, noverlap=nover, window="hann",
            detrend="linear", scaling="density", mode="psd")
        return f, t, 10 * np.log10(np.maximum(S, 1e-30))
    hop = nper - nover
    starts = np.arange(0, n - nper + 1, hop)
    finite = np.isfinite(x)
    cs = np.empty(n + 1, np.int64)
    cs[0] = 0
    cs[1:] = np.cumsum(finite, dtype=np.int64)
    valid = cs[starts + nper] - cs[starts] == nper
    if not bool(valid.any()):
        raise ValueError("当前时间范围没有足够长度的有效记录。")
    flag = np.concatenate([[False], valid, [False]])
    diff = np.diff(flag.astype(np.int8))
    groups = list(zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)))
    power = None
    freq = None
    for a, b in groups:
        i0 = int(starts[a])
        i1 = int(starts[b - 1]) + nper
        seg = np.ascontiguousarray(x[i0:i1])
        ff, _tt, ss = signal.spectrogram(
            seg, fs=sps, nperseg=nper, noverlap=nover, window="hann",
            detrend="linear", scaling="density", mode="psd")
        if ss.shape[1] != b - a:
            raise ValueError("时频谱窗口数量和连续段不一致。")
        if power is None:
            power = np.full((ss.shape[0], len(starts)), np.nan, dtype=np.float64)
            freq = ff
        power[:, a:b] = ss
    db = np.full_like(power, np.nan)
    good = np.isfinite(power)
    db[good] = 10 * np.log10(np.maximum(power[good], 1e-30))
    t = (starts + nper / 2.0) / float(sps)
    return freq, t, db


def _fft_peak_hz(seg, sps):
    """频谱主峰。和零交叉频率分开算，没有有效频点时返回 None。"""
    seg = np.asarray(seg, dtype=float)
    seg = seg[np.isfinite(seg)]
    if seg.size < 16:
        return None
    seg = seg - float(np.mean(seg))
    if not np.any(seg):
        return None
    spec = np.abs(np.fft.rfft(seg))
    freq = np.fft.rfftfreq(seg.size, 1.0 / float(sps))
    if freq.size < 2 or not np.isfinite(spec[1:]).any():
        return None
    k = int(np.argmax(spec[1:])) + 1
    if not np.isfinite(spec[k]) or spec[k] <= 0:
        return None
    return float(freq[k])


# ----------------------------------------------------------------------------
# STA/LTA
# ----------------------------------------------------------------------------
def classic_sta_lta(x, nsta, nlta):
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all():
        out = np.full(len(x), np.nan)
        warm = int(nlta)
        for a, b in _finite_runs(x):
            if b - a <= warm:
                continue
            out[a:b] = classic_sta_lta(x[a:b], nsta, nlta)
            out[a:a + warm] = np.nan
        return out
    x2 = x ** 2
    c = np.concatenate([[0.0], np.cumsum(x2)])
    n = len(x)
    sta = np.zeros(n)
    lta = np.zeros(n)
    idx = np.arange(n)
    s0 = np.maximum(idx - nsta + 1, 0)
    l0 = np.maximum(idx - nlta + 1, 0)
    sta = (c[idx + 1] - c[s0]) / (idx + 1 - s0)
    lta = (c[idx + 1] - c[l0]) / (idx + 1 - l0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(lta > 0, sta / lta, 0.0)
    r[:nlta] = np.nan
    return r


def recursive_sta_lta(x, nsta, nlta):
    from obspy.signal.trigger import recursive_sta_lta as rsl
    return rsl(np.ascontiguousarray(x, dtype=np.float64), nsta, nlta)


def detect_events(ds, params, fmin=1.0, fmax=20.0, sta=1.0, lta=30.0, thr_on=3.5, thr_off=1.5,
                  min_dur=1.0, comp="Z", start_index=None, end_index=None):
    n = int(ds.npts)
    if start_index is None and end_index is None:
        start_index, end_index = focus_range(ds)
    i0 = 0 if start_index is None else max(0, int(start_index))
    i1 = n if end_index is None else min(n, int(end_index))
    if i1 < i0:
        i1 = i0
    if i1 - i0 > 5_000_000:
        from . import longrec
        return longrec.events(ds, params, fmin, fmax, sta, lta, thr_on, thr_off, min_dur, comp, i0, i1)
    if not (i0 == 0 and i1 == n):
        sliced = Dataset(
            files=list(ds.files),
            data={c: np.asarray(ds.data[c][i0:i1], dtype=np.float64) for c in COMPONENTS},
            sps=ds.sps, start=ds.start + i0 / ds.sps,
            network=ds.network, station=ds.station, location=ds.location,
            channels=dict(ds.channels), gaps=[], log=ds.log, file_list=list(ds.file_list or []),
        )
        out = detect_events(
            sliced, params, fmin, fmax, sta, lta, thr_on, thr_off, min_dur, comp,
            start_index=0, end_index=sliced.npts)
        shift = i0 / float(ds.sps)
        for e in out["events"]:
            e["on"] += shift
            e["off"] += shift
            e["peak_t"] += shift
        if out.get("cft_t") is not None:
            out["cft_t"] = np.asarray(out["cft_t"], dtype=float) + shift
        else:
            out["cft_t"] = np.arange(len(out["cft"]), dtype=float) / float(ds.sps) + shift
        out["start_index"] = i0
        out["end_index"] = i1
        return out
    if ds.npts > 5_000_000:
        from . import longrec
        return longrec.events(ds, params, fmin, fmax, sta, lta, thr_on, thr_off, min_dur, comp)
    from obspy.signal.trigger import trigger_onset
    sps = ds.sps
    unit = "vel" if params.unit != "counts" else "counts"

    def prep(c):
        raw = np.asarray(ds.data[c], dtype=float)
        if raw.size == 0 or not np.isfinite(raw).any():
            return np.full(raw.shape if raw.ndim else (n,), np.nan, dtype=float)
        return apply_filter(to_physical(raw, sps, params, unit=unit, ds=ds, comp=c,
                                       start=ds.start), sps, "bandpass", fmin, fmax)

    if not np.isfinite(ds.data[comp]).all():
        return _events_with_holes(ds, params, fmin, fmax, sta, lta, thr_on, thr_off, min_dur, comp)
    filts = _map_components(prep)
    v = filts[comp]
    cft = recursive_sta_lta(v, int(sta * sps), int(lta * sps))
    warm = int(2 * lta * sps)
    trig_cft = np.array(cft, dtype=float, copy=True)
    trig_cft[:warm] = 0
    cft = np.array(cft, dtype=float, copy=True)
    cft[:warm] = np.nan
    trig = trigger_onset(trig_cft, thr_on, thr_off)
    events = []
    hz = filts
    scale = 1e6 if params.unit != "counts" else 1.0
    for on, off in trig:
        dur = (off - on) / sps
        if dur < min_dur:
            continue
        seg = v[on:off + 1]
        pk = int(np.argmax(np.abs(seg)))
        segh = np.sqrt(hz["N"][on:off + 1] ** 2 + hz["E"][on:off + 1] ** 2)
        # 主频：零交叉法
        zc = np.sum(np.abs(np.diff(np.signbit(seg).astype(int)))) / 2
        fdom = zc / dur if dur > 0 else 0
        peak_h = float(np.nanmax(segh) * scale) if np.isfinite(segh).any() else None
        events.append(dict(
            on=on / sps, off=off / sps, duration=dur, peak=float(np.abs(seg[pk]) * scale),
            peak_h=peak_h, peak_t=(on + pk) / sps,
            ratio=float(np.nanmax(cft[on:off + 1])), fdom=float(fdom),
            fdom_fft=_fft_peak_hz(seg, sps),
            component=comp,
            quantity=unit, unit_name=("μm/s" if scale != 1.0 else "counts"),
            method="recursive_sta_lta", filter_band=(float(fmin), float(fmax)),
            fdom_kind="zero_crossing",
        ))
    return dict(cft=cft, events=events, filtered=v * scale, start_index=0, end_index=n)


def _events_with_holes(ds, params, fmin, fmax, sta, lta, thr_on, thr_off, min_dur, comp):
    """每个连续段单独检测。缺口里不产生到时，滤波状态也不跨过缺口。"""
    from obspy.signal.trigger import trigger_onset
    sps = ds.sps
    unit = "vel" if params.unit != "counts" else "counts"
    scale = 1e6 if params.unit != "counts" else 1.0
    n = ds.npts
    cft = np.full(n, np.nan)
    filtered = np.full(n, np.nan)
    events = []
    nsta, nlta = int(sta * sps), int(lta * sps)
    warm = int(2 * lta * sps)
    for a, b in _finite_runs(ds.data[comp]):
        if b - a <= nlta + 8:
            continue
        v = apply_filter(to_physical(ds.data[comp][a:b], sps, params, unit=unit, ds=ds, comp=comp,
                                    start=ds.start + a / float(sps)), sps, "bandpass", fmin, fmax)
        filtered[a:b] = v * scale
        ratio = recursive_sta_lta(v, nsta, nlta)
        shown = np.array(ratio, dtype=float, copy=True)
        shown[:min(len(shown), warm)] = np.nan
        trig = np.array(ratio, dtype=float, copy=True)
        trig[:min(len(trig), warm)] = 0
        cft[a:b] = shown
        for on, off in trigger_onset(trig, thr_on, thr_off):
            dur = (off - on) / sps
            if dur < min_dur:
                continue
            seg = v[on:off + 1]
            pk = int(np.argmax(np.abs(seg)))
            nsl = np.asarray(ds.data["N"][a + on:a + off + 1])
            esl = np.asarray(ds.data["E"][a + on:a + off + 1])
            peak_h = None
            if nsl.size and esl.size and np.isfinite(nsl).all() and np.isfinite(esl).all():
                event_start = ds.start + (a + on) / float(sps)
                vn = apply_filter(to_physical(nsl, sps, params, unit=unit, ds=ds, comp="N",
                                             start=event_start), sps, "bandpass", fmin, fmax)
                ve = apply_filter(to_physical(esl, sps, params, unit=unit, ds=ds, comp="E",
                                             start=event_start), sps, "bandpass", fmin, fmax)
                m = min(len(vn), len(ve))
                if m:
                    peak_h = float(np.sqrt(vn[:m] ** 2 + ve[:m] ** 2).max() * scale)
            zc = np.sum(np.abs(np.diff(np.signbit(seg).astype(int)))) / 2
            events.append(dict(
                on=(a + on) / sps, off=(a + off) / sps, duration=dur,
                peak=float(np.abs(seg[pk]) * scale), peak_h=peak_h,
                peak_t=(a + on + pk) / sps, ratio=float(np.nanmax(shown[on:off + 1])),
                fdom=float(zc / dur) if dur > 0 else 0.0,
                fdom_fft=_fft_peak_hz(seg, sps), fdom_kind="zero_crossing",
                component=comp,
                quantity=unit, unit_name=("μm/s" if scale != 1.0 else "counts"),
                method="recursive_sta_lta", filter_band=(float(fmin), float(fmax)),
            ))
    return dict(cft=cft, events=events, filtered=filtered, start_index=0, end_index=n)


# ----------------------------------------------------------------------------
# H/V 谱比（Nakamura 法），SESAME (2004) 判据
# ----------------------------------------------------------------------------
@dataclass
class HVParams:
    win: float = 40.0
    overlap: float = 0.0
    fmin: float = 0.3
    fmax: float = 25.0
    nfreq: int = 300
    ko_b: float = 40.0
    combine: str = "quadratic"   # quadratic / geometric / N / E
    antitrigger: bool = True
    sta: float = 1.0
    lta: float = 30.0
    sta_max: float = 2.5
    sta_min: float = 0.2
    band_lo: float = 0.2
    band_hi: float = 40.0
    reject_clip: bool = True
    vs: float = 250.0


def sesame_thresholds(f0):
    if f0 < 0.2:
        return 0.25 * f0, 3.0
    if f0 < 0.5:
        return 0.20 * f0, 2.5
    if f0 < 1.0:
        return 0.15 * f0, 2.0
    if f0 < 2.0:
        return 0.10 * f0, 1.78
    return 0.05 * f0, 1.58


def band_covers(centers, f_lo, f_hi):
    """分析频点是否盖住判据要求的整段频率。盖不住就不能算通过。"""
    centers = np.asarray(centers, dtype=float)
    if centers.size == 0 or not np.isfinite(f_lo) or not np.isfinite(f_hi):
        return False
    return float(centers[0]) <= float(f_lo) and float(centers[-1]) >= float(f_hi)


def _finite_index_runs(mask):
    runs = []
    start = None
    for i, ok in enumerate(np.asarray(mask, dtype=bool)):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def _peak_bands(A, lo):
    """在每一段连续有效频率里找峰。NaN 会把频带切开，不用最小值填上。

    返回 (候选局部峰, 可信共振峰下标)。候选峰只要求是该连续段内部的局部极大。
    可信共振峰还要有相对这段幅度的显著性。没有可信峰时第二项是 None。
    """
    curve = np.asarray(A, dtype=float)
    candidates = []
    if lo < 0 or lo >= len(curve):
        return candidates, None
    search = curve[lo:]
    for a, b in _finite_index_runs(np.isfinite(search)):
        seg = search[a:b]
        if seg.size < 3:
            continue
        local, _ = signal.find_peaks(seg)
        if local.size == 0:
            continue
        span = float(np.max(seg) - np.min(seg))
        level = max(abs(float(np.median(seg))), 1e-12)
        prom_need = max(0.05, 0.02 * span) if span > max(1e-3, 0.02 * level) else None
        prominences = signal.peak_prominences(seg, local)[0]
        for p, prom in zip(local, prominences):
            idx = lo + a + int(p)
            credible = prom_need is not None and float(prom) >= prom_need and 0 < int(p) < seg.size - 1
            candidates.append(dict(
                index=idx, value=float(seg[int(p)]), prominence=float(prom), credible=bool(credible),
            ))
    credible = [c for c in candidates if c["credible"]]
    if not credible:
        return candidates, None
    best = max(credible, key=lambda c: (c["value"], c["prominence"]))
    return candidates, int(best["index"])


def _resonance_index(A, lo):
    """只返回可信共振峰。平坦、单调、被缺频切开或显著性不足时是 None。"""
    _candidates, index = _peak_bands(A, lo)
    return index


def _scenario_thickness(vs, f0, centers):
    """只有可信峰并且频带盖住 f0/4 到 4f0 时，才给带标记的厚度情景。"""
    if f0 is None or not np.isfinite(f0) or float(f0) <= 0:
        return None, "没有可信共振峰，不估算厚度。"
    if vs is None or not np.isfinite(vs) or float(vs) <= 0:
        return None, "没有给定 Vs，不估算厚度。"
    if not band_covers(centers, float(f0) / 4.0, 4.0 * float(f0)):
        return None, "分析频带没有盖住 f0/4 到 4f0，不给出厚度情景估算。"
    return float(vs) / (4.0 * float(f0)), (
        "H=Vs/(4f0) 只在有可信共振峰、且频带盖住 f0/4 到 4f0 时，作为给定 Vs 的情景估算。不是实测厚度。"
    )


def compute_hvsr(ds, params, hp: HVParams, i0=0, i1=None):
    if ds.npts > 5_000_000:
        from . import longrec
        return longrec.hvsr(ds, params, hp, i0, i1)
    sps = ds.sps
    i1 = i1 or ds.npts
    nwin = int(hp.win * sps)
    step = max(1, int(nwin * (1 - hp.overlap)))
    raw = {c: ds.data[c][i0:i1] for c in COMPONENTS}
    for c in COMPONENTS:
        if not np.isfinite(np.asarray(raw[c])).any():
            raise ValueError(f"缺少 {c} 分量的实测数据，不能计算三分量 H/V。")
    n = len(raw["Z"])
    if n < nwin:
        raise ValueError("所选数据长度小于一个分析窗口，请减小窗口长度。")
    hi = min(hp.band_hi, sps * 0.45)
    intact = all(np.isfinite(raw[c]).all() for c in COMPONENTS)
    if intact:
        filt = _map_components(lambda c: apply_filter(
            signal.detrend(raw[c]), sps, "bandpass", hp.band_lo, hi))
    else:
        filt = {}
        for c in COMPONENTS:
            band = np.full(n, np.nan)
            for a, b in _finite_runs(raw[c]):
                if b - a < 8:
                    continue
                band[a:b] = apply_filter(signal.detrend(raw[c][a:b]), sps, "bandpass", hp.band_lo, hi)
            filt[c] = band

    starts = np.arange(0, n - nwin + 1, step)
    keep = np.ones(len(starts), bool)
    reason = [""] * len(starts)
    if hp.antitrigger:
        nsta, nlta = int(hp.sta * sps), int(hp.lta * sps)
        ratios = _map_components(lambda c: classic_sta_lta(filt[c], nsta, nlta))
        for c in COMPONENTS:
            r = ratios[c]
            for k, s in enumerate(starts):
                seg = r[s:s + nwin]
                if s < nlta:
                    keep[k] = False
                    reason[k] = reason[k] or "起始段（LTA 未稳定）"
                elif not np.isfinite(seg).all():
                    keep[k] = False
                    reason[k] = reason[k] or f"{c} 分量 STA/LTA 尚未稳定"
                elif seg.max() > hp.sta_max or seg.min() < hp.sta_min:
                    keep[k] = False
                    reason[k] = reason[k] or f"{c} 分量 STA/LTA 超限（瞬态干扰）"
    if hp.reject_clip:
        for c in COMPONENTS:
            cm = clip_mask(raw[c])
            if not cm.any():
                continue
            for k, s in enumerate(starts):
                if cm[s:s + nwin].any():
                    keep[k] = False
                    reason[k] = reason[k] or f"{c} 分量削波饱和"
    missing = np.zeros(len(starts), dtype=bool)
    for k, s in enumerate(starts):
        s = int(s)
        if any(not np.isfinite(raw[c][s:s + nwin]).all() for c in COMPONENTS):
            missing[k] = True
            keep[k] = False
            reason[k] = reason[k] or "窗口含未采集数据"
    # 振幅离群窗口剔除（基于 Z 分量 RMS 的稳健统计）
    if not missing.any():
        rms = np.array([np.std(filt["Z"][s:s + nwin]) for s in starts])
    else:
        rms = np.zeros(len(starts))
        for k, s in enumerate(starts):
            if not missing[k]:
                rms[k] = np.std(filt["Z"][int(s):int(s) + nwin])
    if keep.sum() > 5:
        med = np.median(rms[keep])
        mad = np.median(np.abs(rms[keep] - med)) * 1.4826 + 1e-12
        out = rms > med + 6 * mad
        for k in np.where(out & keep)[0]:
            keep[k] = False
            reason[k] = "振幅异常（离群）"

    sel = starts[keep]
    if len(sel) < 3:
        raise ValueError("有效窗口太少（<3）。请关闭反触发、放宽 STA/LTA 阈值或减小窗口长度。")

    nfft = 1 << int(np.ceil(np.log2(nwin)))
    f = np.fft.rfftfreq(nfft, 1 / sps)
    fmax = min(hp.fmax, sps * 0.45)
    centers = np.logspace(np.log10(hp.fmin), np.log10(fmax), hp.nfreq)
    W = ko_matrix(f, centers, hp.ko_b)
    taper = signal.windows.tukey(nwin, 0.1)

    def amplitudes(c):
        segs = _detrend_windows(raw[c], sel, nwin) * taper
        return np.abs(np.fft.rfft(segs, nfft, axis=1))

    amps = _map_components(amplitudes)
    spec = {c: _ko_apply(amps[c], W) for c in COMPONENTS}
    if hp.combine == "quadratic":
        H = np.sqrt((spec["N"] ** 2 + spec["E"] ** 2) / 2)
    elif hp.combine == "geometric":
        H = np.sqrt(spec["N"] * spec["E"])
    elif hp.combine == "N":
        H = spec["N"]
    else:
        H = spec["E"]
    z = spec["Z"]
    usable = np.isfinite(z) & (z > 0) & np.isfinite(H)
    hv = np.full(H.shape, np.nan, dtype=np.float64)
    hv[usable] = H[usable] / z[usable]
    if not np.isfinite(z).any() or not (np.isfinite(z) & (z > 0)).any():
        raise ValueError("垂直谱没有可用能量，或有效频带里没有有限的 H/V。不给出 f0、周期和厚度。")
    lhv = np.log(hv)
    if np.isfinite(lhv).all():
        mean_l = lhv.mean(axis=0)
        std_l = lhv.std(axis=0, ddof=1)
    else:
        mean_l = np.nanmean(lhv, axis=0)
        std_l = np.nanstd(lhv, axis=0, ddof=1)
    A = np.exp(mean_l)
    sA = np.exp(std_l)

    # 平坦、单调或没有显著局部峰时保留谱比，但不给共振频率和厚度。
    lo = int(np.searchsorted(centers, max(hp.fmin, 10.0 / hp.win)))
    lo = min(max(lo, 0), len(A))
    candidates, ipk = _peak_bands(A, lo)
    if ipk is None:
        return dict(
            freqs=centers, hv=hv, A=A, sA=sA, f0=None, A0=None, sigma_f=float("nan"),
            f0_win=np.full(len(hv), np.nan),
            crit_rel=[], crit_cl=[], n_rel=0, n_cl=0, reliable=False, clear=False,
            starts=starts / sps + i0 / sps, keep=keep, reasons=reason, win=hp.win, nwin=int(len(sel)),
            spec={c: np.exp(np.log(np.maximum(spec[c], 1e-30)).mean(axis=0)) for c in COMPONENTS},
            thickness_vs=None, thickness_emp=None, vs=hp.vs,
            thickness_note="谱比没有可信局部峰，不估算厚度。",
            secondary=[], candidate_peaks=candidates,
        )
    f0 = float(centers[ipk])
    A0 = float(A[ipk])
    f0_win = np.full(len(hv), np.nan)
    for i, h in enumerate(hv):
        win_pk = _resonance_index(h, lo)
        if win_pk is not None:
            f0_win[i] = centers[win_pk]
    finite_f = f0_win[np.isfinite(f0_win)]
    sigma_f = float(np.std(finite_f, ddof=1)) if finite_f.size > 1 else float("nan")

    # SESAME 判据
    nw = len(sel)
    eps, theta = sesame_thresholds(f0)
    band = (centers >= 0.5 * f0) & (centers <= 2 * f0)
    sa_lim = 2.0 if f0 > 0.5 else 3.0
    if band_covers(centers, 0.5 * f0, 2 * f0) and band.any() and np.isfinite(sA[band]).any():
        sa_ok, sa_note = bool(np.all(sA[band] < sa_lim)), f"max σA = {np.nanmax(sA[band]):.2f}"
    else:
        sa_ok, sa_note = None, "频带未覆盖 0.5f0~2f0，无法评价"
    crit_rel = [
        ("f0 > 10 / 窗长", f0 > 10.0 / hp.win, f"{f0:.3f} > {10 / hp.win:.3f}"),
        ("有效循环数 nc = 窗长·窗数·f0 > 200", hp.win * nw * f0 > 200, f"nc = {hp.win * nw * f0:.0f}"),
        (f"0.5f0~2f0 内 σA(f) < {sa_lim:g}", sa_ok, sa_note),
    ]
    m_lo = (centers >= f0 / 4) & (centers < f0)
    m_hi = (centers > f0) & (centers <= 4 * f0)
    if band_covers(centers, f0 / 4.0, f0) and np.isfinite(A[m_lo]).any():
        low_ok, low_note = bool(np.any(A[m_lo] < A0 / 2)), ""
    else:
        low_ok, low_note = None, "频带未覆盖到 f0/4，无法评价"
    if band_covers(centers, f0, 4 * f0) and np.isfinite(A[m_hi]).any():
        high_ok, high_note = bool(np.any(A[m_hi] < A0 / 2)), ""
    else:
        high_ok, high_note = None, "频带未覆盖到 4f0，无法评价"
    up = A * sA
    dn = A / sA
    ipk_up = int(np.argmax(np.where(centers >= centers[lo], up, 0)))
    ipk_dn = int(np.argmax(np.where(centers >= centers[lo], dn, 0)))
    crit_cl = [
        ("f0/4~f0 存在 A(f) < A0/2", low_ok, low_note),
        ("f0~4f0 存在 A(f) < A0/2", high_ok, high_note),
        ("峰值幅度 A0 > 2", A0 > 2, f"A0 = {A0:.2f}"),
        ("A±σ 曲线峰值位于 f0±5%", abs(centers[ipk_up] - f0) <= 0.05 * f0 and abs(centers[ipk_dn] - f0) <= 0.05 * f0,
         f"{centers[ipk_dn]:.2f}/{centers[ipk_up]:.2f} Hz"),
        (f"σf < ε(f0) = {eps:.3f}", sigma_f < eps, f"σf = {sigma_f:.3f}"),
        (f"σA(f0) < θ(f0) = {theta:g}", sA[ipk] < theta, f"σA(f0) = {sA[ipk]:.2f}"),
    ]
    def _flag(ok):
        return None if ok is None else bool(ok)

    crit_rel = [(a, _flag(b), c) for a, b, c in crit_rel]
    crit_cl = [(a, _flag(b), c) for a, b, c in crit_cl]
    n_rel = sum(1 for c in crit_rel if c[1] is True)
    n_cl = sum(1 for c in crit_cl if c[1] is True)
    reliable = bool(crit_rel) and all(ok is True for _name, ok, _val in crit_rel)
    clear = n_cl >= 5
    sec = [(centers[c["index"]], c["value"]) for c in candidates
           if c["index"] != ipk and c["credible"] and c["value"] > 1.5]
    thick, thick_note = _scenario_thickness(hp.vs, f0, centers)

    return dict(
        freqs=centers, hv=hv, A=A, sA=sA, f0=float(f0), A0=float(A0), sigma_f=sigma_f, f0_win=f0_win,
        crit_rel=crit_rel, crit_cl=crit_cl, n_rel=n_rel, n_cl=n_cl, reliable=reliable, clear=clear,
        starts=starts / sps + i0 / sps, keep=keep, reasons=reason, win=hp.win, nwin=nw,
        spec={c: np.exp(np.log(np.maximum(spec[c], 1e-30)).mean(axis=0)) for c in COMPONENTS},
        thickness_vs=thick, thickness_emp=None, vs=hp.vs,
        thickness_note=thick_note,
        secondary=sec, candidate_peaks=candidates,
    )


# ----------------------------------------------------------------------------
# 自动结论
# ----------------------------------------------------------------------------
def summarize(ds, q, hv=None, ev=None, params=None):
    lines = []
    span = (f"{ds.duration / 86400:.1f} 天" if ds.duration >= 36 * 3600
            else f"{ds.duration / 60:.1f} 分钟")
    lines.append(f"台站 {ds.network}.{ds.station}，时钟跨度 {span}，采样率 {ds.sps:g} Hz。")
    if getattr(ds, "time_correction", None):
        lines.append(f"当前为人工整体时间偏移副本：{ds.time_correction['offset_seconds']:g} s；原始文件未修改。")
    if getattr(ds, "processing_note", None):
        lines.append(str(ds.processing_note))
    if params is not None and getattr(params, "response_path", ""):
        lines.append(f"物理量使用外部仪器响应：{params.response_path}；未重复除说明书灵敏度。")
    valid = _finite_seconds(ds.data.get("Z"), ds.sps)
    lines.append(f"Z 分量实际有效记录约 {valid / 60.0:.2f} 分钟。时钟跨度不是有效时长。")
    i0, i1 = focus_range(ds)
    if i1 - i0 < ds.npts:
        lines.append(f"当前分析时长 {(i1 - i0) / ds.sps / 60.0:.2f} 分钟，和整段时钟跨度不是同一件事。")
    npts = int(ds.npts)
    edge = [g for g in ds.gaps if g.get("i0") == 0 or g.get("i1") == npts]
    inner = [g for g in ds.gaps if g not in edge]
    if inner:
        lines.append(
            f"⚠ 有 {len(inner)} 处记录中间的未采集间隔。这些间隔没有插值，也没有填成零，不能当作真实波形。"
            "上面的时长是首尾时钟跨度，不是连续观测时长。"
        )
    if edge:
        lines.append(
            f"三分量起止不完全相同，有 {len(edge)} 处只在分量边缘的空白。"
            "较长分量的样点已经保留，没有裁成一样长。"
        )
    sessions = getattr(ds, "sessions", None) or []
    if len(sessions) > 1:
        i0, i1 = focus_range(ds)
        lines.append(
            f"记录分成 {len(sessions)} 段观测。频谱、时频、事件和 H/V 当前使用其中一段"
            f"（相对 {i0 / ds.sps:.0f} 秒至 {i1 / ds.sps:.0f} 秒），不会把试测和正式观测混在一次结果里。"
        )
    elif not inner and not edge:
        lines.append("✔ 数据连续，无断点。")
    elif not inner:
        lines.append("✔ 各分量自身连续，没有中间停机。")
    clip = {c: q[c]["clip"] for c in COMPONENTS if q[c]["clip"] > 0}
    if clip:
        s = "、".join(f"{c}({n}点)" for c, n in clip.items())
        lines.append(f"⚠ 发现削波饱和：{s}。重复样点检测不是说明书确认的 ADC 量程；"
                     f"长记录里另外用到的 ±{ADC_FULL_SCALE:g} 只是观测到的饱和计数。")
    else:
        lines.append("✔ 未发现削波饱和。")
    lines.append(f"背景噪声（0.5~40 Hz 中位绝对振幅，不是 RMS，也不是 Peterson 噪声等级）："
                 f"Z={q['Z']['noise_um']:.3f}、N={q['N']['noise_um']:.3f}、"
                 f"E={q['E']['noise_um']:.3f} μm/s。")
    if ds.log and ds.log.status:
        s = ds.log.status[-1]
        b = s.get("battery")
        if b is not None:
            lines.append(f"仪器电池电压 {b:.2f} V（正常范围 3.6~4.2 V）" + ("，电量正常。" if b >= 3.6 else "，⚠ 电量偏低！"))
    if hv:
        f0v = hv.get("f0")
        if f0v is None or not np.isfinite(f0v):
            lines.append("H/V 谱比已经算出。曲线平坦、单调或没有可信局部峰，不给出共振频率和厚度。谱比曲线保留。")
            hv = None
    if hv:
        rel = "可靠" if hv["reliable"] else "不完全可靠"
        cl = "清晰" if hv["clear"] else "不够清晰"
        lines.append(f"H/V 谱比：卓越频率 f0 = {hv['f0']:.2f} Hz（卓越周期 {1 / hv['f0']:.2f} s），峰值 A0 = {hv['A0']:.2f}；"
                     f"有效窗口 {hv['nwin']} 个。SESAME 判据：曲线{rel}（{hv['n_rel']}/3），峰值{cl}（{hv['n_cl']}/6）。"
                     "条数本身不能单独当成已经确认的地层共振频率。")
        failed = [name for name, ok, _val in list(hv["crit_rel"]) + list(hv["crit_cl"]) if ok is False]
        unknown = [name for name, ok, _val in list(hv["crit_rel"]) + list(hv["crit_cl"]) if ok is None]
        if unknown:
            lines.append("无法评价的 SESAME 项不算通过：" + "；".join(unknown) + "。")
        if failed:
            lines.append("未通过的 SESAME 项：" + "；".join(failed) + "。")
        lines.append("A0 是微动 H/V 的峰值幅度，不能直接当成地震地面运动的放大倍数。")
        tv = hv.get("thickness_vs")
        if tv is not None and np.isfinite(tv) and hv.get("reliable") and hv.get("clear"):
            lines.append(
                f"在假设 Vs = {hv['vs']:.0f} m/s、且频带盖住判据范围时，四分之一波长情景估算约 {tv:.1f} m。"
                "这不是实测厚度。"
            )
        else:
            lines.append(hv.get("thickness_note") or "不把覆盖层厚度写成结果。")
    if ev is not None:
        n = len(ev["events"])
        if ev.get("kind") == "ml":
            model = ev.get("model", "SeisBench")
            npick = sum(p.get("phase") == "P" for p in ev.get("picks", []))
            ns = sum(p.get("phase") == "S" for p in ev.get("picks", []))
            all_items = list(ev.get("events", [])) + list(ev.get("picks", []))
            accepted = sum(item.get("status") == "accepted" for item in all_items)
            rejected = sum(item.get("status") == "rejected" for item in all_items)
            lines.append(
                f"{model} 给出 {n} 个事件候选、{npick} 个 P 到时和 {ns} 个 S 到时；"
                f"人工已接受 {accepted} 条、拒绝 {rejected} 条。"
                "表格中的置信度是模型概率，不是波形振幅；未审核结果不是确认的天然地震。"
            )
        elif n:
            mx = max(ev["events"], key=lambda e: e["peak"])
            comp = mx.get("component") or "检测分量"
            accepted = sum(e.get("status") == "accepted" for e in ev["events"])
            rejected = sum(e.get("status") == "rejected" for e in ev["events"])
            lines.append(f"STA/LTA 共检测到 {n} 个候选（接受 {accepted}、拒绝 {rejected}），最大候选位于 {fmt_time(ds.start + mx['peak_t'])}，"
                         f"{comp} 分量峰值 {mx['peak']:.2f} {'μm/s' if params and params.unit != 'counts' else 'counts'}。"
                         "未审核之前只称为候选，不是已经确认的天然地震。")
        else:
            lines.append("STA/LTA 未检测到明显瞬态事件。")
    return lines


def fmt_time(t, beijing=True):
    from obspy import UTCDateTime

    t = UTCDateTime(t)
    if beijing:
        return (t + 8 * 3600).strftime("%Y-%m-%d %H:%M:%S") + " (北京)"
    return t.strftime("%Y-%m-%d %H:%M:%S") + " UTC"


def _finite_seconds(x, sps):
    if x is None:
        return 0.0
    n = len(x)
    if n == 0:
        return 0.0
    if n <= 2_000_000:
        return float(np.isfinite(np.asarray(x)).sum()) / float(sps)
    count = 0
    step = 1_000_000
    for i in range(0, n, step):
        count += int(np.isfinite(np.asarray(x[i:i + step])).sum())
    return float(count) / float(sps)


def export_sac(ds, folder, mode="segments", i0=None, i1=None):
    """按真实连续段写 SAC。不跨缺口，不给缺失分量补零，不填未知坐标。"""
    from obspy import Trace, UTCDateTime
    os.makedirs(folder, exist_ok=True)
    out = []
    n = int(ds.npts)
    if mode == "focus":
        a0, a1 = focus_range(ds)
        i0 = a0 if i0 is None else i0
        i1 = a1 if i1 is None else i1
    if i0 is None:
        i0 = 0
    if i1 is None:
        i1 = n
    i0 = max(0, int(i0))
    i1 = min(n, int(i1))
    origin = UTCDateTime(ds.start) + i0 / float(ds.sps)
    for c in COMPONENTS:
        raw = np.asarray(ds.data[c][i0:i1], dtype=float)
        runs = _finite_runs(raw)
        if not runs:
            continue
        pieces = []
        for a, b in runs:
            if mode == "hour":
                pieces.extend(_clock_slices(origin, a, b, ds.sps, 3600.0))
            elif mode == "day":
                pieces.extend(_clock_slices(origin, a, b, ds.sps, 86400.0))
            else:
                pieces.append((a, b))
        multi = len(pieces) > 1
        for k, (a, b) in enumerate(pieces):
            if b - a < 2:
                continue
            seg = raw[a:b]
            tr = Trace(np.asarray(seg, dtype=np.float32))
            tr.stats.network = ds.network or ""
            tr.stats.station = ds.station or ""
            tr.stats.location = ds.location or ""
            tr.stats.channel = ds.channels.get(c, "BH" + c)
            tr.stats.sampling_rate = float(ds.sps)
            tr.stats.starttime = origin + a / float(ds.sps)
            sac = {}
            if ds.log is not None and ds.log.lat is not None and ds.log.lon is not None:
                sac["stla"] = float(ds.log.lat)
                sac["stlo"] = float(ds.log.lon)
                if ds.log.alt is not None:
                    sac["stel"] = float(ds.log.alt)
            if sac:
                tr.stats.sac = sac
            stamp = tr.stats.starttime.strftime("%Y%m%d%H%M%S")
            suffix = f".{k}" if multi else ""
            name = f"{ds.network}.{ds.station}.{stamp}.{c}{suffix}.SAC"
            path = os.path.join(folder, name)
            tr.write(path, format="SAC")
            out.append(path)
    if not out:
        raise ValueError("选中的时间里没有可导出的连续段。")
    return out


def _clock_slices(origin, a, b, sps, step):
    """把一段连续样点按整小时或整天切开，不把两段缺口两侧拼回去。"""
    t_a = float(origin) + a / float(sps)
    t_b = float(origin) + b / float(sps)
    cuts = [a]
    edge = (int(t_a // step) + 1) * step
    while edge < t_b:
        cuts.append(a + int(round((edge - t_a) * sps)))
        edge += step
    cuts.append(b)
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] - cuts[i] >= 2]
