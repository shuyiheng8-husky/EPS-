"""两个月量级的记录：分段读写，避免把整段放进内存。

短记录不走这里。100 Hz 下大约 5e6 个点（14 小时）以上才启用。
"""
import os
import shutil
import tempfile

import numpy as np

LONG_N = 5_000_000
_SIZE_GATE = 32 * 1024 * 1024


class SampleTime:
    """不分配整条时间轴。t[i] = i / sps，和 np.arange(n) / sps 相同。"""

    def __init__(self, n, sps):
        self.n = int(n)
        self.sps = float(sps)
        self.dt = 1.0 / self.sps

    def __len__(self):
        return self.n

    def __getitem__(self, item):
        if isinstance(item, slice):
            start, stop, step = item.indices(self.n)
            return np.arange(start, stop, step, dtype=np.float64) * self.dt
        item = int(item)
        if item < 0:
            item += self.n
        return float(item) * self.dt

    def locate(self, value, side="left"):
        x = float(value) * self.sps
        if side == "right":
            i = int(np.floor(x + 1e-9)) + 1
        else:
            i = int(np.ceil(x - 1e-9))
        return max(0, min(self.n, i))


class Series:
    """内存映射的一条分量，另附一份峰谷包络，供缩小到整段时绘制。"""

    is_series = True

    def __init__(self, data, envelope=None):
        self.data = data
        self.envelope = envelope

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        return self.data[item]


def _data_files(paths):
    from . import core
    files = []
    for p in core.collect_paths(paths):
        name = os.path.basename(p).upper()
        ext = os.path.splitext(name)[1]
        if ext == ".LOG" or ext in core.SKIP_EXT or not os.path.isfile(p):
            continue
        if os.path.getsize(p) < 512:
            continue
        files.append(p)
    return files


def try_load(paths):
    """文件总大小不大时返回 None，调用方仍走原来的读取。"""
    from . import archive
    files = _data_files(paths)
    if sum(os.path.getsize(p) for p in files) < _SIZE_GATE and len(files) < 40:
        return None
    try:
        archive.sync(files)
        meta = archive.summarize(files)
    except Exception:
        meta = None
    if meta is None:
        meta = _scan(files)
    if meta is None or meta["n"] <= LONG_N:
        return None
    return _load(paths, files, meta)


def _scan(files):
    from obspy import read
    groups = {}
    for p in files:
        try:
            st = read(p, headonly=True)
        except Exception:
            try:
                st = read(p, headonly=True, format="MSEED")
            except Exception:
                continue
        for tr in st:
            key = (
                tr.stats.network or "",
                tr.stats.station or "",
                tr.stats.location or "",
                float(tr.stats.sampling_rate),
            )
            g = groups.setdefault(key, {})
            ch = tr.stats.channel or ""
            g[ch] = g.get(ch, 0) + int(tr.stats.npts)
    return _catalog_meta(groups)


def _catalog_meta(groups):
    if not groups:
        return None
    catalog = []
    for (net, sta, loc, sps), counts in groups.items():
        n = max(counts.values()) if counts else 0
        catalog.append(dict(
            network=net, station=sta, location=loc, sps=float(sps),
            n=int(n), channels=sorted(counts), days=1,
        ))
    primary = max(catalog, key=lambda e: e["n"])
    out = dict(primary)
    out["catalog"] = catalog
    return out


def _tmpdir():
    root = os.path.join(tempfile.gettempdir(), "EPS数据分析")
    os.makedirs(root, exist_ok=True)
    return tempfile.mkdtemp(prefix="rec_", dir=root)


def _memmap(path, n, fill=True, dtype=np.float64):
    """原始计数用 float64，int32 范围内的整数不会被舍入，缺测仍可写成 NaN。处理结果要显式传入 float32。"""
    mm = np.memmap(path, dtype=np.dtype(dtype), mode="w+", shape=(int(n),))
    if fill:
        zeros = np.zeros(1_048_576, dtype=mm.dtype)
        for i in range(0, int(n), len(zeros)):
            j = min(int(n), i + len(zeros))
            mm[i:j] = zeros[:j - i]
        mm.flush()
    return mm


def _same_id(tr, sta, sps, network, location):
    if tr.stats.station != sta or abs(float(tr.stats.sampling_rate) - float(sps)) > 1e-6:
        return False
    if network is not None and (tr.stats.network or "") != network:
        return False
    if location is not None and (tr.stats.location or "") != location:
        return False
    return True


def _headers(files, sta, sps, network=None, location=None):
    from obspy import read
    from . import core
    rows = []
    found_net = found_loc = ""
    for p in files:
        try:
            st = read(p, headonly=True)
        except Exception:
            try:
                st = read(p, headonly=True, format="MSEED")
            except Exception:
                continue
        for tr in st:
            if not _same_id(tr, sta, sps, network, location):
                continue
            c = core._comp_of(tr.stats.channel)
            if c not in core.COMPONENTS:
                continue
            found_net = found_net or tr.stats.network
            found_loc = found_loc or tr.stats.location
            rows.append((p, c, tr.stats.starttime, int(tr.stats.npts), tr.stats.channel))
    return rows, found_net, found_loc


def _remember_record(tr, samples):
    """原始段按完整通道保存。有文件时只记索引，不复制整段波形。"""
    recs = getattr(_place_trace, "records", None)
    if recs is None:
        recs = []
        _place_trace.records = recs
    channel = str(getattr(tr.stats, "channel", "") or "")
    start = tr.stats.starttime
    try:
        start_key = float(start)
    except (TypeError, ValueError):
        start_key = str(start)
    values = np.array(samples, copy=True)
    source = str(getattr(tr.stats, "filename", "") or "")
    for old in recs:
        if (old["channel"] == channel and old["station"] == str(tr.stats.station or "")
                and old["network"] == str(tr.stats.network or "")
                and old["location"] == str(tr.stats.location or "")
                and old["start_key"] == start_key and old["npts"] == int(values.size)
                and ((old["data"] is not None and np.array_equal(old["data"], values))
                     or (old["data"] is None and source and old.get("source") == source))):
            return old
    rec = dict(
        network=str(tr.stats.network or ""),
        station=str(tr.stats.station or ""),
        location=str(tr.stats.location or ""),
        channel=channel,
        start=start,
        start_key=start_key,
        sps=float(tr.stats.sampling_rate),
        npts=int(values.size),
        source=source,
        data=None if source else values,
    )
    recs.append(rec)
    return rec


def _values_differ(old, new):
    """逐点精确比较。不使用固定容差。"""
    old = np.asarray(old)
    new = np.asarray(new)
    if old.shape != new.shape:
        return np.ones(np.broadcast(old, new).shape, dtype=bool)
    if old.dtype.kind == "f" or new.dtype.kind == "f":
        old_f = np.asarray(old, dtype=np.float64)
        new_f = np.asarray(new, dtype=np.float64)
        both_missing = ~np.isfinite(old_f) & ~np.isfinite(new_f)
        return (old_f != new_f) & ~both_missing
    return np.asarray(old != new)


def _place_trace(tr, data, covered, sta, sps, t0, n, network=None, location=None):
    from . import core
    if not _same_id(tr, sta, sps, network, location):
        return False
    c = core._comp_of(tr.stats.channel)
    if c not in data:
        return False
    delta = float(tr.stats.starttime) - float(t0)
    i0 = int(round(delta * float(sps)))
    phase_ms = (delta - i0 / float(sps)) * 1000.0
    if abs(phase_ms) > 0.5:
        note = f"{c} 分量有一段原始起始时刻和统一格点相差 {phase_ms:.1f} ms，显示网格取了最近样点，原始时刻仍保留在记录里。"
        notes = getattr(_place_trace, "notes", None)
        if notes is None:
            notes = []
            _place_trace.notes = notes
        if note not in notes:
            notes.append(note)
    channel = str(getattr(tr.stats, "channel", "") or "")
    samples = np.asarray(tr.data)
    _remember_record(tr, samples)
    i1 = i0 + len(samples)
    a = max(0, i0)
    b = min(n, i1)
    if b <= a:
        return False
    piece = samples[a - i0:b - i0]
    owned = []
    foreign = False
    for prev in covered.get(c, []):
        pa, pb = int(prev[0]), int(prev[1])
        if b <= pa or a >= pb:
            continue
        pch = prev[2] if len(prev) > 2 else ""
        if pch and pch != channel:
            foreign = True
        else:
            owned.append((max(a, pa), min(b, pb)))
    if foreign:
        conflicts = getattr(_place_trace, "conflicts", None)
        if conflicts is None:
            conflicts = []
            _place_trace.conflicts = conflicts
        conflicts.append(dict(component=c, channel=channel, other="另一通道", i0=a, i1=b,
                              kept=None, rejected=None))
        return False
    saved = [(lo, hi, np.array(data[c][lo:hi], copy=True)) for lo, hi in owned]
    data[c][a:b] = piece
    for lo, hi, old in saved:
        new = np.asarray(piece[lo - a:hi - a])
        differ = _values_differ(old, new)
        data[c][lo:hi] = old
        if np.any(differ):
            conflicts = getattr(_place_trace, "conflicts", None)
            if conflicts is None:
                conflicts = []
                _place_trace.conflicts = conflicts
            at = np.flatnonzero(differ)
            conflicts.append(dict(
                component=c, channel=channel, other=channel,
                i0=int(lo + at[0]), i1=int(lo + at[-1] + 1),
                kept=np.asarray(old)[at[0]], rejected=np.asarray(new)[at[0]],
            ))
    covered[c].append((a, b, channel))
    return True


def _mseed_reclen(path):
    try:
        from obspy.io.mseed.util import get_record_information
        info = get_record_information(path)
        reclen = int(info["record_length"])
    except Exception:
        return 0
    if reclen < 128 or os.path.getsize(path) % reclen != 0:
        return 0
    return reclen


def _ingest_file(path, data, covered, sta, sps, t0, n, stream_above=48 * 1024 * 1024,
                 network=None, location=None):
    """大文件按记录分批解压，避免一次把两个月的采样放进内存。"""
    import io
    from obspy import read

    def consume(st):
        wrote = False
        for tr in st:
            wrote = _place_trace(tr, data, covered, sta, sps, t0, n, network, location) or wrote
        return wrote

    def whole():
        try:
            st = read(path)
        except Exception:
            st = read(path, format="MSEED")
        ok = consume(st)
        del st
        return ok

    if os.path.getsize(path) < stream_above:
        return whole()
    reclen = _mseed_reclen(path)
    if not reclen:
        return whole()
    wrote = False
    batch = reclen * 128
    with open(path, "rb") as f:
        while True:
            blob = f.read(batch)
            if not blob:
                break
            use = len(blob) - (len(blob) % reclen)
            if use <= 0:
                break
            st = read(io.BytesIO(blob[:use]), format="MSEED")
            wrote = consume(st) or wrote
            del st
            if len(blob) < batch:
                break
    return wrote


def _load(paths, files, meta):
    from . import core

    logs = []
    lst = []
    errors = []
    used = []
    _place_trace.conflicts = []
    _place_trace.notes = []
    _place_trace.records = []
    sta = meta["station"]
    sps = meta["sps"]
    net = meta["network"] if "network" in meta else None
    loc = meta["location"] if "location" in meta else None
    for p in core.collect_paths(paths):
        name = os.path.basename(p).upper()
        ext = os.path.splitext(name)[1]
        if ext == ".LOG":
            try:
                logs.append((name, core.parse_log(p)))
            except Exception as exc:
                errors.append(f"{name}: 日志解析失败 {exc}")
        elif name == "DATAFILE.LST":
            lst = core.parse_datafile_lst(p)
    catalog = list(meta.get("catalog") or [])
    log = None
    if len(logs) == 1 and len(catalog) <= 1:
        log = logs[0][1]
    elif logs:
        names = "、".join(name for name, _info in logs)
        errors.append(f"日志没有自动套用（{names}）。多台仪器或无法确定归属时，要由使用者指定。")
    from . import archive
    rows, network, location = archive.rows(files, sta, sps, net, loc)
    if not rows:
        rows, network, location = _headers(files, sta, sps, net, loc)
    present = {c for _p, c, _t, _n, _ch in rows}
    if not present:
        raise ValueError("数据中没有识别到 Z/N/E 分量。")
    starts = {c: min(t for _p, cc, t, _n, _ch in rows if cc == c) for c in present}
    ends = {c: max(t + n / sps for _p, cc, t, n, _ch in rows if cc == c) for c in present}
    # 并集：某一分量多出来的边缘样点留在数组里，其它分量对应位置为空。
    t0 = min(starts.values())
    t1 = max(ends.values())
    # ends 已经是右端不含的时刻，不能再加一个样点。
    n = int(round((t1 - t0) * sps))
    if n <= LONG_N:
        return None
    tmp = _tmpdir()
    from . import archive
    archive.ensure_space(tmp, int(n) * 8 * 3)
    data = {}
    chans = {}
    gaps = []
    covered = {c: [] for c in core.COMPONENTS}
    for c in core.COMPONENTS:
        mm = _memmap(os.path.join(tmp, f"raw_{c}.dat"), n, fill=True)
        if c not in present:
            mm[:] = np.nan
            errors.append(f"缺少 {c} 分量，这一道没有采集，没有用 0 填充")
        data[c] = mm
    seen = []
    for p, c, _start, _npts, ch in rows:
        chans[c] = ch
        if p not in seen:
            seen.append(p)
    from . import archive
    for i, p in enumerate(seen):
        archive.report(f"正在读取 {i + 1}/{len(seen)}：{os.path.basename(p)}")
        if _ingest_file(p, data, covered, sta, sps, t0, n, network=net, location=loc):
            used.append(p)
    for c in core.COMPONENTS:
        data[c].flush()
        if c in present and not covered[c]:
            errors.append(f"{c} 只有文件头，没有解出样点。缺测保持为空，没有用 0 填充。")
        _fill_gaps(data[c], covered[c], c, t0, sps, gaps)
    days = n / sps / 86400.0
    gb = n * 8 * 3 / (1024 ** 3)
    ndays = meta.get("days") or max(1, int(round(days)))
    errors.append(
        f"记录约 {days:.1f} 天，索引到 {ndays} 个日期。原始文件只读，没有改动。"
        f"处理结果放在本机缓存，工作文件大约 {gb:.1f} GB。"
    )
    if gaps:
        errors.append(f"有 {len(gaps)} 处未采集间隔，没有用插值或零值冒充成记录。")
    for note in getattr(_place_trace, "notes", []) or []:
        errors.append(note)
    for item in getattr(_place_trace, "conflicts", []) or []:
        kept = item.get("kept")
        rejected = item.get("rejected")
        detail = ""
        if kept is not None and rejected is not None:
            detail = f"保留 {kept}，冲突值 {rejected}。"
        errors.append(
            f"{item['component']} 分量 {item['channel']} 与已有的 {item['other'] or '同通道记录'} "
            f"在样点 {item['i0']}–{item['i1']} 重叠。{detail}两份原始记录都还在。"
        )
    raw_segments = list(getattr(_place_trace, "records", []) or [])
    _place_trace.notes = []
    _place_trace.conflicts = []
    _place_trace.records = []
    segments = [
        dict(network=network or "", station=sta, location=location or "",
             channel=ch, component=c, start=str(t), npts=int(npts), sps=float(sps))
        for _p, c, t, npts, ch in rows
    ]
    src = list(paths) if isinstance(paths, (list, tuple)) else [paths]
    ds = core.Dataset(
        files=used, data=data, sps=sps, start=t0, network=network, station=sta,
        location=location, channels=chans, gaps=gaps, log=log, file_list=lst,
        errors=errors, tmpdir=tmp, owned=list(data.values()),
        segments=segments, catalog=catalog, source_paths=src,
    )
    ds.raw_segments = raw_segments
    return core.attach_sessions(ds)


def open_station(paths, entry, catalog=None):
    """按台网、台站、位置和采样率载入一台。其它台站留在索引里，不一起解码。"""
    files = _data_files(paths)
    meta = dict(entry)
    meta["catalog"] = list(catalog or entry.get("catalog") or [])
    meta.setdefault("days", 1)
    ds = None
    if int(meta.get("n") or 0) > LONG_N:
        ds = _load(paths, files, meta)
    if ds is None:
        ds = _load_short_entry(paths, files, meta)
    ds.catalog = meta["catalog"]
    ds.source_paths = list(paths) if isinstance(paths, (list, tuple)) else [paths]
    return ds


def _load_short_entry(paths, files, meta):
    from obspy import Stream, read
    from . import core
    keep = Stream()
    for p in files:
        try:
            head = read(p, headonly=True)
        except Exception:
            try:
                head = read(p, headonly=True, format="MSEED")
            except Exception:
                continue
        if not any(_same_id(tr, meta["station"], meta["sps"], meta.get("network"), meta.get("location")) for tr in head):
            continue
        try:
            body = read(p)
        except Exception:
            body = read(p, format="MSEED")
        for tr in body:
            if _same_id(tr, meta["station"], meta["sps"], meta.get("network"), meta.get("location")):
                keep.append(tr)
    if len(keep) == 0:
        raise ValueError("这一台在索引里，但没有读到对应的波形。")
    return core._assemble_station(keep, files, None, [], [])


def _fill_gaps(mm, covered, comp, t0, sps, gaps):
    """未采集的样点保持为空。两小时以内的停机也不再画成直线。"""
    n = len(mm)
    spans = sorted((int(item[0]), int(item[1])) for item in covered)
    if not spans:
        if mm.dtype.kind == "f":
            mm[:] = np.nan
            mm.flush()
        return
    covered = spans
    merged = [list(covered[0])]
    for a, b in covered[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    holes = []
    if merged[0][0] > 0:
        holes.append((0, int(merged[0][0])))
    for (_a0, b0), (a1, _b1) in zip(merged, merged[1:]):
        if a1 > b0:
            holes.append((int(b0), int(a1)))
    if merged[-1][1] < n:
        holes.append((int(merged[-1][1]), n))
    from obspy import UTCDateTime
    origin = UTCDateTime(t0)
    for b0, a1 in holes:
        gap = a1 - b0
        if gap <= 0:
            continue
        mm[b0:a1] = np.nan
        gaps.append(dict(
            channel=comp,
            start=str(origin + b0 / sps)[:22],
            end=str(origin + a1 / sps)[:22],
            seconds=float(gap / sps),
            samples=int(gap),
            i0=int(b0),
            i1=int(a1),
        ))
    if hasattr(mm, "flush"):
        mm.flush()


def _linear_coef(x):
    """与 scipy.signal.detrend(type='linear') 同一套直线，分段累加。"""
    n = len(x)
    sum_y = 0.0
    sum_ty = 0.0
    step = 1_048_576
    for a in range(0, n, step):
        b = min(n, a + step)
        seg = np.asarray(x[a:b], dtype=np.float64)
        idx = np.arange(a + 1, b + 1, dtype=np.float64)
        if not np.isfinite(seg).all():
            return _linear_coef_finite(x)
        sum_y += float(seg.sum())
        sum_ty += float(np.dot(idx / n, seg))
    sum_t = (n + 1) / 2.0
    sum_t2 = (n + 1) * (2 * n + 1) / (6.0 * n)
    det = sum_t2 * n - sum_t * sum_t
    c0 = (n * sum_ty - sum_t * sum_y) / det
    c1 = (sum_t2 * sum_y - sum_t * sum_ty) / det
    return c0, c1, n


def _linear_coef_finite(x):
    """只对真正采到的样点拟合直线。空缺不参与，也不被补成数据。"""
    n = len(x)
    sum_y = 0.0
    sum_t = 0.0
    sum_t2 = 0.0
    sum_ty = 0.0
    count = 0
    step = 1_048_576
    for a in range(0, n, step):
        b = min(n, a + step)
        seg = np.asarray(x[a:b], dtype=np.float64)
        idx = np.arange(a + 1, b + 1, dtype=np.float64)
        ok = np.isfinite(seg)
        if not ok.all():
            if not ok.any():
                continue
            seg = seg[ok]
            idx = idx[ok]
        t = idx / n
        sum_y += float(seg.sum())
        sum_t += float(t.sum())
        sum_t2 += float(np.dot(t, t))
        sum_ty += float(np.dot(t, seg))
        count += len(seg)
    det = sum_t2 * count - sum_t * sum_t
    if count < 2 or det == 0.0:
        return 0.0, (sum_y / max(count, 1)), n
    c0 = (count * sum_ty - sum_t * sum_y) / det
    c1 = (sum_t2 * sum_y - sum_t * sum_ty) / det
    return c0, c1, n


def _trend_slice(x, a, b, c0, c1, n, detrend):
    seg = np.asarray(x[a:b], dtype=np.float64)
    if detrend:
        t = np.arange(a + 1, b + 1, dtype=np.float64) / n
        seg = seg - (c0 * t + c1)
    else:
        seg = seg - c1
    return seg


def _prepare_trend(x, detrend):
    if detrend:
        return _linear_coef(x)
    step = 1_048_576
    total = 0.0
    count = 0
    for a in range(0, len(x), step):
        seg = np.asarray(x[a:a + step], dtype=np.float64)
        if not np.isfinite(seg).all():
            seg = seg[np.isfinite(seg)]
        total += float(seg.sum()) if len(seg) else 0.0
        count += len(seg)
    return 0.0, total / max(count, 1), len(x)


def map_chunks(x, sps, params, scale, block=None, overlap=None, dest=None, ds=None, comp=None, start=None):
    """分段去响应并滤波，写出 float32 内存映射和峰谷包络。"""
    from . import archive, core
    n = len(x)
    if start is None and ds is not None:
        start = ds.start
    block = int(block or (1 << 22))
    overlap = int(overlap or max(int(180 * sps), block // 8))
    c0, c1, ntot = _prepare_trend(x, params.detrend)
    local = core.ProcParams(**{**params.__dict__, "detrend": False})
    if getattr(params, "ftype", "none") != "none":
        core._require_filter_band(sps, params.ftype, params.fmin, params.fmax)
    if dest:
        path = dest
        if os.path.exists(path):
            os.remove(path)
    else:
        fd, path = tempfile.mkstemp(suffix=".dat", dir=_mmap_dir(x))
        os.close(fd)
    out = _memmap(path, n, fill=False, dtype=np.float32)
    bucket = max(1, n // 200_000)
    nb = (n + bucket - 1) // bucket
    ymin = np.full(nb, np.inf, np.float32)
    ymax = np.full(nb, -np.inf, np.float32)
    pos = 0
    while pos < n:
        a = max(0, pos - (0 if pos == 0 else overlap))
        end = min(n, pos + block)
        b = min(n, end + (0 if end == n else overlap))
        raw = np.asarray(x[a:b], dtype=np.float64)
        if np.isfinite(raw).all():
            seg = _trend_slice(x, a, b, c0, c1, ntot, params.detrend)
            core.clear_physical_cache()
            y = core.to_physical(seg, sps, local, ds=ds, comp=comp,
                                 start=None if start is None else start + a / float(sps))
            y = core.apply_filter(y, sps, params.ftype, params.fmin, params.fmax, params.order, params.zerophase)
            y = np.asarray(y * scale, dtype=np.float32)
        else:
            y = np.full(b - a, np.nan, np.float64)
            for ra, rb in core._finite_runs(raw):
                if rb - ra < 8:
                    continue
                core.clear_physical_cache()
                try:
                    piece = core.to_physical(raw[ra:rb], sps, params, ds=ds, comp=comp,
                                             start=None if start is None else start + (a + ra) / float(sps))
                    piece = core.apply_filter(piece, sps, params.ftype, params.fmin, params.fmax, params.order, params.zerophase)
                except ValueError as exc:
                    if "太短" not in str(exc):
                        raise
                    continue
                y[ra:rb] = piece
            y = np.asarray(y * scale, dtype=np.float32)
        wa, wb = pos - a, end - a
        out[pos:end] = y[wa:wb]
        sl = y[wa:wb]
        for i0 in range(pos, end, bucket):
            i1 = min(end, i0 + bucket)
            part = sl[i0 - pos:i1 - pos]
            if not np.isfinite(part).any():
                continue
            if not np.isfinite(part).all():
                part = part[np.isfinite(part)]
            bi = i0 // bucket
            ymin[bi] = min(float(ymin[bi]), float(part.min()))
            ymax[bi] = max(float(ymax[bi]), float(part.max()))
        pos = end
        archive.report(f"正在分段处理 {min(100, int(100 * pos / n))}%")
    out.flush()
    core.clear_physical_cache()
    env = (bucket, np.where(np.isfinite(ymin), ymin, np.nan).astype(np.float32),
           np.where(np.isfinite(ymax), ymax, np.nan).astype(np.float32))
    return Series(out, env), path


def _mmap_dir(x):
    name = getattr(x, "filename", None)
    if name:
        return os.path.dirname(name)
    return tempfile.gettempdir()


def _release_processed(ds):
    """只删本次临时目录里的半成品。缓存目录里的结果留着，下次不用重算。"""
    raw_ids = {id(v) for v in ds.data.values()}
    root = os.path.abspath(getattr(ds, "tmpdir", "") or "")
    keep = []
    for arr in list(getattr(ds, "owned", []) or []):
        if id(arr) in raw_ids:
            keep.append(arr)
            continue
        name = getattr(arr, "filename", None)
        if isinstance(arr, np.memmap):
            try:
                arr.flush()
                arr._mmap.close()
            except Exception:
                pass
        if name and root and os.path.abspath(name).startswith(root + os.sep) and os.path.isfile(name):
            try:
                os.remove(name)
            except OSError:
                pass
    ds.owned = keep


def process(ds, params):
    """长记录按分量顺序算。三个分量一起算会把内存和磁盘占满。"""
    from . import archive, core
    cached = archive.load_processed(ds, params)
    if cached is not None:
        return cached
    folder, _hit = archive.begin_result(ds, params)
    _release_processed(ds)
    scale = core.UNITS[params.unit][2]
    out = {}
    for c in core.COMPONENTS:
        archive.report(f"正在处理 {c} 分量…")
        series, _path = map_chunks(
            ds.data[c], ds.sps, params, scale, dest=os.path.join(folder, f"{c}.dat"),
            ds=ds, comp=c)
        out[c] = series
    archive.finish_result(ds, params, out)
    return out


def _native():
    import ctypes
    from . import core
    lib = core._native()
    if lib is None or not hasattr(lib, "eps_rec_feed"):
        return None
    if getattr(lib, "_rec_ready", False):
        return lib

    class EpsRec(ctypes.Structure):
        _fields_ = [
            ("sta", ctypes.c_double),
            ("lta", ctypes.c_double),
            ("nfed", ctypes.c_int64),
            ("run_nfed", ctypes.c_int64),
            ("open", ctypes.c_int),
            ("on_sample", ctypes.c_int64),
            ("open_peak", ctypes.c_double),
        ]

    lib._EpsRec = EpsRec
    lib.eps_rec_init.argtypes = [ctypes.POINTER(EpsRec)]
    lib.eps_rec_init.restype = None
    lib.eps_rec_feed.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(EpsRec),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int]
    lib.eps_rec_feed.restype = None
    lib._rec_ready = True
    return lib


def quality(ds, params):
    """分段累加均方和峰值。中位噪声用抽稀样本，避免再存一整条。"""
    from . import archive, core
    cached = archive.load_quality(ds, params)
    if cached is not None:
        archive.report("正在读取已有的质量统计…")
        return cached
    rows = {}
    scale = 1e6 if params.unit != "counts" else 1.0
    local_unit = "vel" if params.unit != "counts" else "counts"
    for c in core.COMPONENTS:
        raw = ds.data[c]
        c0, c1, ntot = _prepare_trend(raw, params.detrend)
        local = core.ProcParams(**{**params.__dict__, "detrend": False})
        step = 1 << 20
        overlap = int(120 * ds.sps)
        sum_sq = 0.0
        count = 0
        peak = 0.0
        peak_i = 0
        sample = []
        short_runs = 0
        offset_sum = 0.0
        seen = 0
        raw_min = np.inf
        raw_max = -np.inf
        clip_n = 0
        pos = 0
        n = len(raw)
        stride = max(50, n // 200_000)
        while pos < n:
            a = max(0, pos - (0 if pos == 0 else overlap))
            end = min(n, pos + step)
            b = min(n, end + (0 if end == n else overlap))
            raw_seg = np.asarray(raw[pos:end], dtype=np.float64)
            if not np.isfinite(raw_seg).all():
                ok = np.isfinite(raw_seg)
                if ok.any():
                    finite = raw_seg[ok]
                    offset_sum += float(finite.sum())
                    seen += int(ok.sum())
                    raw_min = min(raw_min, float(finite.min()))
                    raw_max = max(raw_max, float(finite.max()))
                    if max(abs(float(finite.min())), abs(float(finite.max()))) > 0.9 * core.ADC_FULL_SCALE:
                        clip_n += int(core.clip_mask(finite).sum())
                wide = np.asarray(raw[a:b], dtype=np.float64)
                for ra, rb in core._finite_runs(wide):
                    if rb - ra < 8:
                        continue
                    core.clear_physical_cache()
                    try:
                        y = core.to_physical(wide[ra:rb], ds.sps, params, unit=local_unit,
                                             ds=ds, comp=c, start=ds.start + (a + ra) / float(ds.sps))
                        y = core.apply_filter(y, ds.sps, "bandpass", 0.5, min(40, ds.sps * 0.45))
                    except ValueError as exc:
                        if "太短" not in str(exc):
                            raise
                        short_runs += 1
                        continue
                    lo = max(ra, pos - a)
                    hi = min(rb, end - a)
                    if hi <= lo:
                        continue
                    part = y[lo - ra:hi - ra]
                    sum_sq += float(np.dot(part, part))
                    count += len(part)
                    ip = int(np.argmax(np.abs(part)))
                    av = float(abs(part[ip]))
                    if av > peak:
                        peak = av
                        peak_i = pos + (lo - (pos - a)) + ip
                    sample.append(part[::stride].copy())
                pos = end
                continue
            offset_sum += float(raw_seg.sum())
            seen += len(raw_seg)
            lo = float(raw_seg.min())
            hi = float(raw_seg.max())
            raw_min = min(raw_min, lo)
            raw_max = max(raw_max, hi)
            if max(abs(lo), abs(hi)) > 0.9 * core.ADC_FULL_SCALE:
                clip_n += int(core.clip_mask(raw_seg).sum())
            seg = _trend_slice(raw, a, b, c0, c1, ntot, params.detrend)
            core.clear_physical_cache()
            try:
                y = core.to_physical(seg, ds.sps, local, unit=local_unit,
                                     ds=ds, comp=c, start=ds.start + a / float(ds.sps))
                y = core.apply_filter(y, ds.sps, "bandpass", 0.5, min(40, ds.sps * 0.45))
            except ValueError as exc:
                if "太短" not in str(exc):
                    raise
                short_runs += 1
                pos = end
                continue
            part = y[pos - a:end - a]
            sum_sq += float(np.dot(part, part))
            count += len(part)
            ip = int(np.argmax(np.abs(part)))
            av = float(abs(part[ip]))
            if av > peak:
                peak = av
                peak_i = pos + ip
            sample.append(part[::stride].copy())
            pos = end
        core.clear_physical_cache()
        unit_name = "counts" if params.unit == "counts" else "μm/s"
        if count == 0:
            rms_um = pgv_um = noise_um = pgv_t = float("nan")
        else:
            drawn = np.concatenate(sample)
            rms_um = float(np.sqrt(sum_sq / count)) * scale
            pgv_um = peak * scale
            pgv_t = float(peak_i / ds.sps)
            noise_um = float(np.sqrt(np.median(drawn ** 2))) * scale
        if seen == 0:
            offset = raw_min_v = raw_max_v = float("nan")
        else:
            offset = float(offset_sum / seen)
            raw_min_v = float(raw_min)
            raw_max_v = float(raw_max)
        rows[c] = dict(
            offset=offset,
            raw_min=raw_min_v,
            raw_max=raw_max_v,
            clip=int(clip_n),
            rms_um=rms_um,
            pgv_um=pgv_um,
            pgv_t=pgv_t,
            noise_um=noise_um,
            short_runs=int(short_runs),
            quantity=("counts" if params.unit == "counts" else "velocity"),
            unit_name=unit_name,
        )
        archive.report(f"正在统计 {c} 分量")
    archive.save_quality(ds, params, rows)
    return rows


def spectra(ds, params, i0, i1, seg_seconds):
    """按小时分段做 Welch，再按段数加权平均。"""
    from . import core
    i0 = max(0, int(i0))
    i1 = min(len(ds.data["Z"]), int(i1))
    if i1 - i0 < 64:
        return None
    nper = int(min(i1 - i0, max(64, seg_seconds * ds.sps)))
    hop = max(1, nper // 2)
    hour = max(nper * 4, int(ds.sps * 3600))

    def one(c):
        acc = None
        freq = None
        weight = 0
        pos = i0
        while pos < i1:
            end = min(i1, pos + hour)
            if end - pos < nper:
                break
            seg = np.asarray(ds.data[c][pos:end], dtype=np.float64)
            if not np.isfinite(seg).all():
                pieces = []
                for ra, rb in core._finite_runs(seg):
                    if rb - ra < nper:
                        continue
                    pieces.append((seg[ra:rb], pos + ra))
                if not pieces:
                    pos = end
                    continue
            else:
                pieces = [(seg, pos)]
            for seg, piece_start in pieces:
                if params.unit == "counts":
                    x = core.signal.detrend(seg)
                    f, p = core.psd_welch(x, ds.sps, seg_seconds)
                else:
                    v = core.to_physical(seg, ds.sps, params, unit="vel", ds=ds, comp=c,
                                         start=ds.start + piece_start / float(ds.sps))
                    core.clear_physical_cache()
                    f, p = core.psd_welch(v, ds.sps, seg_seconds)
                segs = 1 + max(0, (len(seg) - nper) // hop)
                if acc is None:
                    acc = np.zeros_like(p)
                    freq = f
                m = min(len(acc), len(p))
                acc[:m] += p[:m] * segs
                weight += segs
            pos = end
        if acc is None or weight == 0:
            return None
        p = acc / weight
        if params.unit == "counts":
            return dict(f=freq, psd=p, db=10 * np.log10(np.maximum(p, 1e-30)), unit="counts²/Hz")
        acc_psd = p * (2 * np.pi * freq) ** 2
        return dict(f=freq, psd=p, db=10 * np.log10(np.maximum(acc_psd, 1e-30)),
                    unit="dB (m/s²)²/Hz", vel_asd=np.sqrt(p))

    out = {}
    for c in core.COMPONENTS:
        row = one(c)
        if row is None:
            return None
        out[c] = row
    return out


class _PyRec:
    def __init__(self):
        self.sta = 0.0
        self.lta = 1e-300
        self.nfed = 0
        self.run_nfed = 0
        self.open = 0
        self.on_sample = 0
        self.open_peak = np.nan


def _rec_feed_python(x, state, nsta, nlta, mute, thr_on, thr_off, on, off, peaks, nfound, maxn, bmin, bmax, nbucket, bucket):
    """和 eps_rec_feed 同一套递归。库打不开时走这里，结果用来对照。"""
    csta = 1.0 / float(nsta)
    clta = 1.0 / float(nlta)
    icsta = 1.0 - csta
    iclta = 1.0 - clta
    if bucket < 1:
        bucket = 1
    found = int(nfound.value)
    for i, sample in enumerate(np.asarray(x, dtype=np.float64)):
        g = int(state.nfed)
        run = int(state.run_nfed)
        amp = float(sample) * float(sample)
        if run == 0:
            state.sta = 0.0
            state.lta = 1e-300
            warmed = False
            ratio = np.nan
        else:
            state.sta = csta * amp + icsta * state.sta
            state.lta = clta * amp + iclta * state.lta
            warmed = not (run < mute or run < nlta or state.lta == 0.0)
            ratio = state.sta / state.lta if warmed else np.nan
        b = int(g // bucket)
        if warmed and np.isfinite(ratio) and bmin is not None and 0 <= b < nbucket:
            if g % bucket == 0 or not np.isfinite(bmin[b]):
                bmin[b] = ratio
                bmax[b] = ratio
            else:
                if ratio < bmin[b]:
                    bmin[b] = ratio
                if ratio > bmax[b]:
                    bmax[b] = ratio
        if not state.open:
            if warmed and np.isfinite(ratio) and ratio >= thr_on and found < maxn:
                state.open = 1
                state.on_sample = g
                state.open_peak = float(ratio)
        else:
            if warmed and np.isfinite(ratio) and (not np.isfinite(state.open_peak) or ratio > state.open_peak):
                state.open_peak = float(ratio)
            if warmed and np.isfinite(ratio) and ratio < thr_off:
                if found < maxn:
                    on[found] = int(state.on_sample)
                    off[found] = g
                    if peaks is not None:
                        peaks[found] = float(state.open_peak)
                    found += 1
                state.open = 0
                state.open_peak = np.nan
        state.nfed = g + 1
        state.run_nfed = run + 1
    nfound.value = found


def _feed_checked(lib, part, state, nsta, nlta, mute, thr_on, thr_off, on, off, nfound, maxn, bmin, bmax, nbucket, bucket, peaks=None):
    """整段都是实测时，按原来的方式送进去。遇到空缺就停下，不把空缺当成安静波形。"""
    import ctypes
    if np.isfinite(part).all():
        if lib is None:
            _rec_feed_python(
                part, state, nsta, nlta, mute, thr_on, thr_off,
                on, off, peaks, nfound, maxn, bmin, bmax, nbucket, bucket)
            return
        lib.eps_rec_feed(
            part.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(part),
            nsta, nlta, mute, float(thr_on), float(thr_off),
            ctypes.byref(state),
            on.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            off.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            None if peaks is None else peaks.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(nfound), maxn,
            bmin.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            bmax.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            nbucket, bucket)
        return
    finite = np.isfinite(part)
    i = 0
    n = len(part)
    while i < n:
        if not finite[i]:
            j = i + 1
            while j < n and not finite[j]:
                j += 1
            if state.open and int(nfound.value) < maxn:
                on[int(nfound.value)] = int(state.on_sample)
                off[int(nfound.value)] = max(0, int(state.nfed) - 1)
                if peaks is not None:
                    peaks[int(nfound.value)] = float(state.open_peak) if np.isfinite(state.open_peak) else np.nan
                nfound.value += 1
                state.open = 0
                state.open_peak = np.nan
            state.nfed = int(state.nfed) + (j - i)
            state.run_nfed = 0
            state.sta = 0.0
            state.lta = 1e-300
            state.open_peak = np.nan
            i = j
            continue
        j = i + 1
        while j < n and finite[j]:
            j += 1
        piece = np.ascontiguousarray(part[i:j], dtype=np.float64)
        if lib is None:
            _rec_feed_python(
                piece, state, nsta, nlta, mute, thr_on, thr_off,
                on, off, peaks, nfound, maxn, bmin, bmax, nbucket, bucket)
            i = j
            continue
        lib.eps_rec_feed(
            piece.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(piece),
            nsta, nlta, mute, float(thr_on), float(thr_off),
            ctypes.byref(state),
            on.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            off.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            None if peaks is None else peaks.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(nfound), maxn,
            bmin.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            bmax.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            nbucket, bucket)
        i = j


def events(ds, params, fmin, fmax, sta, lta, thr_on, thr_off, min_dur, comp, start_index=0, end_index=None):
    from . import core
    lib = _native()
    import ctypes
    sps = ds.sps
    nsta = max(1, int(sta * sps))
    nlta = max(nsta + 1, int(lta * sps))
    mute = int(2 * lta * sps)
    full_n = len(ds.data[comp])
    base = max(0, int(start_index or 0))
    limit = full_n if end_index is None else min(full_n, int(end_index))
    if limit < base:
        limit = base
    view = ds.data[comp] if base == 0 and limit == full_n else ds.data[comp][base:limit]
    n = len(view)
    bucket = max(1, n // 80_000)
    nbucket = (n + bucket - 1) // bucket
    bmin = np.full(nbucket, np.nan, np.float32)
    bmax = np.full(nbucket, np.nan, np.float32)
    maxn = 100_000
    on = np.zeros(maxn, np.int64)
    off = np.zeros(maxn, np.int64)
    peaks = np.full(maxn, np.nan, np.float64)
    nfound = ctypes.c_int(0)
    if lib is None:
        state = _PyRec()
    else:
        state = lib._EpsRec()
        lib.eps_rec_init(ctypes.byref(state))
    unit = "vel" if params.unit != "counts" else "counts"
    c0, c1, ntot = _prepare_trend(view, params.detrend)
    local = core.ProcParams(**{**params.__dict__, "detrend": False})
    step = 1 << 20
    overlap = int(max(180 * sps, 8 * nlta))
    pos = 0
    while pos < n:
        a = max(0, pos - (0 if pos == 0 else overlap))
        end = min(n, pos + step)
        b = min(n, end + (0 if end == n else overlap))
        raw = np.asarray(view[a:b], dtype=np.float64)
        if np.isfinite(raw).all():
            seg = _trend_slice(view, a, b, c0, c1, ntot, params.detrend)
            core.clear_physical_cache()
            y = core.to_physical(seg, sps, local, unit=unit, ds=ds, comp=comp,
                                 start=ds.start + (base + a) / float(sps))
            y = core.apply_filter(y, sps, "bandpass", fmin, fmax)
        else:
            y = np.full(b - a, np.nan, np.float64)
            for ra, rb in core._finite_runs(raw):
                if rb - ra < 8:
                    continue
                core.clear_physical_cache()
                piece = core.to_physical(raw[ra:rb], sps, params, unit=unit, ds=ds, comp=comp,
                                         start=ds.start + (base + a + ra) / float(sps))
                piece = core.apply_filter(piece, sps, "bandpass", fmin, fmax)
                y[ra:rb] = piece
        part = np.ascontiguousarray(y[pos - a:end - a], dtype=np.float64)
        _feed_checked(
            lib, part, state, nsta, nlta, mute, thr_on, thr_off,
            on, off, nfound, maxn, bmin, bmax, nbucket, bucket, peaks)
        pos = end
    if state.open and int(nfound.value) < maxn:
        on[int(nfound.value)] = int(state.on_sample)
        off[int(nfound.value)] = n - 1
        peaks[int(nfound.value)] = float(state.open_peak) if np.isfinite(state.open_peak) else np.nan
        nfound.value += 1
    core.clear_physical_cache()
    n_ev = int(nfound.value)
    scale = 1e6 if params.unit != "counts" else 1.0
    blocked = []
    for g in getattr(ds, "gaps", []) or []:
        if "i0" not in g or g.get("channel") != comp:
            continue
        blocked.append((int(g["i0"]), int(g["i1"]) + nlta))
    found = []
    for k in range(n_ev):
        a, b = int(on[k]) + base, int(off[k]) + base
        dur = (b - a) / sps
        if dur < min_dur or b <= a:
            continue
        if any(b >= i0 and a < i1 for i0, i1 in blocked):
            continue
        v, vn, ve = _event_slice(ds, params, local, comp, a, b, fmin, fmax, unit)
        pk = int(np.argmax(np.abs(v)))
        segh = np.sqrt(vn ** 2 + ve ** 2)
        zc = np.sum(np.abs(np.diff(np.signbit(v).astype(int)))) / 2
        ratio = float(peaks[k]) if np.isfinite(peaks[k]) else float("nan")
        found.append(dict(
            on=a / sps, off=b / sps, duration=dur,
            peak=float(np.abs(v[pk]) * scale),
            peak_h=(float(np.nanmax(segh) * scale) if np.isfinite(segh).any() else None),
            peak_t=(a + pk) / sps,
            ratio=ratio,
            fdom=float(zc / dur) if dur > 0 else 0.0,
            fdom_fft=core._fft_peak_hz(v, sps),
            component=comp,
            quantity=unit, unit_name=("μm/s" if scale != 1.0 else "counts"),
            method="recursive_sta_lta", filter_band=(float(fmin), float(fmax)),
            fdom_kind="zero_crossing",
        ))
    centers = (base + (np.arange(nbucket) + 0.5) * bucket) / sps
    return dict(cft=bmax, cft_t=centers, events=found, filtered=None,
                start_index=base, end_index=limit, truncated=n_ev >= maxn)


def _event_slice(ds, params, local, comp, a, b, fmin, fmax, unit):
    from . import core
    sps = ds.sps
    pad = int(8 * sps)
    lo = max(0, a - pad)
    hi = min(len(ds.data[comp]), b + pad + 1)

    def filt(c):
        seg = np.asarray(ds.data[c][lo:hi], dtype=np.float64)
        if seg.size == 0 or not np.isfinite(seg).any():
            return np.full(hi - lo, np.nan, dtype=np.float64)
        core.clear_physical_cache()
        try:
            y = core.to_physical(seg, sps, params, unit=unit, ds=ds, comp=c,
                                 start=ds.start + lo / float(sps))
            y = core.apply_filter(y, sps, "bandpass", fmin, fmax)
        except ValueError:
            return np.full(hi - lo, np.nan, dtype=np.float64)
        if len(y) != hi - lo:
            return np.full(hi - lo, np.nan, dtype=np.float64)
        return y

    v = filt(comp)[a - lo:b - lo + 1]
    vn = filt("N")[a - lo:b - lo + 1]
    ve = filt("E")[a - lo:b - lo + 1]
    return v, vn, ve


def _block_ranges(n, block, context):
    pos = 0
    while pos < n:
        end = min(n, pos + block)
        a = max(0, pos - context)
        b = min(n, end + context)
        yield pos, end, a, b
        if end >= n:
            break
        pos = end


def _filtered_range(x, a, b, trend, sps, lo, hi):
    """全局去趋势后分段滤波，丢掉两端重叠，避免整段一次滤波。"""
    from . import core
    ov = int(60 * sps)
    aa = max(0, a - (0 if a == 0 else ov))
    bb = min(len(x), b + (0 if b == len(x) else ov))
    raw = np.asarray(x[aa:bb], dtype=np.float64)
    if not np.isfinite(raw).all():
        y = np.full(bb - aa, np.nan, np.float64)
        for ra, rb in core._finite_runs(raw):
            if rb - ra < 8:
                continue
            piece = core.signal.detrend(raw[ra:rb], type="linear")
            y[ra:rb] = core.apply_filter(piece, sps, "bandpass", lo, hi)
        return y[a - aa:b - aa]
    c0, c1, ntot = trend
    seg = _trend_slice(x, aa, bb, c0, c1, ntot, True)
    y = core.apply_filter(seg, sps, "bandpass", lo, hi)
    return y[a - aa:b - aa]


def hvsr(ds, params, hp, i0, i1):
    """按块做反触发，谱仍来自原始计数的逐窗去趋势。图上最多留 60 条曲线。"""
    from . import core
    sps = ds.sps
    i0 = 0 if i0 is None else int(i0)
    i1 = len(ds.data["Z"]) if i1 is None else int(i1)
    nwin = int(hp.win * sps)
    step = max(1, int(nwin * (1 - hp.overlap)))
    n = i1 - i0
    if n < nwin:
        raise ValueError("所选数据长度小于一个分析窗口，请减小窗口长度。")
    starts = np.arange(0, n - nwin + 1, step)
    nfft = 1 << int(np.ceil(np.log2(max(nwin, 2))))
    f = np.fft.rfftfreq(nfft, 1 / sps)
    fmax = min(hp.fmax, sps * 0.45)
    centers = np.logspace(np.log10(hp.fmin), np.log10(fmax), hp.nfreq)
    W = core.ko_matrix(f, centers, hp.ko_b)
    taper = core.signal.windows.tukey(nwin, 0.1)
    nsta, nlta = int(hp.sta * sps), int(hp.lta * sps)
    block = max(nwin * 4, int(sps * 1800))
    context = max(nlta + int(60 * sps), nwin)
    hi_f = min(hp.band_hi, sps * 0.45)
    views = {c: ds.data[c][i0:i1] for c in core.COMPONENTS}
    for c in core.COMPONENTS:
        found = False
        step = 1_000_000
        for i in range(0, n, step):
            if np.isfinite(np.asarray(views[c][i:i + step])).any():
                found = True
                break
        if not found:
            raise ValueError(f"缺少 {c} 分量的实测数据，不能计算三分量 H/V。")
    trends = {c: _prepare_trend(views[c], True) for c in core.COMPONENTS}
    keep = np.zeros(len(starts), dtype=bool)
    reasons = [""] * len(starts)
    rms = np.zeros(len(starts), dtype=np.float64)
    k = 0
    for pos, end, a, b in _block_ranges(n, block, context):
        filt = {"Z": _filtered_range(views["Z"], a, b, trends["Z"], sps, hp.band_lo, hi_f)}
        ratios = None
        if hp.antitrigger:
            for c in ("N", "E"):
                filt[c] = _filtered_range(views[c], a, b, trends[c], sps, hp.band_lo, hi_f)
            ratios = {c: core.classic_sta_lta(filt[c], nsta, nlta) for c in core.COMPONENTS}
        clips = {}
        if hp.reject_clip:
            for c in core.COMPONENTS:
                raw = np.asarray(views[c][a:b], dtype=np.float64)
                finite = np.isfinite(raw)
                if finite.any() and float(np.max(np.abs(raw[finite]))) > 0.5 * core.ADC_FULL_SCALE:
                    clips[c] = core.clip_mask(raw)
        while k < len(starts):
            s = int(starts[k])
            if s >= end or s + nwin > b:
                break
            loc = s - a
            tags = []
            for c in core.COMPONENTS:
                if not np.isfinite(np.asarray(views[c][s:s + nwin])).all():
                    tags.append("MISSING_DATA")
                    break
            if hp.antitrigger:
                if s < nlta:
                    tags.append("LTA_WARMUP")
                else:
                    for c in core.COMPONENTS:
                        seg = ratios[c][loc:loc + nwin]
                        if len(seg) < nwin or not np.isfinite(seg).all():
                            tags.append("LTA_WARMUP")
                            break
                        if float(seg.max()) > hp.sta_max:
                            tags.append("TRANSIENT_HIGH")
                            break
                        if float(seg.min()) < hp.sta_min:
                            tags.append("TRANSIENT_LOW")
                            break
            if clips:
                for _c, cm in clips.items():
                    if cm[loc:loc + nwin].any():
                        tags.append("CLIPPING")
                        break
            order = ("MISSING_DATA", "CLIPPING", "LTA_WARMUP", "TRANSIENT_HIGH", "TRANSIENT_LOW")
            reasons[k] = next((name for name in order if name in tags), "")
            keep[k] = not tags
            if keep[k]:
                rms[k] = float(np.std(filt["Z"][loc:loc + nwin]))
            k += 1
    if int(keep.sum()) > 5:
        med = float(np.median(rms[keep]))
        mad = float(np.median(np.abs(rms[keep] - med))) * 1.4826 + 1e-12
        drop = keep & (rms > med + 6 * mad)
        for i in np.flatnonzero(drop):
            reasons[i] = "RMS_OUTLIER"
        keep[drop] = False
    n_ok = int(keep.sum())
    if n_ok < 3:
        raise ValueError("有效窗口太少（<3）。请关闭反触发、放宽 STA/LTA 阈值或减小窗口长度。")
    sum_log = np.zeros(len(centers))
    sum_log2 = np.zeros(len(centers))
    sum_n = np.zeros(len(centers))
    sum_spec = {c: np.zeros(len(centers)) for c in core.COMPONENTS}
    f0s = []
    kept_curves = []
    stride = max(1, n_ok // 60)
    seen = 0
    band_lo = int(np.searchsorted(centers, max(hp.fmin, 10.0 / hp.win)))
    k = 0
    for pos, end, a, b in _block_ranges(n, block, context):
        amps = {c: [] for c in core.COMPONENTS}
        while k < len(starts):
            s = int(starts[k])
            if s >= end:
                break
            if not keep[k]:
                k += 1
                continue
            for c in core.COMPONENTS:
                w = core.signal.detrend(np.asarray(views[c][s:s + nwin], dtype=np.float64))
                amps[c].append(np.abs(np.fft.rfft(w * taper, nfft)))
            k += 1
            if len(amps["Z"]) >= 48:
                seen = _hvsr_flush(amps, W, hp, centers, band_lo, sum_log, sum_log2, sum_n, sum_spec,
                                   f0s, kept_curves, stride, seen)
        if amps["Z"]:
            seen = _hvsr_flush(amps, W, hp, centers, band_lo, sum_log, sum_log2, sum_n, sum_spec,
                               f0s, kept_curves, stride, seen)
    if seen < 3:
        raise ValueError("有效窗口太少（<3）。请关闭反触发、放宽 STA/LTA 阈值或减小窗口长度。")
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_l = np.where(sum_n > 0, sum_log / np.maximum(sum_n, 1.0), np.nan)
        var = np.where(
            sum_n > 1,
            np.maximum(sum_log2 / np.maximum(sum_n, 1.0) - mean_l ** 2, 0.0) * (sum_n / np.maximum(sum_n - 1.0, 1.0)),
            0.0,
        )
        std_l = np.where(sum_n > 1, np.sqrt(var), np.nan)
    A = np.exp(mean_l)
    sA = np.exp(std_l)
    lo = band_lo
    tail = A[lo:] if lo < len(A) else A
    if tail.size == 0 or not np.isfinite(tail).any():
        raise ValueError("垂直谱没有可用能量，或有效频带里没有有限的 H/V。不给出 f0、周期和厚度。")
    candidates, ipk = core._peak_bands(A, lo if lo < len(A) else 0)
    curves = np.vstack(kept_curves) if kept_curves else np.asarray(A, dtype=float)[None, :]
    if ipk is None:
        spec = {c: np.exp(sum_spec[c] / seen) for c in core.COMPONENTS}
        return dict(
            freqs=centers, hv=curves, A=A, sA=sA, f0=None, A0=None, sigma_f=float("nan"),
            f0_win=np.full(len(f0s), np.nan),
            crit_rel=[], crit_cl=[], n_rel=0, n_cl=0, reliable=False, clear=False,
            starts=starts / sps + i0 / sps, keep=keep, reasons=reasons, reason_counts={},
            win=hp.win, nwin=seen, spec=spec, thickness_vs=None, thickness_emp=None, vs=hp.vs,
            thickness_note="谱比没有可信局部峰，不估算厚度。",
            secondary=[], candidate_peaks=candidates,
        )
    f0 = float(centers[ipk])
    A0 = float(A[ipk])
    f0_win = np.asarray(f0s, dtype=float)
    sigma_f = float(np.std(f0_win, ddof=1)) if len(f0_win) > 1 else 0.0
    eps, theta = core.sesame_thresholds(f0)
    band = (centers >= 0.5 * f0) & (centers <= 2 * f0)
    sa_lim = 2.0 if f0 > 0.5 else 3.0
    if core.band_covers(centers, 0.5 * f0, 2 * f0) and band.any():
        sa_ok, sa_note = bool(np.all(sA[band] < sa_lim)), f"max σA = {float(np.nanmax(sA[band])):.2f}"
    else:
        sa_ok, sa_note = None, "频带未覆盖 0.5f0~2f0，无法评价"
    crit_rel = [
        ("f0 > 10 / 窗长", f0 > 10.0 / hp.win, f"{f0:.3f} > {10 / hp.win:.3f}"),
        ("有效循环数 nc = 窗长·窗数·f0 > 200", hp.win * seen * f0 > 200, f"nc = {hp.win * seen * f0:.0f}"),
        (f"0.5f0~2f0 内 σA(f) < {sa_lim:g}", sa_ok, sa_note),
    ]
    m_lo = (centers >= f0 / 4) & (centers < f0)
    m_hi = (centers > f0) & (centers <= 4 * f0)
    if core.band_covers(centers, f0 / 4.0, f0):
        low_ok, low_note = bool(np.any(A[m_lo] < A0 / 2)), ""
    else:
        low_ok, low_note = None, "频带未覆盖到 f0/4，无法评价"
    if core.band_covers(centers, f0, 4 * f0):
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
    sec = [(float(centers[c["index"]]), float(c["value"])) for c in candidates
           if c["index"] != ipk and c["credible"] and c["value"] > 1.5]
    spec = {c: np.exp(sum_spec[c] / seen) for c in core.COMPONENTS}
    thick, thick_note = core._scenario_thickness(hp.vs, f0, centers)
    reason_counts = {}
    for name in reasons:
        if name:
            reason_counts[name] = reason_counts.get(name, 0) + 1
    return dict(
        freqs=centers, hv=curves, A=A, sA=sA, f0=f0, A0=A0, sigma_f=sigma_f, f0_win=f0_win,
        crit_rel=crit_rel, crit_cl=crit_cl, n_rel=n_rel, n_cl=n_cl, reliable=reliable, clear=clear,
        starts=starts / sps + i0 / sps, keep=keep, reasons=reasons, reason_counts=reason_counts,
        win=hp.win, nwin=seen,
        spec=spec, thickness_vs=thick, thickness_emp=None, vs=hp.vs,
        thickness_note=thick_note,
        secondary=sec, candidate_peaks=candidates,
    )


def _hvsr_flush(amps, W, hp, centers, band_lo, sum_log, sum_log2, sum_n, sum_spec, f0s, kept, stride, seen):
    from . import core
    spec = {c: core._ko_apply(np.vstack(amps[c]), W) for c in core.COMPONENTS}
    for c in amps:
        amps[c].clear()
    if hp.combine == "quadratic":
        H = np.sqrt((spec["N"] ** 2 + spec["E"] ** 2) / 2)
    elif hp.combine == "geometric":
        H = np.sqrt(spec["N"] * spec["E"])
    elif hp.combine == "N":
        H = spec["N"]
    else:
        H = spec["E"]
    z = spec["Z"]
    usable = np.isfinite(z) & (z > 0) & np.isfinite(H) & (H > 0)
    hv = np.full(H.shape, np.nan, dtype=np.float64)
    hv[usable] = H[usable] / z[usable]
    lg = np.zeros(hv.shape, dtype=np.float64)
    lg[usable] = np.log(np.maximum(hv[usable], 1e-30))
    sum_log += lg.sum(axis=0)
    sum_log2 += np.sum(lg * lg, axis=0)
    sum_n += usable.sum(axis=0)
    for c in core.COMPONENTS:
        sum_spec[c] += np.log(np.maximum(spec[c], 1e-30)).sum(axis=0)
    for row in hv:
        origin = band_lo if band_lo < len(centers) else 0
        ip = core._resonance_index(row, origin)
        if ip is not None:
            f0s.append(float(centers[ip]))
        if seen % stride == 0:
            kept.append(row.copy())
        seen += 1
    return seen


def spectrogram(series, sps, win_seconds=10.0, overlap=0.75, i0=0, i1=None):
    """先按时间范围取数，再按长度选择算法。Series 切片会丢掉类型，所以不能先切片再判断。"""
    from . import core
    x = series.data if getattr(series, "is_series", False) else series
    n = int(len(x))
    a = 0 if i0 is None else max(0, int(i0))
    b = n if i1 is None else min(n, int(i1))
    if b < a:
        a, b = 0, n
    view = x if a == 0 and b == n else x[a:b]
    if len(view) <= 2_000_000:
        return core.spectrogram(np.asarray(view, dtype=np.float64), sps, win_seconds, overlap)
    return _spectrogram_stream(view, sps, win_seconds, overlap)


def _spectrogram_stream(x, sps, win_seconds, overlap, max_cols=2400, chunk_windows=128):
    """显示列有上限。每个计算块只含固定数量的 FFT 窗口，不随整段记录变长。"""
    from scipy import signal as _sig
    n = int(len(x))
    nper = int(min(n, max(32, round(float(win_seconds) * float(sps)))))
    if n < nper:
        raise ValueError("当前时间范围没有足够长度的有效记录。")
    nover = int(nper * float(overlap))
    if nover >= nper:
        nover = nper - 1
    hop = nper - nover
    nwin = 1 + (n - nper) // hop
    ncols = int(min(max(nwin, 1), max_cols))
    edges = np.unique(np.rint(np.linspace(0, nwin, ncols + 1)).astype(np.int64))
    if len(edges) < 2:
        raise ValueError("当前时间范围没有足够长度的有效记录。")
    ncols = len(edges) - 1
    acc = None
    freq = None
    any_valid = False
    step = max(8, int(chunk_windows))
    for c0 in range(0, nwin, step):
        c1 = min(nwin, c0 + step)
        s0 = c0 * hop
        s1 = (c1 - 1) * hop + nper
        seg = np.asarray(x[s0:s1], dtype=np.float64)
        local = np.arange(c0, c1, dtype=np.int64) * hop - s0
        finite = np.isfinite(seg)
        cs = np.empty(len(seg) + 1, np.int64)
        cs[0] = 0
        cs[1:] = np.cumsum(finite, dtype=np.int64)
        valid = np.zeros(c1 - c0, dtype=bool)
        for j, s in enumerate(local):
            s = int(s)
            if 0 <= s and s + nper <= len(seg) and int(cs[s + nper] - cs[s]) == nper:
                valid[j] = True
        if not valid.any():
            continue
        flag = np.concatenate([[False], valid, [False]])
        diff = np.diff(flag.astype(np.int8))
        cols_of = np.searchsorted(edges, np.arange(c0, c1), side="right") - 1
        for a, b in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)):
            piece = np.ascontiguousarray(seg[int(local[a]):int(local[b - 1]) + nper])
            ff, _tt, ss = _sig.spectrogram(
                piece, fs=float(sps), nperseg=nper, noverlap=nover, window="hann",
                detrend="linear", scaling="density", mode="psd")
            if ss.shape[1] != b - a:
                raise ValueError("时频谱窗口数量和连续段不一致。")
            if acc is None:
                freq = ff
                acc = np.full((ss.shape[0], ncols), np.nan, dtype=np.float64)
            dest = cols_of[a:b]
            for col in np.unique(dest):
                col = int(col)
                if col < 0 or col >= ncols:
                    continue
                with np.errstate(all="ignore"):
                    peak = np.nanmax(ss[:, dest == col], axis=1)
                old = acc[:, col]
                both = np.isfinite(old) & np.isfinite(peak)
                only = ~np.isfinite(old) & np.isfinite(peak)
                old = old.copy()
                old[both] = np.maximum(old[both], peak[both])
                old[only] = peak[only]
                acc[:, col] = old
            any_valid = True
    if not any_valid or freq is None:
        raise ValueError("当前时间范围没有足够长度的有效记录。")
    db = np.full(acc.shape, np.nan, dtype=np.float64)
    good = np.isfinite(acc)
    db[good] = 10.0 * np.log10(np.maximum(acc[good], 1e-30))
    times = []
    for w0, w1 in zip(edges[:-1], edges[1:]):
        mid = (int(w0) + int(w1) - 1) / 2.0
        times.append((mid * hop + nper / 2.0) / float(sps))
    return freq, np.asarray(times, dtype=float), db, "最大能量"


def close_dataset(ds):
    if ds is None:
        return
    owned = list(getattr(ds, "owned", []) or [])
    owned.extend(getattr(ds, "data", {}).values())
    owned.extend(getattr(ds, "_result_maps", []) or [])
    for arr in owned:
        mm = arr.data if getattr(arr, "is_series", False) else arr
        if isinstance(mm, np.memmap):
            try:
                mm.flush()
                mm._mmap.close()
            except Exception:
                pass
    tmp = getattr(ds, "tmpdir", "") or ""
    if tmp and os.path.isdir(tmp):
        shutil.rmtree(tmp, ignore_errors=True)
        ds.tmpdir = ""
