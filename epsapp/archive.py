"""原始数据只读。索引和计算结果放在本机缓存，不写进数据目录。

索引是一个 SQLite 文件，记下每个文件的台站、分量、起止时间和采样率。
miniSEED 按时间窗口读取，不把整个文件一次放进内存。
"""
import hashlib
import json
import os
import shutil
import sqlite3
import threading
from dataclasses import asdict

_tls = threading.local()


def bind_progress(fn):
    prev = getattr(_tls, "fn", None)
    _tls.fn = fn
    return prev


def report(msg):
    fn = getattr(_tls, "fn", None)
    if not fn or not msg:
        return
    try:
        fn(str(msg))
    except Exception:
        pass


def cache_root():
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    root = os.path.join(base, "EPS数据分析")
    os.makedirs(root, exist_ok=True)
    return root


def _db_path():
    folder = os.path.join(cache_root(), "索引")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, "catalog.sqlite")


SCHEMA_MODEL = "3"
CACHE_VERSION = 3
CONFLICT_POLICY = "keep-first-write-tail"
CACHE_BLOCK = 1 << 22


def ensure_space(folder, nbytes):
    """写入缓存前看剩余空间。不够就停止，不写半个文件。"""
    target = folder if folder and os.path.isdir(folder) else os.path.dirname(folder or "") or cache_root()
    free = shutil.disk_usage(target).free
    need = int(nbytes) + 64 * 1024 * 1024
    if free < need:
        raise OSError(
            f"磁盘剩余 {free / (1024 ** 3):.2f} GB，这次缓存大约需要 {int(nbytes) / (1024 ** 3):.2f} GB。"
        )


def _connect():
    conn = sqlite3.connect(_db_path(), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    row = conn.execute("SELECT value FROM meta WHERE key='model'").fetchone()
    current = row[0] if row else ""
    if current != SCHEMA_MODEL:
        conn.execute("DROP TABLE IF EXISTS traces")
        conn.execute("DELETE FROM meta")
        conn.execute("INSERT INTO meta(key, value) VALUES ('model', ?)", (SCHEMA_MODEL,))
    conn.execute(
        """CREATE TABLE IF NOT EXISTS traces (
            record_id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT NOT NULL,
            mtime_ns INTEGER NOT NULL,
            size INTEGER NOT NULL,
            network TEXT NOT NULL,
            station TEXT NOT NULL,
            location TEXT NOT NULL,
            channel TEXT NOT NULL,
            component TEXT NOT NULL,
            sps REAL NOT NULL,
            start_us INTEGER NOT NULL,
            npts INTEGER NOT NULL,
            byte_offset INTEGER,
            record_length INTEGER
        )"""
    )
    conn.execute(
        """CREATE INDEX IF NOT EXISTS idx_lookup
           ON traces(station, network, location, channel, sps, start_us)"""
    )
    conn.commit()
    return conn


def _abs(path):
    return os.path.normcase(os.path.abspath(path))


def sync(files, progress=None):
    """按文件大小和修改时间核对索引。没变的文件不再读头。"""
    from obspy import read
    from . import core

    if progress:
        prev = bind_progress(progress)
    else:
        prev = None
    conn = _connect()
    try:
        total = len(files)
        for i, path in enumerate(files):
            report(f"正在核对索引 {i + 1}/{total}")
            ap = _abs(path)
            st = os.stat(path)
            known = conn.execute(
                "SELECT mtime_ns, size FROM traces WHERE path=? LIMIT 1", (ap,)
            ).fetchone()
            if known and int(known[0]) == int(st.st_mtime_ns) and int(known[1]) == int(st.st_size):
                continue
            conn.execute("DELETE FROM traces WHERE path=?", (ap,))
            try:
                stream = read(path, headonly=True)
            except Exception:
                try:
                    stream = read(path, headonly=True, format="MSEED")
                except Exception:
                    continue
            rows = []
            seen = set()
            for tr in stream:
                channel = tr.stats.channel or ""
                comp = core._comp_of(channel) or channel
                if not channel and not comp:
                    continue
                mseed = getattr(tr.stats, "mseed", None)
                rec_len = int(getattr(mseed, "record_length", 0) or 0) if mseed is not None else 0
                item = (
                    ap, int(st.st_mtime_ns), int(st.st_size),
                    tr.stats.network or "", tr.stats.station or "", tr.stats.location or "",
                    channel, comp, float(tr.stats.sampling_rate),
                    int(tr.stats.starttime.ns // 1000), int(tr.stats.npts),
                    None, rec_len or None,
                )
                # 完全相同的一条才跳过。台站、位置、样点数不同都保留，不用 REPLACE 盖掉。
                ident = (item[0], item[3], item[4], item[5], item[6], item[8], item[9], item[10])
                if ident in seen:
                    continue
                seen.add(ident)
                rows.append(item)
            if rows:
                conn.executemany(
                    """INSERT INTO traces (
                        path, mtime_ns, size, network, station, location, channel, component,
                        sps, start_us, npts, byte_offset, record_length
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    rows,
                )
            conn.commit()
    finally:
        conn.close()
        if progress:
            bind_progress(prev)


def _query_files(files):
    paths = [_abs(p) for p in files]
    conn = _connect()
    try:
        found = []
        step = 400
        for i in range(0, len(paths), step):
            chunk = paths[i:i + step]
            marks = ",".join("?" * len(chunk))
            found.extend(conn.execute(
                f"""SELECT path, component, start_us, npts, channel, network, location, station, sps
                    FROM traces WHERE path IN ({marks})""",
                chunk,
            ).fetchall())
        return found
    finally:
        conn.close()


def summarize(files):
    """按台网、台站、位置和采样率分别统计。不把同名台站并成一台。"""
    found = _query_files(files)
    if not found:
        return None
    groups = {}
    days = {}
    for _p, comp, start_us, npts, _ch, net, loc, sta, sps in found:
        key = (net or "", sta or "", loc or "", float(sps))
        slot = groups.setdefault(key, {})
        ident = _ch or comp or ""
        slot[ident] = slot.get(ident, 0) + int(npts)
        days.setdefault(key, set()).add(int(start_us // 86_400_000_000))
    catalog = []
    for (net, sta, loc, sps), counts in groups.items():
        catalog.append(dict(
            network=net, station=sta, location=loc, sps=float(sps),
            n=int(max(counts.values()) if counts else 0),
            channels=sorted(counts), days=len(days.get((net, sta, loc, sps), ())),
        ))
    if not catalog:
        return None
    primary = max(catalog, key=lambda e: e["n"])
    out = dict(primary)
    out["catalog"] = catalog
    return out


def rows(files, station, sps, network=None, location=None):
    """返回和原来头扫描相同的结构，供长记录按时间拼起来。"""
    from obspy import UTCDateTime

    found = []
    got_net = got_loc = ""
    for path, comp, start_us, npts, channel, net, loc, sta, rate in _query_files(files):
        if sta != station or abs(float(rate) - float(sps)) > 1e-6:
            continue
        if network is not None and (net or "") != network:
            continue
        if location is not None and (loc or "") != location:
            continue
        if comp not in ("Z", "N", "E"):
            continue
        got_net = got_net or net or ""
        got_loc = got_loc or loc or ""
        found.append((path, comp, UTCDateTime(ns=int(start_us) * 1000), int(npts), channel))
    return found, got_net, got_loc


def read_span(files, station, component, t0, t1):
    """按时间窗口读取原始 miniSEED。文件以只读方式打开。"""
    from obspy import UTCDateTime, read, Stream

    t0 = UTCDateTime(t0)
    t1 = UTCDateTime(t1)
    start_us = int(t0.ns // 1000)
    end_us = int(t1.ns // 1000)
    paths = []
    for path, comp, tr_us, npts, _ch, _net, _loc, sta, sps in _query_files(files):
        if sta != station or comp != component:
            continue
        tr_end = tr_us + int(npts / float(sps) * 1_000_000)
        if tr_end < start_us or tr_us > end_us:
            continue
        if path not in paths:
            paths.append(path)
    from . import core
    out = Stream()
    for path in paths:
        stream = read(path, starttime=t0, endtime=t1, format="MSEED")
        for tr in stream:
            if tr.stats.station == station and core._comp_of(tr.stats.channel) == component:
                out += tr
    return out


def source_id(files):
    h = hashlib.sha1()
    for path in sorted(_abs(p) for p in files):
        st = os.stat(path)
        h.update(path.encode("utf-8", errors="surrogateescape"))
        h.update(b"|")
        h.update(str(st.st_size).encode())
        h.update(b"|")
        h.update(str(st.st_mtime_ns).encode())
        h.update(b"\n")
    return h.hexdigest()[:20]


def params_id(params):
    blob = json.dumps(asdict(params), sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def cache_identity(ds, params):
    """同一批文件里的不同台站、时段和通道不能共用一个结果目录。"""
    segments = []
    for seg in list(getattr(ds, "raw_segments", None) or []) + list(getattr(ds, "segments", None) or []):
        segments.append("|".join(str(seg.get(k, "")) for k in (
            "network", "station", "location", "channel", "start", "npts", "sps", "source")))
    blob = {
        "algo": CACHE_VERSION,
        "files": source_id(list(ds.files or [])),
        "network": getattr(ds, "network", "") or "",
        "station": getattr(ds, "station", "") or "",
        "location": getattr(ds, "location", "") or "",
        "sps": float(ds.sps),
        "start": str(ds.start),
        "npts": int(ds.npts),
        "channels": getattr(ds, "channels", {}) or {},
        "segments": segments,
        "response": str(getattr(params, "sensitivity", "")),
        "instrument": str(getattr(params, "instrument", "")),
        "conflict": CONFLICT_POLICY,
        "block": CACHE_BLOCK,
        "params": params_id(params),
    }
    raw = json.dumps(blob, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]


def result_dir(ds, params):
    return os.path.join(cache_root(), "结果", cache_identity(ds, params))


def _ready_ok(folder, n):
    ready = os.path.join(folder, "ready.json")
    if not os.path.isfile(ready):
        return False
    try:
        meta = json.load(open(ready, "r", encoding="utf-8"))
    except Exception:
        return False
    if int(meta.get("version", 0)) != CACHE_VERSION or int(meta.get("n", -1)) != int(n):
        return False
    for comp in ("Z", "N", "E"):
        path = os.path.join(folder, f"{comp}.dat")
        if not os.path.isfile(path) or os.path.getsize(path) != int(n) * 4:
            return False
    return os.path.isfile(os.path.join(folder, "env.npz"))


def begin_result(ds, params):
    """缓存已齐就返回目录；否则清掉半成品，准备重算。"""
    folder = result_dir(ds, params)
    n = len(ds.data["Z"])
    if _ready_ok(folder, n):
        return folder, True
    ensure_space(cache_root(), n * 4 * 3 + max(n // CACHE_BLOCK, 1) * 8)
    if os.path.isdir(folder):
        shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder, exist_ok=True)
    ds.result_source = source_id(ds.files)
    ds.result_dir = folder
    return folder, False


def load_processed(ds, params):
    import numpy as np
    from .longrec import Series

    folder = result_dir(ds, params)
    n = len(ds.data["Z"])
    if not _ready_ok(folder, n):
        return None
    report("正在读取已有的处理结果…")
    env = np.load(os.path.join(folder, "env.npz"))
    bucket = int(env["bucket"])
    out = {}
    maps = []
    for comp in ("Z", "N", "E"):
        mm = np.memmap(os.path.join(folder, f"{comp}.dat"), dtype=np.float32, mode="r", shape=(n,))
        ymin = np.array(env[f"ymin_{comp}"], dtype=np.float32, copy=True)
        ymax = np.array(env[f"ymax_{comp}"], dtype=np.float32, copy=True)
        series = Series(mm, (bucket, ymin, ymax))
        out[comp] = series
        maps.append(mm)
    ds.result_source = source_id(ds.files)
    ds.result_dir = folder
    ds._result_maps = list(getattr(ds, "_result_maps", []) or []) + maps
    return out


def finish_result(ds, params, series):
    import numpy as np

    folder = ds.result_dir
    bucket = int(series["Z"].envelope[0])
    payload = {"bucket": np.int32(bucket)}
    for comp, item in series.items():
        item.data.flush()
        _b, ymin, ymax = item.envelope
        payload[f"ymin_{comp}"] = np.asarray(ymin, dtype=np.float32)
        payload[f"ymax_{comp}"] = np.asarray(ymax, dtype=np.float32)
    np.savez(os.path.join(folder, "env.npz"), **payload)
    meta = {
        "version": CACHE_VERSION,
        "block": CACHE_BLOCK,
        "conflict": CONFLICT_POLICY,
        "n": len(series["Z"]),
        "sps": float(ds.sps),
        "start": str(ds.start),
    }
    ready = os.path.join(folder, "ready.json")
    tmp_ready = ready + ".tmp"
    with open(tmp_ready, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    os.replace(tmp_ready, ready)
    ds._result_maps = list(getattr(ds, "_result_maps", []) or [])
    known = {id(item) for item in ds._result_maps}
    for comp in series:
        if id(series[comp].data) not in known:
            ds._result_maps.append(series[comp].data)


def load_quality(ds, params):
    folder = getattr(ds, "result_dir", "") or result_dir(ds, params)
    path = os.path.join(folder, "quality.json")
    if not os.path.isfile(path):
        return None
    try:
        return json.load(open(path, "r", encoding="utf-8"))
    except Exception:
        return None


def save_quality(ds, params, rows):
    folder = getattr(ds, "result_dir", "") or ""
    if not folder or not os.path.isdir(folder):
        return
    path = os.path.join(folder, "quality.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rows, f)
    os.replace(tmp, path)


def release_series(proc):
    """关掉上一份结果的映射。缓存文件留在磁盘上，下次直接读。"""
    import numpy as np

    if not isinstance(proc, dict):
        return
    for item in proc.values():
        mm = item.data if getattr(item, "is_series", False) else None
        if isinstance(mm, np.memmap):
            try:
                mm._mmap.close()
            except Exception:
                pass


def prune(source, keep_dir):
    if not source or not keep_dir:
        return
    root = os.path.join(cache_root(), "结果", source)
    if not os.path.isdir(root):
        return
    keep = os.path.abspath(keep_dir)
    for name in os.listdir(root):
        path = os.path.join(root, name)
        if os.path.abspath(path) == keep:
            continue
        shutil.rmtree(path, ignore_errors=True)
