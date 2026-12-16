"""EPS-2-M6Q 内存卡配置与串口 / 蓝牙连接。

配置格式来自内存卡上的 syscfg.lst、TIMCTRL.LST、MEMO.lst，
以及固件说明里写明的取值范围。蓝牙按钮只发送交互程序里
出现过的 HM-10 AT 指令，不编造仪器采集指令。
"""
import datetime
import os
import re
import threading

from PyQt5 import QtCore, QtWidgets

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None


SPS_CHOICES = ["50", "100", "200", "250", "500", "1000"]
STARTUP_CHOICES = ["Automatic", "Time"]
GPS_CHOICES = ["Continue", "Interval"]
LINK_CHOICES = ["Bluetooth", "Comm", "None"]
LENGTH_MB = "Length of the data file(M)"
LENGTH_TIME = "Time (Data) of the length"
GPS_INTERVAL = "GPS interval time(hour)"

SYSCFG_FIELDS = (
    ("Sample rate(SPS)", "rate"),
    (LENGTH_MB, "length"),
    ("Sample startup mode", "startup"),
    ("GPS Operation mode", "gps"),
    ("Default interact mode", "link"),
    ("Adjust MiniLevel", "level"),
)
SYSCFG_FIELDS_TIME = (
    ("Sample rate(SPS)", "rate"),
    (LENGTH_TIME, "length"),
    ("Sample startup mode", "startup"),
    ("GPS Operation mode", "gps"),
    ("Default interact mode", "link"),
    ("Adjust MiniLevel", "level"),
    (GPS_INTERVAL, "gps_interval"),
)
MEMO_FIELDS = (
    ("Location Identifier", "loc", 2),
    ("PlaceStation Code", "sta", 5),
    ("Placement Name", "sta", 5),
    ("Network Code", "net", 2),
    ("Responsible Person", "person", 2),
)

STATUS_FIELDS = (
    ("ID:", "仪器编号"),
    ("BAT_V:", "电池电压"),
    ("SYS_mA:", "工作电流"),
    ("T:", "温度"),
    ("P:", "气压"),
    ("PitchAngle:", "俯仰角"),
    ("RollAngle:", "翻滚角"),
    ("Azimuth:", "方位角"),
    ("Dev_Status:", "设备状态"),
    ("StorageCa:", "存储容量"),
    ("StorageRe:", "剩余容量"),
    ("SPS:", "采样率"),
    ("SamDurTime:", "采集时长"),
    ("SST:", "采样启动"),
    ("Position:", "位置"),
    ("GPS Position(Lan/Lon):", "经纬度"),
    ("LocId:", "位置码"),
    ("PlaId:", "台站码"),
    ("PerId:", "人员码"),
    ("Machine Time:", "仪器时间"),
    ("MAC:", "蓝牙地址"),
    ("OL:", "在线"),
    ("CHK:", "校验"),
    ("Cmd:", "最近指令"),
)


def _decode(raw):
    for enc in ("gbk", "utf-8"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin1")


def _find(folder, name):
    if not folder:
        return None
    want = name.lower()
    try:
        names = os.listdir(folder)
    except OSError:
        return None
    for n in names:
        if n.lower() == want:
            return os.path.join(folder, n)
    return None


def _split_value(line):
    if ":" not in line:
        return None, None, None
    prefix, rest = line.split(":", 1)
    comment = ""
    body = rest
    if "//" in rest:
        body, cmt = rest.split("//", 1)
        comment = "//" + cmt.strip()
    return prefix, body.strip(), comment


def read_card(folder):
    """读取三个配置文件。缺文件时返回空字段，不报错。"""
    sys_path = _find(folder, "syscfg.lst")
    memo_path = _find(folder, "MEMO.lst")
    time_path = _find(folder, "TIMCTRL.LST")
    syscfg = {key: "" for _, key in SYSCFG_FIELDS_TIME}
    syscfg["length_kind"] = "mb"
    extras = []
    if sys_path:
        text = _decode(open(sys_path, "rb").read())
        for line in text.splitlines():
            prefix, value, _ = _split_value(line)
            if prefix is None:
                if line.strip():
                    extras.append(line.rstrip())
                continue
            name = prefix.strip()
            hit = False
            if name.lower().startswith(LENGTH_TIME.lower()):
                syscfg["length"] = value.split()[0] if value else ""
                syscfg["length_kind"] = "time"
                hit = True
            elif name.lower().startswith(GPS_INTERVAL.lower()):
                syscfg["gps_interval"] = value.split()[0] if value else ""
                hit = True
            else:
                for label, key in SYSCFG_FIELDS:
                    if name.lower().startswith(label.lower()):
                        syscfg[key] = value.split()[0] if value else ""
                        if label == LENGTH_MB:
                            syscfg["length_kind"] = "mb"
                        hit = True
                        break
            if not hit and line.strip():
                extras.append(line.rstrip())
    memo = {"loc": "", "sta": "", "net": "", "person": ""}
    if memo_path:
        text = _decode(open(memo_path, "rb").read())
        for line in text.splitlines():
            prefix, value, _ = _split_value(line)
            if prefix is None:
                continue
            name = prefix.strip()
            for label, key, _n in MEMO_FIELDS:
                if name.lower().startswith(label.lower()):
                    memo[key] = value.split()[0] if value else ""
                    break
    windows = []
    if time_path:
        text = _decode(open(time_path, "rb").read())
        pat = re.compile(
            r"S:(\d{4}-\d{2}-\d{2}-\d{2}-\d{2})\s+E:(\d{4}-\d{2}-\d{2}-\d{2}-\d{2})")
        for line in text.splitlines():
            m = pat.search(line)
            if m:
                windows.append((m.group(1), m.group(2)))
    return {
        "syscfg": syscfg,
        "memo": memo,
        "windows": windows,
        "extras": extras,
        "found": {
            "syscfg": sys_path is not None,
            "memo": memo_path is not None,
            "time": time_path is not None,
        },
    }


def _rewrite_known(text, mapping):
    """按字段名替换冒号后的值，保留注释和无法识别的行。"""
    out = []
    seen = set()
    for line in text.splitlines():
        prefix, _value, comment = _split_value(line)
        if prefix is None:
            out.append(line.rstrip())
            continue
        name = prefix.strip()
        replaced = False
        for label, value in mapping:
            if name.lower().startswith(label.lower()):
                tail = f"       {comment}" if comment else ""
                out.append(f"{prefix}: {value}{tail}".rstrip())
                seen.add(label)
                replaced = True
                break
        if not replaced:
            out.append(line.rstrip())
    return out, seen


def write_card(folder, syscfg, memo, windows, extras):
    os.makedirs(folder, exist_ok=True)
    sys_path = _find(folder, "syscfg.lst") or os.path.join(folder, "syscfg.lst")
    memo_path = _find(folder, "MEMO.lst") or os.path.join(folder, "MEMO.lst")
    time_path = _find(folder, "TIMCTRL.LST") or os.path.join(folder, "TIMCTRL.LST")

    fields = SYSCFG_FIELDS_TIME if syscfg.get("length_kind") == "time" else SYSCFG_FIELDS
    mapping = [(label, syscfg.get(key, "")) for label, key in fields]
    if os.path.isfile(sys_path):
        lines, seen = _rewrite_known(_decode(open(sys_path, "rb").read()), mapping)
    else:
        lines, seen = [], set()
        lines.append("*" * 61)
    for label, key in fields:
        if label not in seen:
            _insert_before_closing(lines, f"{label:<26}: {syscfg[key]}")
    for extra in extras:
        if extra not in lines:
            _insert_before_closing(lines, extra)
    if not lines or not str(lines[-1]).strip().startswith("***"):
        lines.append("*" * 61)
    sys_text = "\r\n".join(lines) + "\r\n"

    memo_map = [
        ("Location Identifier", memo["loc"]),
        ("PlaceStation Code", memo["sta"]),
        ("Placement Name", memo["sta"]),
        ("Network Code", memo["net"]),
    ]
    person = str(memo.get("person") or "").strip()
    if person:
        memo_map.append(("Responsible Person", person))
    if os.path.isfile(memo_path):
        lines, seen = _rewrite_known(_decode(open(memo_path, "rb").read()), memo_map)
        # 只改文件里已经有的字段，避免把另一套字段名写进去
    else:
        lines = [
            f"Location Identifier(2 char)      : {memo['loc']}",
            f"PlaceStation Code(5 char)        : {memo['sta']}",
            f"Network Code(2 char)             : {memo['net']}",
            "*" * 61,
        ]
    memo_text = "\r\n".join(lines) + "\r\n"

    body = [f"S:{a} E:{b}" for a, b in windows]
    body.append("*" * 61)
    time_text = "\r\n".join(body) + "\r\n"
    _commit_texts([(sys_path, sys_text), (memo_path, memo_text), (time_path, time_text)])
    return sys_path, memo_path, time_path


def _insert_before_closing(lines, extra):
    """新字段放在结束分隔符之前。文件只有开头分隔符时，字段跟在它后面。"""
    stars = [i for i, ln in enumerate(lines) if str(ln).strip().startswith("***")]
    if len(stars) >= 2:
        lines.insert(stars[-1], extra)
        return
    if len(stars) == 1 and stars[0] == len(lines) - 1 and len(lines) > 1:
        lines.insert(stars[0], extra)
        return
    lines.append(extra)


def _commit_texts(pairs):
    """三个配置先写临时文件，读回一致后再替换。中途失败就删掉新建文件并恢复 .bak。"""
    import shutil
    temps = []
    backups = []
    created = []
    try:
        for path, text in pairs:
            folder = os.path.dirname(path)
            if folder:
                os.makedirs(folder, exist_ok=True)
            raw = text.encode("gbk", errors="replace")
            tmp = path + ".writing"
            with open(tmp, "wb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            temps.append((path, tmp, raw))
        for path, _tmp, _raw in temps:
            if os.path.isfile(path):
                bak = path + ".bak"
                shutil.copy2(path, bak)
                backups.append((path, bak))
        for path, tmp, raw in temps:
            existed = os.path.isfile(path)
            os.replace(tmp, path)
            if not existed:
                created.append(path)
            got = open(path, "rb").read()
            if got != raw:
                raise OSError(f"{os.path.basename(path)} 写完后读回不一致。")
    except Exception:
        for path in created:
            if os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
        for path, bak in reversed(backups):
            if os.path.isfile(bak):
                shutil.copy2(bak, path)
        raise
    finally:
        for _path, tmp, _raw in temps:
            if os.path.isfile(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass


def _write_text(path, text):
    _commit_texts([(path, text)])


def _whole_number(text):
    """只接受整数字符串。1.9 不能变成 1。"""
    if text is None:
        return None
    s = str(text).strip()
    if re.fullmatch(r"\d+", s):
        return int(s)
    return None


def check_values(syscfg, memo, windows):
    errors = []
    if syscfg["rate"] not in SPS_CHOICES:
        errors.append("采样率只能是 50、100、200、250、500、1000 SPS。")
    length = _whole_number(syscfg.get("length"))
    if length is None:
        errors.append("单段长度必须是整数，小数不会被截断后悄悄接受。")
    elif syscfg.get("length_kind") == "time":
        if not 1 <= length <= 48:
            errors.append("单段时长按小时计，范围是 1 到 48。")
        gap = _whole_number(syscfg.get("gps_interval"))
        if gap is None or not 1 <= gap <= 24:
            errors.append("GPS 间隔必须是 1 到 24 的整数小时，小数不会被截断后悄悄接受。")
    elif not 1 <= length <= 1024:
        errors.append("单文件长度按 MB 计，范围是 1 到 1024。")
    if syscfg["startup"] not in STARTUP_CHOICES:
        errors.append("启动方式只能是 Automatic 或 Time。")
    if syscfg["gps"] not in GPS_CHOICES:
        errors.append("GPS 方式只能是 Continue 或 Interval。")
    if syscfg["link"] not in LINK_CHOICES:
        errors.append("交互方式只能是 Bluetooth、Comm 或 None。")
    try:
        level = float(syscfg["level"])
    except ValueError:
        level = -1
    if not 0.5 <= level <= 10:
        errors.append("调平允许倾角是 0.5 到 10。")
    if len(memo["loc"]) > 2 or len(memo["sta"]) > 5 or len(memo["net"]) > 2:
        errors.append("位置码最多 2 位，台站码最多 5 位，台网码最多 2 位。")
    if not (memo["loc"] and memo["sta"] and memo["net"]):
        errors.append("位置码、台站码、台网码都要填写。")
    if syscfg["startup"] == "Time" and not windows:
        errors.append("定时启动至少要填写一段时间。")
    prev = None
    for i, (a, b) in enumerate(windows, 1):
        if _stamp(a) is None or _stamp(b) is None:
            errors.append(f"第 {i} 段时间格式应为 YYYY-MM-DD-HH-MM。")
            continue
        if _stamp(b) <= _stamp(a):
            errors.append(f"第 {i} 段的结束时间要晚于开始时间。")
        if prev is not None and (_stamp(a) - prev).total_seconds() < 120:
            errors.append(f"第 {i} 段与上一段的间隔小于 2 分钟。")
        prev = _stamp(b)
    return errors


def _stamp(text):
    try:
        return datetime.datetime.strptime(text.strip(), "%Y-%m-%d-%H-%M")
    except ValueError:
        return None


def list_com_ports():
    if list_ports is None:
        return []
    out = []
    for p in list_ports.comports():
        desc = p.description or ""
        out.append((p.device, f"{p.device}  {desc}".strip()))
    return out


class SerialLink(QtCore.QThread):
    received = QtCore.pyqtSignal(str)
    opened = QtCore.pyqtSignal(str)
    failed = QtCore.pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._port = ""
        self._baud = 115200
        self._ser = None
        self._stop = False
        self._lock = threading.Lock()

    def open_port(self, port, baud):
        if self.isRunning():
            self.shutdown()
        self._port = port
        self._baud = int(baud)
        self._stop = False
        self.start()

    def run(self):
        if serial is None:
            self.failed.emit("没有安装串口库 pyserial。")
            return
        try:
            self._ser = serial.Serial(self._port, self._baud, timeout=0.2)
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.opened.emit(f"{self._port}  {self._baud}")
        buf = b""
        while not self._stop:
            try:
                waiting = self._ser.in_waiting
                chunk = self._ser.read(waiting or 1)
            except Exception as exc:
                self.failed.emit(str(exc))
                break
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                text = line.decode("gbk", "replace").strip("\r")
                if text:
                    self.received.emit(text)
            if len(buf) > 2048:
                self.received.emit(buf.decode("gbk", "replace"))
                buf = b""
        try:
            if self._ser is not None:
                self._ser.close()
        except Exception:
            pass
        self._ser = None

    def send(self, text):
        ser = self._ser
        if ser is None or not ser.is_open:
            return False
        data = text.encode("gbk", "replace")
        if not data.endswith(b"\n"):
            data += b"\r\n"
        with self._lock:
            ser.write(data)
        return True

    def is_open(self):
        ser = self._ser
        return ser is not None and ser.is_open

    def shutdown(self):
        self._stop = True
        ser = self._ser
        try:
            if ser is not None:
                ser.cancel_read()
        except Exception:
            pass
        self.wait(1500)


class InstrumentPage(QtWidgets.QWidget):
    back = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        self._extras = []
        self._link = SerialLink()
        self._link.received.connect(self._on_rx)
        self._link.opened.connect(self._on_opened)
        self._link.failed.connect(self._on_fail)
        self._status = {}

        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)
        root.addWidget(self._build_link(), 1)
        root.addWidget(self._build_card(), 1)

    def _build_link(self):
        box = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)

        g = QtWidgets.QGroupBox("串口 / 蓝牙")
        f = QtWidgets.QFormLayout(g)
        self.port = QtWidgets.QComboBox()
        self.baud = QtWidgets.QComboBox()
        self.baud.addItems(["115200", "9600", "57600", "230400", "460800"])
        self.baud.setCurrentIndex(0)
        row = QtWidgets.QHBoxLayout()
        self.btn_refresh = QtWidgets.QPushButton("刷新端口")
        self.btn_open = QtWidgets.QPushButton("打开")
        self.btn_open.setObjectName("primary")
        self.btn_close = QtWidgets.QPushButton("关闭")
        row.addWidget(self.btn_refresh)
        row.addWidget(self.btn_open)
        row.addWidget(self.btn_close)
        f.addRow("端口", self.port)
        f.addRow("波特率", self.baud)
        f.addRow(row)
        note = QtWidgets.QLabel(
            "灰线是 Prolific，银线是 FTDI，蓝牙适配器是华茂 USB 串口。"
            "三者在电脑上都显示为一个 COM 口，默认 115200。")
        note.setWordWrap(True)
        f.addRow(note)
        v.addWidget(g)

        bt = QtWidgets.QGroupBox("蓝牙适配器")
        bv = QtWidgets.QVBoxLayout(bt)
        daily = QtWidgets.QHBoxLayout()
        self.btn_search = QtWidgets.QPushButton("搜索仪器")
        self.btn_conn = QtWidgets.QPushButton("连接所选")
        self.btn_conn.setObjectName("primary")
        daily.addWidget(self.btn_search)
        daily.addWidget(self.btn_conn)
        bv.addLayout(daily)
        self.devices = QtWidgets.QComboBox()
        self.devices.setEditable(True)
        bv.addWidget(self.devices)
        rec = QtWidgets.QHBoxLayout()
        self.btn_renew = QtWidgets.QPushButton("复位适配器")
        self.btn_role = QtWidgets.QPushButton("设为主机")
        self.btn_imme = QtWidgets.QPushButton("手动搜索模式")
        self.btn_show = QtWidgets.QPushButton("显示地址")
        for b in (self.btn_renew, self.btn_role, self.btn_imme, self.btn_show):
            rec.addWidget(b)
        bv.addLayout(rec)
        tip = QtWidgets.QLabel(
            "日常巡检只需要打开端口、搜索、连接。复位和设为主机是适配器恢复步骤，"
            "做完后要重新插拔适配器再打开端口。")
        tip.setWordWrap(True)
        bv.addWidget(tip)
        v.addWidget(bt)

        st = QtWidgets.QGroupBox("仪器状态")
        grid = QtWidgets.QGridLayout(st)
        self._labels = {}
        for i, (key, title) in enumerate(STATUS_FIELDS):
            name = QtWidgets.QLabel(title)
            val = QtWidgets.QLabel("—")
            val.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            grid.addWidget(name, i // 2, (i % 2) * 2)
            grid.addWidget(val, i // 2, (i % 2) * 2 + 1)
            self._labels[key] = val
        v.addWidget(st)

        cmd = QtWidgets.QHBoxLayout()
        self.command = QtWidgets.QLineEdit()
        self.command.setPlaceholderText("输入要发送的指令，例如 AT")
        self.btn_send = QtWidgets.QPushButton("发送")
        cmd.addWidget(self.command, 1)
        cmd.addWidget(self.btn_send)
        v.addLayout(cmd)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(800)
        v.addWidget(self.log, 1)

        self.btn_refresh.clicked.connect(self.refresh_ports)
        self.btn_open.clicked.connect(self.open_port)
        self.btn_close.clicked.connect(self.close_port)
        self.btn_search.clicked.connect(self.search_devices)
        self.btn_conn.clicked.connect(self.connect_device)
        self.btn_renew.clicked.connect(lambda: self._at("AT+RENEW"))
        self.btn_role.clicked.connect(lambda: self._at("AT+ROLE1"))
        self.btn_imme.clicked.connect(lambda: self._at("AT+IMME1"))
        self.btn_show.clicked.connect(lambda: self._at("AT+SHOW1"))
        self.btn_send.clicked.connect(self.send_command)
        self.command.returnPressed.connect(self.send_command)
        self.refresh_ports()
        return box

    def _build_card(self):
        box = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)

        g = QtWidgets.QGroupBox("内存卡配置")
        f = QtWidgets.QFormLayout(g)
        row = QtWidgets.QHBoxLayout()
        self.folder = QtWidgets.QLineEdit()
        self.folder.setPlaceholderText("选择插上电脑的内存卡，或含三个 lst 的文件夹")
        browse = QtWidgets.QPushButton("浏览…")
        read = QtWidgets.QPushButton("读取")
        read.setObjectName("primary")
        row.addWidget(self.folder, 1)
        row.addWidget(browse)
        row.addWidget(read)
        f.addRow("位置", row)

        self.rate = QtWidgets.QComboBox()
        self.rate.addItems(SPS_CHOICES)
        self.rate.setCurrentText("100")
        self.length = QtWidgets.QSpinBox()
        self.length.setRange(1, 1024)
        self.length.setValue(75)
        self.length.setSuffix(" MB")
        self._length_kind = "mb"
        self.gps_interval = QtWidgets.QSpinBox()
        self.gps_interval.setRange(1, 24)
        self.gps_interval.setValue(1)
        self.gps_interval.setSuffix(" 小时")
        self.gps_interval.setEnabled(False)
        self.startup = QtWidgets.QComboBox()
        self.startup.addItems(STARTUP_CHOICES)
        self.gps = QtWidgets.QComboBox()
        self.gps.addItems(GPS_CHOICES)
        self.link_mode = QtWidgets.QComboBox()
        self.link_mode.addItems(LINK_CHOICES)
        self.level = QtWidgets.QDoubleSpinBox()
        self.level.setRange(0.5, 10)
        self.level.setSingleStep(0.5)
        self.level.setValue(10)
        self.loc = QtWidgets.QLineEdit()
        self.loc.setMaxLength(2)
        self.sta = QtWidgets.QLineEdit()
        self.sta.setMaxLength(5)
        self.net = QtWidgets.QLineEdit()
        self.net.setMaxLength(2)
        f.addRow("采样率", self.rate)
        f.addRow("单文件长度", self.length)
        f.addRow("启动方式", self.startup)
        f.addRow("GPS", self.gps)
        f.addRow("默认交互", self.link_mode)
        f.addRow("GPS 间隔", self.gps_interval)
        f.addRow("调平倾角", self.level)
        f.addRow("位置码", self.loc)
        f.addRow("台站码", self.sta)
        f.addRow("台网码", self.net)
        v.addWidget(g)

        tw = QtWidgets.QGroupBox("定时采集（TIMCTRL）")
        tv = QtWidgets.QVBoxLayout(tw)
        self.table = QtWidgets.QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["开始  YYYY-MM-DD-HH-MM", "结束  YYYY-MM-DD-HH-MM"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        tv.addWidget(self.table)
        br = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("添加一段时间")
        rem = QtWidgets.QPushButton("删除所选")
        br.addWidget(add)
        br.addWidget(rem)
        br.addStretch(1)
        tv.addLayout(br)
        hint = QtWidgets.QLabel(
            "启动方式选 Time 时，仪器只在这些时间段内采集。相邻两段至少隔 2 分钟。"
            "写入后需要重启仪器，或重新开始采集，才会生效。")
        hint.setWordWrap(True)
        tv.addWidget(hint)
        v.addWidget(tw, 1)

        actions = QtWidgets.QHBoxLayout()
        self.btn_write = QtWidgets.QPushButton("写入三个配置文件")
        self.btn_write.setObjectName("primary")
        back = QtWidgets.QPushButton("返回")
        self.card_note = QtWidgets.QLabel("")
        self.card_note.setWordWrap(True)
        actions.addWidget(self.btn_write)
        actions.addWidget(back)
        actions.addWidget(self.card_note, 1)
        v.addLayout(actions)
        back.clicked.connect(self.back.emit)

        browse.clicked.connect(self._browse)
        read.clicked.connect(self.read_folder)
        add.clicked.connect(self._add_window)
        rem.clicked.connect(self._del_window)
        self.btn_write.clicked.connect(self.write_folder)
        return box

    def refresh_ports(self):
        current = self.port.currentData()
        self.port.clear()
        for device, label in list_com_ports():
            self.port.addItem(label, device)
        if current:
            idx = self.port.findData(current)
            if idx >= 0:
                self.port.setCurrentIndex(idx)
        if self.port.count() == 0:
            self.port.addItem("没有检测到 COM 口", "")

    def open_port(self):
        device = self.port.currentData()
        if not device:
            self._log("没有可用端口。")
            return
        self._log(f"正在打开 {device} …")
        self._link.open_port(device, int(self.baud.currentText()))

    def close_port(self):
        if self._link.isRunning() or self._link.is_open():
            self._link.shutdown()
            self._log("端口已关闭。")

    def shutdown(self):
        self._link.shutdown()

    def _on_opened(self, text):
        self._log(f"已打开 {text}")

    def _on_fail(self, text):
        self._log(f"串口：{text}")

    def _at(self, cmd):
        self._send(cmd)

    def search_devices(self):
        self.devices.clear()
        self._send("AT")
        self._send("AT+IMME1")
        self._send("AT+DISC?")

    def connect_device(self):
        mac = self.devices.currentText().strip().upper().replace(":", "")
        mac = re.sub(r"[^0-9A-F]", "", mac)
        if len(mac) < 12:
            self._log("先搜索，或在框里填入 12 位蓝牙地址。")
            return
        self._send("AT+CONN" + mac[:12])

    def send_command(self):
        text = self.command.text().strip()
        if not text:
            self._log("指令是空的。")
            return
        if self._send(text):
            self.command.clear()

    def _send(self, text):
        if not self._link.is_open():
            self._log("端口还没打开。")
            return False
        ok = self._link.send(text)
        if ok:
            self._log("发送  " + text)
        else:
            self._log("发送失败。")
        return ok

    def _on_rx(self, line):
        self._log("收到  " + line)
        mac = re.search(r"([0-9A-Fa-f]{12})", line)
        if mac and ("DISC" in line.upper() or "MAC" in line.upper()):
            addr = mac.group(1).upper()
            if self.devices.findText(addr) < 0:
                self.devices.addItem(addr)
        for key, _title in STATUS_FIELDS:
            if key in line:
                self._status[key] = line.split(key, 1)[1].strip() or line
                self._labels[key].setText(self._status[key])

    def _log(self, text):
        self.log.appendPlainText(text)

    def _browse(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "选择内存卡或配置文件夹")
        if folder:
            self.folder.setText(folder)
            self.read_folder()

    def read_folder(self):
        folder = self.folder.text().strip()
        if not folder or not os.path.isdir(folder):
            QtWidgets.QMessageBox.warning(self, "读取配置", "请先选择一个文件夹。")
            return
        data = read_card(folder)
        s = data["syscfg"]
        if s["rate"] in SPS_CHOICES:
            self.rate.setCurrentText(s["rate"])
        self._length_kind = s.get("length_kind") or "mb"
        if self._length_kind == "time":
            self.length.setRange(1, 48)
            self.length.setSuffix(" 小时")
            self.gps_interval.setEnabled(True)
        else:
            self.length.setRange(1, 1024)
            self.length.setSuffix(" MB")
            self.gps_interval.setEnabled(False)
        if s.get("gps_interval"):
            try:
                self.gps_interval.setValue(int(float(s["gps_interval"])))
            except ValueError:
                pass
        if s["length"]:
            try:
                self.length.setValue(int(float(s["length"])))
            except ValueError:
                pass
        if s["startup"] in STARTUP_CHOICES:
            self.startup.setCurrentText(s["startup"])
        if s["gps"] in GPS_CHOICES:
            self.gps.setCurrentText(s["gps"])
        if s["link"] in LINK_CHOICES:
            self.link_mode.setCurrentText(s["link"])
        if s["level"]:
            try:
                self.level.setValue(float(s["level"]))
            except ValueError:
                pass
        self.loc.setText(data["memo"]["loc"])
        self.sta.setText(data["memo"]["sta"])
        self.net.setText(data["memo"]["net"])
        self._extras = list(data["extras"])
        self.table.setRowCount(0)
        for a, b in data["windows"]:
            self._add_window(a, b)
        found = data["found"]
        names = []
        if found["syscfg"]:
            names.append("syscfg.lst")
        if found["memo"]:
            names.append("MEMO.lst")
        if found["time"]:
            names.append("TIMCTRL.LST")
        self.card_note.setText("已读取 " + ("、".join(names) if names else "空文件夹，写入时会新建三个文件"))

    def _add_window(self, start="2017-02-01-00-00", end="2017-02-01-01-00"):
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, QtWidgets.QTableWidgetItem(start))
        self.table.setItem(row, 1, QtWidgets.QTableWidgetItem(end))

    def _del_window(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.table.removeRow(r)

    def _collect(self):
        syscfg = {
            "rate": self.rate.currentText(),
            "length": str(self.length.value()),
            "startup": self.startup.currentText(),
            "gps": self.gps.currentText(),
            "link": self.link_mode.currentText(),
            "level": f"{self.level.value():g}",
            "length_kind": self._length_kind,
            "gps_interval": str(self.gps_interval.value()),
        }
        memo = {
            "loc": self.loc.text().strip(),
            "sta": self.sta.text().strip(),
            "net": self.net.text().strip(),
        }
        windows = []
        for r in range(self.table.rowCount()):
            a = self.table.item(r, 0)
            b = self.table.item(r, 1)
            windows.append(((a.text() if a else "").strip(), (b.text() if b else "").strip()))
        return syscfg, memo, windows

    def write_folder(self):
        folder = self.folder.text().strip()
        if not folder:
            QtWidgets.QMessageBox.warning(self, "写入配置", "请先选择内存卡或文件夹。")
            return
        syscfg, memo, windows = self._collect()
        errors = check_values(syscfg, memo, windows)
        if errors:
            QtWidgets.QMessageBox.warning(self, "写入配置", "\n".join(errors))
            return
        ans = QtWidgets.QMessageBox.question(
            self, "写入配置",
            "将写入 syscfg.lst、MEMO.lst、TIMCTRL.LST。\n仪器重启或重新开始采集后才会生效。")
        if ans != QtWidgets.QMessageBox.Yes:
            return
        try:
            write_card(folder, syscfg, memo, windows, self._extras)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "写入配置", str(exc))
            return
        self.card_note.setText("已写入。重启仪器后生效。")
