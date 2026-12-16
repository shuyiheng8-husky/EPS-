# EPS 地震仪数据分析

一款面向 EPS 便携式宽频带地震仪的 Windows 桌面软件，集仪器调试、数据读取、信号处理、科研分析和结果导出于一体。

- 当前版本：`1.0.0`
- 图形界面：PyQt5 + pyqtgraph
- 数据处理：NumPy + SciPy + ObsPy
- 许可证：[MIT](LICENSE)

![EPS 地震仪数据分析主界面](docs/ui_baseline_main.png)

## 主要功能

### 数据读取与管理

- 读取 MiniSEED、MSD 和 SAC 地震波形文件。
- 支持直接拖入文件或整个仪器存储卡文件夹。
- 自动识别同目录下的 `.LOG` 与 `DATAFILE.LST`。
- 按台站、位置码和采样率区分记录，支持多台站数据。
- 对超长记录使用分块处理与内存映射，减少一次性内存占用。
- 使用 SQLite 建立文件索引，并保留数据缺口和通道冲突信息。

### 波形与信号分析

- 三分量波形显示、缩放、平移和时间轴切换。
- 原始计数、速度、位移和加速度等物理量转换。
- 仪器响应、去趋势、滤波及连续段处理。
- 加速度功率谱密度，并可叠加 NLNM／NHNM 全球噪声模型。
- 时频谱、STA/LTA 事件检测与事件定位跳转。
- H/V 谱比、Konno–Ohmachi 平滑和 SESAME 判据。
- 数据质量控制、震相拾取、模板匹配、走时、定位、PPSD 等科研工具。

### 仪器调试

- 通过串口或蓝牙对应的 COM 口连接仪器。
- 读取和写入 `syscfg.lst`、`MEMO.lst`、`TIMCTRL.LST` 等配置。
- 查看仪器回传状态，并提供配置写入失败时的回滚处理。
- 内置 [EPS 系列说明书](epsapp/assets/EPS系列说明书.pdf)。

### 结果导出

- 按连续段或指定时间范围导出 SAC。
- 导出当前图像为 PNG。
- 导出分析结果为 CSV。
- 生成 HTML 分析报告。

## 运行环境

源码和打包配置主要面向 **64 位 Windows**。建议使用 Python 3.12，并在项目目录内创建独立虚拟环境。

运行依赖：

- `numpy`
- `scipy`
- `PyQt5`
- `pyqtgraph`
- `obspy`
- `pyserial`

测试依赖为 `pytest`，打包还需要 `PyInstaller` 和 Inno Setup。

## 快速开始

以下命令适用于 Windows PowerShell 或命令提示符。

### 1. 克隆仓库

```bash
git clone https://github.com/shuyiheng8-husky/EPS-.git
cd EPS-
```

### 2. 创建虚拟环境并安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install numpy scipy PyQt5 pyqtgraph obspy pyserial
```

### 3. 启动程序

```powershell
.\.venv\Scripts\python.exe run.py
```

也可以在启动时直接传入一个或多个数据文件、文件夹：

```powershell
.\.venv\Scripts\python.exe run.py "D:\EPS数据\台站01"
```

启动后，可通过左上角“打开”按钮选择数据，或直接把文件、文件夹拖入窗口。

## 基本使用

1. **打开数据**：选择 MiniSEED、MSD、SAC 文件，或整个仪器存储卡目录。
2. **选择分析范围**：切换台站和记录段，按需调整物理量、仪器参数与滤波频带。
3. **应用参数**：点击“应用并刷新波形”，再进入频谱、时频谱、事件检测或 H/V 页面计算。
4. **检查结果**：在“分析报告”和“科研 → 质控”中检查缺口、缺失分量及其他质量问题。
5. **导出结果**：通过“文件”菜单导出 SAC、PNG、CSV 或 HTML 报告。

更多界面操作说明见程序内“帮助 → 使用说明”。

## 运行测试

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q tests
```

测试覆盖数据缺口、缺失分量、通道冲突、物理量转换、H/V、重采样、模板匹配、定位和仪器配置回滚等行为。

科学计算相关的修改应附带可重复的测试或真实数据对照。不要为了迁就旧实现而放宽科学不变量的断言；没有实机或指定规模数据时，不应把对应项目标记为已验证。

## 打包与安装包

### PyInstaller

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller
.\.venv\Scripts\pyinstaller.exe --noconfirm "EPS数据分析.spec"
```

默认输出到：

```text
dist/EPS数据分析/
```

项目采用 **onedir** 模式。分发时必须保留整个目录及 `_internal` 内容，不能只复制 `EPS数据分析.exe`。仓库 `dist` 中仅保留了少量已跟踪文件，并不代表完整可运行的发布目录。

### Inno Setup

- `installer/setup.iss`：打包 `dist/EPS数据分析/`。
- `installer/setup-lite.iss`：打包 `dist-lite/EPS数据分析/`。

轻量安装包可先执行：

```powershell
.\.venv\Scripts\pyinstaller.exe --noconfirm --distpath dist-lite "EPS数据分析.spec"
```

然后使用 Inno Setup 编译对应脚本。轻量配置会排除部分科研计算依赖，发布前必须逐项验证安装版功能，不能仅凭打包成功认定全部功能可用。

## 项目结构

```text
EPS-/
├─ run.py                  # 开发调试入口
├─ epsapp/
│  ├─ main.py              # 主窗口、菜单和页面协调
│  ├─ core.py              # 数据读取、预处理和核心分析
│  ├─ longrec.py           # 长记录分块、内存映射与增量计算
│  ├─ research.py          # 科研算法
│  ├─ worktabs.py          # 科研工作台页面
│  ├─ instrument.py        # 串口通信与仪器配置
│  ├─ archive.py           # SQLite 文件索引与缓存
│  ├─ tabs.py              # 波形、频谱、事件和 H/V 等页面
│  ├─ widgets.py           # 通用界面组件
│  ├─ kit/                 # 可独立测试的算法与 ObsPy 适配器
│  ├─ native/              # 原生 C 源码与 Windows DLL
│  ├─ assets/              # 图标和仪器说明书
│  └─ cmaps/               # 色标库
├─ tests/                  # 自动化测试
├─ docs/                   # 架构、功能状态、路线图和界面基线
├─ installer/              # Inno Setup 安装包脚本
└─ EPS数据分析.spec         # PyInstaller 配置
```

## 科学结果与已知限制

- 数据缺口使用 `NaN` 表示，不应被解释为实测零值或连续观测。
- H/V 覆盖层厚度依赖调用者给定的剪切波速度 `Vs`，属于情景估算，不是反演结果。
- H/V 结果尚未完成与 Geopsy 或 hvsrpy 的同参数系统对照。
- 震相拾取的跨台站持久化、部分走时与定位工作流仍不完整。
- SAC 按原始连续段导出的行为仍需继续完善。
- 实机串口通信、配置写入和固件操作需要在真实仪器上再次验证。
- 100 GB 规模数据全流程尚未完成实测，不应据此承诺性能和内存占用。

详细状态以 [功能状态](docs/FEATURE_STATUS.md)、[架构审查](docs/ARCHITECTURE_AUDIT.md) 和 [后续开发顺序](docs/DEVELOPMENT_ROADMAP.md) 为准。

## 相关文档

- [界面基线](docs/UI_BASELINE.md)
- [EPS 故障及使用](EPS故障及使用.txt)
- [EPS 固件更新升级](EPS固件更新升级.txt)

## 贡献

欢迎提交问题、修复和测试。建议遵循以下原则：

1. 科学算法与界面修改分离，优先保证数据处理行为可重复。
2. 修改核心算法时同步补充或更新测试。
3. 不使用合成演示结果冒充实测结果。
4. 对尚未完成的实机、大数据量或第三方软件对照验证作明确说明。
5. 功能状态发生变化时，同步更新 `docs/FEATURE_STATUS.md`。

## 许可证

本项目采用 [MIT License](LICENSE)。版权归 EPS Analyzer contributors 所有。
