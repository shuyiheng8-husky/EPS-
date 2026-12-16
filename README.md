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
- 内置 EPS 响应，也支持 StationXML、RESP／SEED 和 SAC PZ 外部响应；按台站、通道和绝对时间严格匹配，频响可检查。
- GPS／时钟日志诊断、显式单位的钟漂估计，以及不改原文件的整体时间偏移副本。
- 缺口、恒值、尖峰、超量程和阶跃候选扫描；质量区段同步到波形，短尖峰修复、阶跃校正和陷波均使用副本。
- 去趋势、滤波及连续段处理；N/E→R/T 坐标旋转、分量相关与 RMS 诊断。
- 可保存／载入的批处理模板、输入来源与可选 SHA-256 摘要、失败续跑、断点跳过和逐连续段 SAC 导出。
- 加速度功率谱密度，并可叠加 NLNM／NHNM 全球噪声模型。
- 时频谱、STA/LTA 事件检测与事件定位跳转。
- 可选的 SeisBench 机器学习拾取：EQTransformer 事件检测与 P/S 到时，或 PhaseNet P/S 到时；显示概率、置信度和波形标记。
- 事件与震相人工复核：接受、拒绝、删除、修改到时，保存原值、审核历史和复核 JSON。
- 多台站结果按绝对时间在可配置时间窗内关联；支持以人工参考到时评估 P/S 拾取并扫描置信度阈值。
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
- 导出分析结果为 CSV，保留事件审核状态、原到时和人工修改标识。
- 导出人工复核、事件关联、异常候选和参考评估结果。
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

机器学习拾取为可选功能，另外需要 CPU 版 `torch` 与 `seisbench==0.13.0`。不安装这些依赖时，STA/LTA 和其他基础分析仍可使用。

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
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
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

### 可选：安装机器学习拾取依赖

以下命令只写入项目的 `.venv`，不会安装到系统 Python：

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install seisbench==0.13.0
```

进入“事件检测”，将“方法”改为“机器学习拾取（SeisBench）”，选择 EQTransformer 或 PhaseNet，设置 P、S 和事件概率阈值后开始运行：

- 两种模型都使用 `INSTANCE` 预训练权重，首次运行需联网下载，之后使用 SeisBench 本地缓存。
- 输入为当前分析范围内 Z/N/E 同时有效的原始计数副本；模型自动重采样到 100 Hz 并归一化，不使用 STA/LTA 的分量和频带参数。
- EQTransformer 输出事件区间、P/S 到时及概率曲线；PhaseNet 只输出 P/S 到时及概率曲线。
- 缺口与缺失分量不会被填成实测零值。EQTransformer 的连续段至少 60 秒，PhaseNet 至少 30 秒，过短段会明确跳过。
- 双击结果行可跳到波形页；事件区间与 P/S 竖线会同步显示，报告和 CSV 中保留模型名称、权重及置信度。
- 结果表支持接受、拒绝、删除和修改 P/S 到时。“保存复核 JSON”会保留原始到时和审核历史，但不重复存储大型概率曲线。

## 数据处理工作台

主界面“数据处理”页集中提供以下功能，也可从“数据”或“信号处理”菜单进入：

1. **响应与时钟**：选择外部响应后点击“应用到当前处理”。StationXML／RESP 会严格匹配 NSLC 和响应历元；主处理与科研 PPSD 共用同一 StationXML。SAC PZ 可用于主处理，但不能冒充 PPSD 所需的完整台站元数据。日志扫描只陈述能由数据证明的问题；`Clk_Err` 单位必须由用户明确选择，拟合钟漂不会自动修改时间轴。
2. **异常与质量**：扫描当前分析范围并同步显示质量区段。只有人工选中的短尖峰才可线性插值，原始 `NaN` 缺口绝不补零或外插。阶跃校正、陷波和整体时间偏移都生成工作副本，不覆盖原始文件。
3. **坐标与分量**：输入有实测或目录来源的反方位角，将当前范围内的 N/E 转为 R/T，可导出 R/T SAC；缺口的范围必须先收窄。分量相关和 RMS 比仅作检查线索，不自动翻转极性或归一化。
4. **批处理模板**：添加多个文件／文件夹和输出目录，保存或载入 JSON 模板。模板包含全部处理参数、异常修复、陷波和导出设置。输出包含质量表、异常表、处理参数、来源摘要和完成标识；输入或模板变化时不会误跳过旧结果。
5. **关联与评估**：各台站最近一次事件结果按 `记录起点 + 相对秒` 转为绝对时间后关联，同一簇中同一台站最多占一席。PhaseNet 没有事件输出时才使用 P 候选作锚点并明确标记。人工参考 CSV 使用 `phase,time` 两列，`time` 为相对当前记录起点的秒；评估按同震相、容差内一一匹配，输出 TP／FP／FN、精确率、召回率、F1 和到时残差。

## 基本使用

1. **打开数据**：选择 MiniSEED、MSD、SAC 文件，或整个仪器存储卡目录。
2. **选择分析范围**：切换台站和记录段，按需调整物理量、仪器参数与滤波频带。
3. **应用参数**：点击“应用并刷新波形”，再进入频谱、时频谱、事件检测或 H/V 页面计算。
4. **数据处理**：在“数据处理”页核查响应、时钟和异常，按需执行坐标旋转或批处理。
5. **检查与复核**：在“分析报告”和“数据处理 → 异常与质量”中检查质量问题；在“事件检测”中审核事件和到时。
6. **导出结果**：通过“文件”菜单导出 SAC、PNG、CSV 或 HTML 报告，并在相应工作台导出复核、关联或评估 JSON。

更多界面操作说明见程序内“帮助 → 使用说明”。

## 运行测试

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q tests
```

当前完整回归为 **74 passed，1 skipped**。测试覆盖数据缺口、缺失分量、通道冲突、物理量转换、外部响应历元、时钟与异常处理、批处理断点、SAC 连续段、坐标旋转、多台站关联、一一匹配评估、H/V、重采样、模板匹配、定位和仪器配置回滚等行为。`tests/test_ml_pick.py` 使用模拟后端检查 SeisBench 接口适配、时间映射和缺口策略，不加载真实模型，也不构成模型精度验证。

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

如需保留现有版本并单独构建机器学习版：

```powershell
.\.venv\Scripts\pyinstaller.exe --noconfirm --clean --distpath dist-ml --workpath build-ml "EPS数据分析.spec"
```

其输出为 `dist-ml/EPS数据分析/`。直接运行其中的 `EPS数据分析.exe` 前，必须保留同目录和 `_internal` 的全部内容。

打包环境已安装 `torch` 和 `seisbench` 时，配置会包含机器学习运行库；未安装时会构建不含 ML 的轻量版本。包含 CPU 版 Torch 后，目录和安装包体积会明显增加。模型权重默认不随安装包附带，首次运行仍需联网下载；发布前必须实际测试权重下载与一次真实推理。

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
│  ├─ ml_pick.py           # 可选 SeisBench 事件检测与 P/S 拾取
│  ├─ dataproc.py          # 响应、时钟、异常、陷波与坐标旋转
│  ├─ pipeline.py          # 可复现批处理模板、来源摘要与连续段导出
│  ├─ review.py            # 多台站关联、人工复核序列化与参考评估
│  ├─ datatab.py           # 数据处理工作台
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
- EQTransformer／PhaseNet 的结果是待审核候选。INSTANCE 权重并非针对 EPS 仪器或本地台站训练，未完成本地标注数据集对照前不承诺拾取精度与召回率；CPU 上处理长记录会明显耗时。
- H/V 覆盖层厚度依赖调用者给定的剪切波速度 `Vs`，属于情景估算，不是反演结果。
- H/V 结果尚未完成与 Geopsy 或 hvsrpy 的同参数系统对照。
- 多台站事件关联是时间窗候选聚类，不替代震源定位；台站结果和审核历史当前只保存在本次运行内存中，手动导出的复核 JSON 尚未实现重新导入，重启后需重新检测或拾取。
- 参考评估只反映用户提供的标注范围；没有独立本地人工目录时不能给出本地模型精度。自动关联也不能修正未知台站时钟误差。
- `Clk_Err` 和 GPS 字段的含义仍需真实仪器日志与说明书核实；没有实机资料时不宣称自动钟漂校正已经验证。
- 交互式时间／异常修正会保留共享原始数据到换文件或关闭程序，超大记录的副本内存占用尚未完成 100 GB 规模实测。
- 批处理已按连续段导出处理后 SAC；传统“导出 SAC”仍用于原始记录，两者单位与用途不同。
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
