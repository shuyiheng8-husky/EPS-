# -*- mode: python ; coding: utf-8 -*-
import importlib.util
import os

from PyInstaller.utils.hooks import collect_submodules, copy_metadata, collect_data_files
from PyInstaller.utils.hooks import qt as _qt_hooks


# PyQt5 的 QLibraryInfo 在部分中文 Windows 路径下会返回字面量 "??"。
# PyInstaller 默认因此找不到 Qt 插件；根据真实包路径修正其延迟加载的位置信息。
def _patch_qt5_unicode_paths():
    original = _qt_hooks.QtLibraryInfo._load_qt_info

    def load_qt_info(self):
        original(self)
        if self.namespace != 'PyQt5' or not self.version:
            return
        prefix = self.package_location / 'Qt5'
        replacements = {
            'PrefixPath': prefix,
            'BinariesPath': prefix / 'bin',
            'LibrariesPath': prefix / 'lib',
            'PluginsPath': prefix / 'plugins',
            'TranslationsPath': prefix / 'translations',
            'Qml2ImportsPath': prefix / 'qml',
            'DataPath': prefix,
        }
        for key, path in replacements.items():
            if key in self.location and not os.path.isdir(self.location[key]):
                self.location[key] = path
        self.qt_inside_package = True
        self.qt_lib_dir = prefix / 'bin'

    _qt_hooks.QtLibraryInfo._load_qt_info = load_qt_info


_patch_qt5_unicode_paths()

datas = [('epsapp/cmaps', 'cmaps'), ('epsapp/assets/app_icon.png', 'assets'), ('epsapp/assets/app_icon.ico', 'assets'), ('epsapp/assets/geohub.png', 'assets'), ('epsapp/assets/EPS系列说明书.pdf', 'assets')]
binaries = [('epsapp/native/eps_native.dll', 'native')]
hiddenimports = ['serial', 'serial.tools.list_ports']
# Ship the runtime code the application imports, not the upstream libraries' tests,
# demos, notebooks, and sample recordings. ObsPy waveform I/O only needs MSEED and SAC.
datas += collect_data_files('obspy', excludes=['**/tests/**', '**/test/**', '**/data/**'])
datas += copy_metadata('obspy')
hiddenimports += collect_submodules(
    'obspy',
    filter=lambda name: not any(part in name.split('.') for part in
        ('tests', 'data', 'scripts', 'imaging', 'clients', 'taup', 'ah', 'arclink', 'cmtsolution', 'cnv', 'css', 'csv', 'cybershake', 'dmx', 'focmec', 'gcf', 'gse2', 'hypodd', 'iaspei', 'kinemetrics', 'kml', 'ndk', 'nied', 'nlloc', 'pdas', 'pde', 'quakeml', 'reftek', 'rg16', 'segy', 'seisan', 'seiscomp', 'sh', 'shapefile', 'stationtxt', 'wav', 'win', 'xseed', 'y', 'zmap')),
)
for package in ('obspy.io.mseed', 'obspy.io.sac'):
    hiddenimports += collect_submodules(package, filter=lambda name: '.tests' not in name)
    datas += collect_data_files(package, excludes=['**/tests/**', '**/test/**'])
for package in ('obspy.lib', 'obspy.signal'):
    hiddenimports += collect_submodules(package, filter=lambda name: '.tests' not in name)
tmp_ret = collect_data_files('pyqtgraph', excludes=['**/tests/**', '**/examples/**'])
datas += tmp_ret
hiddenimports += collect_submodules(
    'pyqtgraph', filter=lambda name: not any(p in name.split('.') for p in ('tests', 'examples'))
)
# 保留 SciPy 各子模块之间的运行库依赖。scipy.signal/linalg 会按需加载
# sparse、special 等模块，不能只按顶层源码的 import 手工裁掉这些子模块。
hiddenimports += collect_submodules(
    'scipy.signal', filter=lambda name: '.tests' not in name and not name.endswith('.setup')
)

# 机器学习是可选项。安装了 SeisBench 与 Torch 的构建环境会生成完整 ML 版本；
# 未安装时仍能构建不含 ML 的轻量版本，STA/LTA 与其他分析不受影响。
INCLUDE_ML = (importlib.util.find_spec('seisbench') is not None
              and importlib.util.find_spec('torch') is not None)
if INCLUDE_ML:
    hiddenimports += collect_submodules(
        'seisbench', filter=lambda name: not any(p in name.split('.') for p in ('tests', 'test'))
    )
    datas += collect_data_files('seisbench', excludes=['**/tests/**', '**/test/**'])
    datas += copy_metadata('seisbench')
    datas += copy_metadata('torch')

excludes = ['matplotlib', 'torchaudio', 'torchvision', 'cv2', 'sklearn',
            'scipy.datasets', 'scipy.tests',
            'obspy.clients', 'obspy.imaging', 'obspy.realtime', 'obspy.scripts',
            'obspy.taup', 'obspy.io.ah', 'obspy.io.arclink', 'obspy.io.cmtsolution',
            'obspy.io.cnv', 'obspy.io.css', 'obspy.io.csv', 'obspy.io.cybershake',
            'obspy.io.dmx', 'obspy.io.focmec', 'obspy.io.gcf', 'obspy.io.gse2',
            'obspy.io.hypodd', 'obspy.io.iaspei', 'obspy.io.kml', 'obspy.io.nied',
            'obspy.io.nlloc', 'obspy.io.ndk', 'obspy.io.pdas', 'obspy.io.pde',
            'obspy.io.quakeml', 'obspy.io.reftek', 'obspy.io.rg16', 'obspy.io.segy',
            'obspy.io.seisan', 'obspy.io.seiscomp', 'obspy.io.sh', 'obspy.io.shapefile',
            'obspy.io.stationtxt', 'obspy.io.win', 'obspy.io.wav', 'obspy.io.xseed',
            'obspy.io.y', 'obspy.io.zmap']
if not INCLUDE_ML:
    excludes += ['seisbench', 'torch']


a = Analysis(
    ['run.py'],
    pathex=['.'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='EPS数据分析',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['epsapp/assets/app_icon.ico'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='EPS数据分析',
)
