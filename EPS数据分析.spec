# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_submodules, copy_metadata, collect_data_files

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
# PyInstaller statically sees scipy.signal but intentionally keeps the plotting app
# free from optional scientific research algorithms and optimizer stacks.
hiddenimports += collect_submodules(
    'scipy.signal', filter=lambda name: '.tests' not in name and not name.endswith('.setup')
)


a = Analysis(
    ['run.py'],
    pathex=['.'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['matplotlib', 'torch', 'torchaudio', 'torchvision', 'cv2', 'sklearn',
              'scipy.cluster', 'scipy.datasets', 'scipy.differentiate', 'scipy.fftpack',
              'scipy.integrate', 'scipy.interpolate', 'scipy.io.arff', 'scipy.io.matlab',
              'scipy.ndimage', 'scipy.odr', 'scipy.optimize', 'scipy.signal._upfirdn_apply',
              'scipy.spatial', 'scipy.special', 'scipy.sparse', 'scipy.stats', 'scipy.tests',
              'obspy.clients', 'obspy.imaging', 'obspy.realtime', 'obspy.scripts',
              'obspy.taup', 'obspy.io.ah', 'obspy.io.arclink', 'obspy.io.cmtsolution',
              'obspy.io.cnv', 'obspy.io.css', 'obspy.io.csv', 'obspy.io.cybershake',
              'obspy.io.dmx', 'obspy.io.focmec', 'obspy.io.gcf', 'obspy.io.gse2',
              'obspy.io.hypodd', 'obspy.io.iaspei', 'obspy.io.kml', 'obspy.io.nied',
              'obspy.io.nlloc', 'obspy.io.ndk', 'obspy.io.pdas', 'obspy.io.pde',
              'obspy.io.quakeml', 'obspy.io.reftek', 'obspy.io.rg16', 'obspy.io.segy',
              'obspy.io.seisan', 'obspy.io.seiscomp', 'obspy.io.sh', 'obspy.io.shapefile',
              'obspy.io.stationtxt', 'obspy.io.win', 'obspy.io.wav', 'obspy.io.xseed',
              'obspy.io.y', 'obspy.io.zmap'],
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
