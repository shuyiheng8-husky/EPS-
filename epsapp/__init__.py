"""EPS 应用包；在导入任何 Qt 模块前修正中文路径下的插件定位。"""
import os

__version__ = "1.0.0"


def configure_qt_plugins():
    """使用真实文件路径设置 Qt5 平台插件目录，避开 QLibraryInfo 乱码。"""
    import PyQt5

    package_dir = os.path.dirname(os.path.abspath(PyQt5.__file__))
    platforms = os.path.join(package_dir, "Qt5", "plugins", "platforms")
    configured = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", "")
    if os.path.isdir(platforms) and not os.path.isdir(configured):
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = platforms


# from epsapp.tabs import ... 和 python -m epsapp.main 也必须经过此配置。
configure_qt_plugins()
