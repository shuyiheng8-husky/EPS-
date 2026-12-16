"""开发调试入口：python run.py [数据文件或文件夹...]"""
from epsapp import configure_qt_plugins


configure_qt_plugins()

from epsapp.main import main  # noqa: E402

if __name__ == "__main__":
    main()