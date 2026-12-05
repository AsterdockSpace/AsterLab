"""wormcontrol 的测试环境：离屏 Qt、假手柄、临时数据目录。

界面测试会建主窗口，急停和记点会让手柄震动。默认值保证跑测试时不弹窗口、不碰插着的
真手柄，也不往 ``local/wormcontrol/`` 写日志。显式设了环境变量的以环境变量为准。

整个目录在一个进程里跑时，界面测试留下的 Qt 对象要在主线程回收。否则它们会留到后面
的会话测试里，由总线线程触发的垃圾回收来释放，Qt 对象在非界面线程释放会让进程崩溃。
"""
import gc
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("WORMCONTROL_GAMEPAD", "fake")


@pytest.fixture(scope="session", autouse=True)
def wormcontrol_data_dir(tmp_path_factory):
    if "WORMCONTROL_DATA_DIR" in os.environ:
        yield
        return
    os.environ["WORMCONTROL_DATA_DIR"] = str(tmp_path_factory.mktemp("wormcontrol-data"))
    yield
    del os.environ["WORMCONTROL_DATA_DIR"]


@pytest.fixture(autouse=True)
def release_qt_objects_on_the_main_thread():
    yield
    gc.collect()
    from PySide6.QtCore import QCoreApplication, QEvent

    if QCoreApplication.instance() is not None:
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
