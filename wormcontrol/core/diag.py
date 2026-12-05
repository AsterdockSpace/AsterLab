"""滚动诊断日志（``local/wormcontrol/logs/can_diag.log``）。

真机教训：这个文件曾经无限追加，跑到 **40 MB / 17 万行**，光写日志就把收发拖慢。
所以这里从第一行代码起就是滚动日志：单片 8 MB，保留 2 片，最老的一片自动删除。

**第三代换了落地位置**：不再写"包目录旁"，而是写用户数据目录（:mod:`wormcontrol.paths`）。
原因见 `paths` 模块 docstring —— Windows 上程序常被放进只读的 Program Files，
往包目录写日志会 `PermissionError`，而异常在收发线程里被吞掉时，表现就是
"诊断日志莫名其妙是空的"。

对外只有两个入口：

- :func:`diag_log` / :data:`diag` —— 写一行（``%`` 风格占位符，惰性格式化）；
- :func:`diag_log_path` —— 日志文件路径（界面/文档要显示给用户看）。

写日志失败绝不能影响收发：所有异常都在内部吞掉并降级到标准 logging。
"""

from __future__ import annotations

import logging
import logging.handlers
import threading
from pathlib import Path
from typing import Optional

_LOGGER = logging.getLogger(__name__)

LOG_NAME = "can_diag.log"
"""诊断日志文件名（与 README 里写给用户的路径一致）。"""

MAX_BYTES = 8 * 1024 * 1024
BACKUP_COUNT = 2

_MAX_WRITE_FAILURES = 3
"""连续写失败这么多次就彻底停用文件日志（见 :meth:`DiagLog.write`）。"""


class DiagLog:
    """滚动诊断日志句柄（线程安全、懒加载、失败自降级）。"""

    def __init__(
        self,
        path: Path,
        *,
        max_bytes: int = MAX_BYTES,
        backup_count: int = BACKUP_COUNT,
        logger_name: str = "wormcontrol.can_diag",
    ) -> None:
        self._path = Path(path)
        self._max_bytes = int(max_bytes)
        self._backup_count = int(backup_count)
        self._logger_name = logger_name
        self._logger: Optional[logging.Logger] = None
        self._lock = threading.Lock()
        self._failures = 0
        self._disabled = False

    @property
    def path(self) -> Path:
        return self._path

    # ---- 内部 ----
    def _resolve(self) -> logging.Logger:
        with self._lock:
            if self._logger is not None:
                return self._logger
            log = logging.getLogger(self._logger_name)
            log.setLevel(logging.INFO)
            log.propagate = False
            if not log.handlers:
                # 目录可能还不存在（首次运行 / 换机器）：先建，建不出来就让下面的
                # RotatingFileHandler 抛给 write() 的统一兜底，不影响收发。
                try:
                    self._path.parent.mkdir(parents=True, exist_ok=True)
                except OSError:
                    pass
                handler = logging.handlers.RotatingFileHandler(
                    self._path,
                    maxBytes=self._max_bytes,
                    backupCount=self._backup_count,
                    encoding="utf-8",
                )
                handler.setFormatter(
                    logging.Formatter(
                        "%(asctime)s.%(msecs)03d %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S",
                    )
                )
                log.addHandler(handler)
            self._logger = log
            return log

    # ---- 对外 ----
    def write(self, message: str, *args: object) -> None:
        """写一行；任何异常都不得向外冒。

        **失败 N 次后彻底放弃写文件**：没权限/磁盘满时 RotatingFileHandler 会每次
        都抛一次，若每次都 `logger.exception`，一条日志变两行、越滚越多（沙箱里实测
        刷了几百行）。放弃之后静默走标准 logging，只留第一条提示。
        """
        if self._disabled:
            return
        try:
            self._resolve().info(message, *args)
        except Exception:  # pragma: no cover - 磁盘满/权限等极端情况
            self._failures += 1
            if self._failures == 1:
                _LOGGER.warning("写诊断日志失败，之后不再尝试：%s", self._path)
            if self._failures >= _MAX_WRITE_FAILURES:
                self._disabled = True

    def clear(self) -> None:
        """清空日志（测试用；不删备份）。"""
        try:
            self._path.write_text("", encoding="utf-8")
        except Exception:  # pragma: no cover
            _LOGGER.exception("清空诊断日志失败：%s", self._path)


_DEFAULT_PATH = Path(__file__).resolve().parents[1] / LOG_NAME


def _default_log_path() -> Path:
    """默认日志路径：用户数据目录（``paths.diag_log_path()``）。

    延迟到调用时再算，并且**在 paths 出任何问题时回退到包目录**：
    import 期就把路径定死的话，测试里改 ``WORMCONTROL_DATA_DIR`` 就晚了。
    """
    try:
        from wormcontrol import paths

        return paths.diag_log_path()
    except Exception:  # pragma: no cover - paths 不该失败，失败也不能拖垮日志
        return _DEFAULT_PATH


diag = DiagLog(_default_log_path())
"""默认诊断日志（用户数据目录；失败才退回包目录）。"""


def diag_log_path() -> Path:
    """诊断日志的绝对路径。"""
    return diag.path


def diag_log(message: str, *args: object) -> None:
    """写一行到诊断日志（模块级便捷函数）。"""
    diag.write(message, *args)
