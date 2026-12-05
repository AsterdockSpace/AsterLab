from __future__ import annotations

import argparse
import os
from . import i18n
from .i18n import tr


def main():
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    # The language is chosen before the help is written in it.
    early=argparse.ArgumentParser(add_help=False);early.add_argument("--lang")
    language=early.parse_known_args()[0].lang
    if language in i18n.LANGUAGES:os.environ[i18n.ENV]=i18n.use(language)
    parser=argparse.ArgumentParser(description=tr("WormLab 离线尺蠖机器人实验台"))
    parser.add_argument("--lang",choices=tuple(i18n.LANGUAGES),help=tr("界面语言：zh 为中文（默认），en 为英文；也可用环境变量 WORMLAB_LANG 设定，或在窗口顶栏切换"))
    parser.add_argument("--smoke-gui",action="store_true",help=tr("运行真实窗口并自动验证双向演示与同步录制"))
    parser.add_argument("--acceptance",action="store_true",help=tr("运行离线自动验收并保存报告"))
    parser.add_argument("--export-episode",help=tr("校验指定片段并导出 NPZ"))
    args=parser.parse_args()
    if args.acceptance:
        from .acceptance import run
        return run()
    if args.export_episode:
        from .recording import export_npz
        print(export_npz(args.export_episode));return 0
    from .qt_runtime import prepare_qt_plugins
    prepare_qt_plugins()
    from .workbench import run
    return run(smoke=args.smoke_gui)


if __name__=="__main__":
    raise SystemExit(main())
