from __future__ import annotations

import argparse
import os


def main():
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    parser=argparse.ArgumentParser(description="WormLab 离线尺蠖机器人实验台")
    parser.add_argument("--smoke-gui",action="store_true",help="运行真实窗口并自动验证双向演示与同步录制")
    parser.add_argument("--acceptance",action="store_true",help="运行离线自动验收并保存报告")
    parser.add_argument("--export-episode",help="校验指定片段并导出 NPZ")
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
