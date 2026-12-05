"""Build the release packages: one for Windows, one for macOS and Linux.

Both are source packages. They hold the same application; they differ in the
scripts that set it up and start it. The user installs Python and runs the
setup script once, which needs the network; after that the application runs
offline. Nothing bound to this machine goes in: no virtual environment, no
local settings, no outputs other than the acceptance report.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import zipfile

from wormlab import __version__
from wormlab.cli import ROOT
from wormlab.i18n import tr

# What a package holds, of the files the repository keeps or would keep.
DIRECTORIES = ("wormlab", "wormcontrol", "config", "scenes", "assets", "docs", "tests", "tools", ".agents")
FILES = (
    "README.md",
    "AGENTS.md",
    "requirements.txt",
    "requirements-lock.txt",
    "requirements-tools.txt",
    "requirements-train.txt",
)
REPORT = "outputs/acceptance_report.json"
MANIFEST = "MANIFEST.sha256.json"
PLATFORMS = {
    # name: (archive suffix, launch scripts)
    "windows": (".zip", ("SETUP.bat", "START.bat", "START_WORMCONTROL.bat", "CHECK.bat")),
    "macos-linux": (".tar.gz", ("setup.sh", "start.sh", "start_wormcontrol.sh", "check.sh")),
}

_EXCLUDED_DIR_NAMES = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
_EXCLUDED_FILE_NAMES = frozenset({".DS_Store", "Thumbs.db", "Desktop.ini"})
_EXCLUDED_SUFFIXES = (".pyc", ".pyo", ".pyd")
_EXCLUDED_REL_PREFIXES = ("assets/imported/", "docs/技术方案/")


def _is_kept_relpath(rel: str) -> bool:
    if not rel:
        return False
    if rel in FILES:
        return True
    parts = rel.split("/")
    if parts[0] not in DIRECTORIES:
        return False
    if any(part in _EXCLUDED_DIR_NAMES for part in parts[:-1]):
        return False
    fname = parts[-1]
    if fname in _EXCLUDED_FILE_NAMES or fname.endswith(_EXCLUDED_SUFFIXES):
        return False
    if rel.startswith(_EXCLUDED_REL_PREFIXES):
        return False
    return True


def _fallback_kept_files(base: Path) -> list[str]:
    manifest_file = base / MANIFEST
    if manifest_file.is_file():
        try:
            manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(manifest_data, dict):
                return sorted(
                    name
                    for name in manifest_data
                    if isinstance(name, str) and _is_kept_relpath(name) and (base / name).is_file()
                )
        except (OSError, ValueError):
            pass

    found: list[str] = []
    for fname in FILES:
        if (base / fname).is_file():
            found.append(fname)
    for dname in DIRECTORIES:
        top_dir = base / dname
        if not top_dir.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(top_dir):
            dirnames[:] = [
                d
                for d in dirnames
                if d not in _EXCLUDED_DIR_NAMES
                and f"{Path(dirpath, d).relative_to(base).as_posix()}/" not in _EXCLUDED_REL_PREFIXES
            ]
            rel_dir = Path(dirpath).relative_to(base)
            for fname in filenames:
                if fname in _EXCLUDED_FILE_NAMES or fname.endswith(_EXCLUDED_SUFFIXES):
                    continue
                full = Path(dirpath) / fname
                if not full.is_file():
                    continue
                rel = (rel_dir / fname).as_posix()
                if _is_kept_relpath(rel):
                    found.append(rel)
    return sorted(set(found))


def kept_files(root: Path | None = None) -> list[str]:
    """Files under version control or new and not ignored, as they stand in the working tree."""
    base = ROOT if root is None else Path(root)
    if (base / ".git").exists():
        try:
            listed = subprocess.run(
                ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                cwd=base,
                capture_output=True,
                check=True,
            ).stdout
            names = [name for name in listed.decode("utf-8").split("\0") if name and (base / name).is_file()]
            return sorted(name for name in names if name in FILES or name.split("/")[0] in DIRECTORIES)
        except (OSError, subprocess.SubprocessError):
            pass
    return _fallback_kept_files(base)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build():
    report = json.loads((ROOT / REPORT).read_text(encoding="utf-8"))
    if not report["success"] or report.get("version") != __version__:
        raise RuntimeError("只有当前版本验收通过的构建才能打包")
    common = kept_files()
    release = ROOT / "release" / "wormlab"
    release.mkdir(parents=True, exist_ok=True)
    top = f"WormLab-{__version__}"
    built = []
    for platform, (suffix, scripts) in PLATFORMS.items():
        names = sorted([*common, *scripts, REPORT])
        contents = {name: (ROOT / name).read_bytes() for name in names}
        manifest = json.dumps({name: digest(data) for name, data in contents.items()}, ensure_ascii=False, indent=2).encode("utf-8")
        contents[MANIFEST] = manifest
        archive = release / f"{top}-{platform}{suffix}"
        if suffix == ".zip":
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
                for name, data in contents.items():
                    bundle.writestr(f"{top}/{name}", data)
            with zipfile.ZipFile(archive) as bundle:
                if bundle.testzip() is not None:
                    raise RuntimeError("压缩包完整性检查未通过")
                stored = {name: bundle.read(f"{top}/{name}") for name in contents}
        else:
            with tarfile.open(archive, "w:gz") as bundle:
                for name, data in contents.items():
                    member = tarfile.TarInfo(f"{top}/{name}")
                    member.size = len(data)
                    # The launch scripts are run as they are unpacked.
                    member.mode = 0o755 if name in scripts else 0o644
                    member.mtime = int((ROOT / name).stat().st_mtime) if name != MANIFEST else int(time.time())
                    bundle.addfile(member, io.BytesIO(data))
            with tarfile.open(archive) as bundle:
                stored = {name: bundle.extractfile(f"{top}/{name}").read() for name in contents}
                modes = {name: bundle.getmember(f"{top}/{name}").mode for name in scripts}
            if any(mode & 0o111 == 0 for mode in modes.values()):
                raise RuntimeError("启动脚本没有可执行权限")
        if any(digest(stored[name]) != digest(data) for name, data in contents.items()):
            raise RuntimeError("压缩包内容与清单不符")
        built.append(
            {
                "platform": platform,
                "archive": archive.relative_to(ROOT).as_posix(),
                "files": len(contents),
                "bytes": archive.stat().st_size,
                "sha256": digest(archive.read_bytes()),
            }
        )
    print(json.dumps({"version": __version__, "packages": built}, ensure_ascii=False, indent=2))
    return built


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=tr("构建 WormLab 发布源码包 (.zip 与 .tar.gz)"))
    parser.add_argument("--dry-run", action="store_true", help=tr("打印待打包文件数与校验状态并退出"))
    parser.add_argument("--list-files", action="store_true", help=tr("列出全部待打包文件并退出"))
    args = parser.parse_args(argv)
    if args.dry_run or args.list_files:
        files = kept_files()
        report_file = ROOT / REPORT
        has_report = report_file.is_file()
        payload = {
            "version": __version__,
            "dry_run": True,
            "files_count": len(files),
            "has_acceptance_report": has_report,
            "status": "ok",
        }
        if args.list_files:
            payload["files"] = files
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
