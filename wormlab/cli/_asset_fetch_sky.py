"""Fetch the large source images the orbital sky is baked from.

The baked sky, assets/orbit_skybox.png, is all the application needs. These
sources are needed only to bake it again with tools/build_orbit_sky.py. They
are too large to version, so they are fetched from NASA and checked against
the hashes recorded here.
"""
from pathlib import Path
import hashlib
import sys
import urllib.request

from . import ROOT

# Path under assets/, where it comes from, its SHA-256 and its size in bytes.
SOURCES = {
    "earth/nasa_blue_marble_200412_21600.jpg": (
        "https://assets.science.nasa.gov/content/dam/science/esd/eo/images/bmng/bmng-topography-bathymetry/december/world.topo.bathy.200412.3x21600x10800.jpg",
        "3006c58b1272362db0a8c2df02dc07cea4b12dfe820b7dc4a159a075caf5d4d4", 29868040),
    "earth/nasa_black_marble_2016_3km.jpg": (
        "https://assets.science.nasa.gov/content/dam/science/esd/eo/images/imagerecords/144000/144898/BlackMarble_2016_3km.jpg",
        "230aac448ae68c358be433dd518888cccb3a85ccf66f7b44326441c324ad6725", 8106233),
    "space/nasa_deep_star_map_16k.jpg": (
        "https://svs.gsfc.nasa.gov/vis/a000000/a003800/a003895/starmap_16k.jpg",
        "4e6e4cc870f220cafa2534c3d3d86eeac509169ef7338223e9de8c354132eb37", 21594829),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch():
    for name, (url, expected, size) in SOURCES.items():
        path = ROOT / "assets" / name
        if path.is_file() and digest(path) == expected:
            print(f"已就绪 {name}")
            continue
        print(f"下载 {name}（{size / 1e6:.1f} MB）\n  {url}", flush=True)
        partial = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as response, open(partial, "wb") as output:
            while chunk := response.read(1 << 20):
                output.write(chunk)
        if digest(partial) != expected:
            partial.unlink()
            raise SystemExit(f"{name} 的校验值与记录不符，未保留下载的文件")
        partial.replace(path)
    return 0


if __name__ == "__main__":
    sys.exit(fetch())
