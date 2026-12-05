# 轨道背景影像来源

本目录保存生成天空盒所用的历史地球合成影像，运行时只加载已烘焙的六面天空盒，不联网。用户提供的《星际公民》截图仅作光照、渐变与散射的视觉参考，未提取游戏纹理或模型。

| 本地文件 | 来源与署名 |
| --- | --- |
| nasa_blue_marble_200412_21600.jpg | NASA Earth Observatory, Blue Marble Next Generation, December 2004, topography/bathymetry, 21600×10800。NASA 的历史合成影像，包含地形/海底地形着色，不代表实时地貌观测。 |
| nasa_black_marble_2016_3km.jpg | NASA Earth Observatory, Black Marble 2016, 13500×6750（约 3 km）。NASA Earth Observatory / Joshua Stevens, Suomi NPP VIIRS data from Miguel Román, NASA GSFC。 |
| nasa_clouds_2048.jpg | NASA Visible Earth, Blue Marble: Clouds；NASA GSFC / Reto Stöckli，Robert Simmon。原始服务器暂不可下载，文件取自宾州州立大学的教学镜像。 |

原始记录及下载地址：

- [Blue Marble Next Generation](https://science.nasa.gov/earth/earth-observatory/blue-marble-next-generation/base-topography-bathymetry/)
- [地表影像](https://assets.science.nasa.gov/content/dam/science/esd/eo/images/bmng/bmng-topography-bathymetry/december/world.topo.bathy.200412.3x21600x10800.jpg)
- [Black Marble](https://science.nasa.gov/earth/earth-observatory/earth-at-night/maps/)
- [夜景影像](https://assets.science.nasa.gov/content/dam/science/esd/eo/images/imagerecords/144000/144898/BlackMarble_2016_3km.jpg)
- [云层原始记录](https://visibleearth.nasa.gov/images/57747/blue-marble-clouds)
- [云层教学镜像](https://phys23p.sl.psu.edu/phys_anim/astro/parallax/cloud_combined_2048.jpg)
- [NASA 影像使用说明](https://www.nasa.gov/nasa-brand-center/images-and-media/)

地表和夜景两张大图（30 MB 和 8 MB）不随仓库保存，需要重新烘焙时运行 `tools/fetch_sky_sources.py` 下载并按 SHA256 校验；云层图随仓库保存。NASA 站点上没有找到可下载的更高分辨率云层图，云层仍为 2048×1024。

影像经过球面采样、日夜着色、大气衰减和色调映射，处理后的背景不代表 NASA 的实测辐射值或对本项目的背书。原始影像的 SHA256 存于 `../orbit_skybox_manifest.json`。
