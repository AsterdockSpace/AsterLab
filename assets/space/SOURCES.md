# 星空背景来源

星空取自 NASA 的 Deep Star Maps：按 Tycho-2 和 Hipparcos 星表绘制的全天星图，含银河，天球坐标 2:1 经纬投影。

| 本地文件 | 来源与署名 |
| --- | --- |
| nasa_deep_star_map_16k.jpg | NASA/Goddard Space Flight Center Scientific Visualization Studio, Deep Star Maps（SVS 3895），16384×8192。 |

- [Deep Star Maps](https://svs.gsfc.nasa.gov/3895)
- [16k 星图](https://svs.gsfc.nasa.gov/vis/a000000/a003800/a003895/starmap_16k.jpg)
- [NASA 影像使用说明](https://www.nasa.gov/nasa-brand-center/images-and-media/)

该文件 22 MB，不随仓库保存。运行时只加载已烘焙的六面天空盒；需要重新烘焙时运行 `tools/fetch_sky_sources.py` 下载并按 SHA256 校验。

`tools/build_orbit_sky.py` 按三维方向采样星图，与 NASA 地球、云层、日出及大气层共同烘焙为六面天空盒。星图是真实的星空，但它相对地球的朝向是为画面选定的，曝光也按夜侧观感调整，不代表某一时刻某一轨道位置的实际视野。背景不参与场景光照、动力学和碰撞。

此前使用的生成星云全景和程序生成的星点已废弃。
