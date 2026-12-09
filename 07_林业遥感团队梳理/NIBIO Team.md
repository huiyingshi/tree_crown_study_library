NIBIO × SmartForest (Astrup / Puliti / Breidenbach / Wielgosz) 林业遥感三大支柱
│
├── 【支柱一：国家级森林资源清查与业务化制图 (NFI + ALS + 卫星)】
│   ├── 📄 SR16 挪威全国 16 m 森林资源图 (Hauglin, Breidenbach et al., 2021, Forest Ecosystems)
│   │   └── 异构机载 ALS + NFI 样地实现全国尺度蓄积、树高、树种与生物量业务化制图
│   ├── 📄 Sentinel-2 + Landsat 生物量动态监测 (Puliti, Breidenbach et al., 2021, RSE)
│   └── 🚗 RoadSens / NIBIO_MLS：将车载/手持移动激光扫描嵌入林业日常清查作业
│
├── 【支柱二：UAV 2D 光学灾害/树种检测 & 2D CHM 过渡 (2022–2023)】
│   ├── 📂📄 UAV 雪折灾害单木检测 (Puliti & Astrup, 2022, ISPRS Open JPRS)
│   │   └── YOLOv5 单木雪害识别（该数据集已被收录进 MillionTrees 基准）+ NIBIO_UAV_tree_species
│   └── 📄 CHM 伪彩 + YOLOv5 树冠实例分割 (Straker, Puliti, Astrup et al., 2023, ISPRS Open JPRS)
│       └── 你之前重点看的那篇！用 FOR-instance 点云转 CHM 跑 2D YOLOv5
│
└── 【支柱三（核心王牌）：全球 3D 森林点云基准与基础模型帝国 (2023–2026，联手 ETH Zurich)】
    ├── [2023 奠基]
    │   ├── 📂 NIBIO_MLS + 📄 Point2Tree (Wielgosz, Puliti, Astrup, 2023, RS)：PointNet++ 语义 + 模块化聚类调优
    │   └── 📂 FOR-instance v1 (Puliti et al., 2023)：横跨 5 国的高密 UAV-LS 语义+单木基准（4,192 棵树）
    │
    ├── [2024 端到端 3D 通用化]
    │   ├── 📄 ForAINet (Xiang, Puliti, Schindler, Astrup, 2024, RSE)：3D 语义/实例分割 + 自动反演树高/冠幅/DBH
    │   └── 📄 SegmentAnyTree (Wielgosz, Puliti, Xiang, Schindler, Astrup, 2024, RSE)
    │       └── 基于 PointGroup 的跨平台 (ULS/TLS/MLS) 通用 3D 单木分割模型（你项目当前用的版本）
    │
    ├── [2025 3D 树种大基准 + 3D Transformer 统一框架]
    │   ├── 📂📄 FOR-species20K (Puliti, Lines, Astrup 等 30+ 机构, 2025, MEE)
    │   │   └── 全球最大近地激光雷达 3D 树种分类基准（20,000+ 棵单木点云，33 个树种）
    │   └── 📂📄 ForestFormer3D & FOR-instanceV2 (Xiang, Wielgosz, Puliti, Astrup, ICCV 2025)
    │       └── 端到端 3D Transformer 统一森林语义与单木分割新 SOTA
    │
    └── [2026 规模化 3D Transformer 与自监督森林点云基础模型]
        ├── 📂📄 SegmentAnyTreeV2 & FOR-instance v3 (Wielgosz, Puliti, Astrup, 2026, arXiv:2606.08206)
        │   └── 升级 PTv3 主干 + 交叉注意力解码器，基准扩至 427 场景 / 26,400+ 棵树，专门攻克密集阔叶/热带林！
        └── 📄 Toward a Foundation Model for Forest Point Clouds (Yue, Puliti, Xiang, Astrup, Schindler, 2026, arXiv:2609.24787)
            └── 基于 LitePT 在海量无标注 ALS/ULS/MLS 点云上自监督预训练，统一赋能分割、树种与树龄预测

| 年份 | 代表工作 / 数据集 | 期刊 / 顶会 | 核心技术定位 | DOI / 链接 |
| :---: | --- | --- | --- | --- |
| 2021 | SR16 (Hauglin, Breidenbach et al.) | Forest Ecosystems | 挪威国家级异构 ALS + NFI 多属性业务制图 | 10.1186/s40663-021-00338-4 |
| 2021 | Biomass Change (Puliti, Breidenbach et al.) | RSE | NFI + Sentinel-2 / Landsat 大尺度生物量变化估算 | 10.1016/j.rse.2021.112644 |
| 2023 | Point2Tree (P2T) (Wielgosz, Puliti et al.) | Remote Sensing | MLS 森林点云语义+实例分割模块化参数调优框架 | 10.3390/rs15153737 |
| 2023 | YOLOv5 + FOR-instance (Straker, Puliti et al.) | ISPRS Open JPRS | UAV-LS 点云转 CHM 伪彩图做 2D 单木实例分割 | 10.1016/j.ophoto.2023.100045 |
| 2024 | ForAINet (Xiang, Puliti, Astrup et al.) | RSE | 高密机载 LiDAR 端到端 3D 分割 + 单木属性提取 | 10.1016/j.rse.2024.114078 |
| 2024 | SegmentAnyTree (Wielgosz, Puliti et al.) | RSE | 跨 ULS/TLS/MLS 传感器通用的 3D 单木分割模型 | 10.1016/j.rse.2024.114367 |
| 2025 | FOR-species20K (Puliti, Lines, Astrup et al.) | Methods Ecol. Evol. | 2 万棵单木点云、33 树种的近地 LiDAR 树种基准 | 10.1111/2041-210X.14503 |
| 2025 | ForestFormer3D & FOR-instanceV2 (Xiang et al.) | ICCV 2025 | 端到端 3D Transformer 统一语义+实例分割 SOTA | 10.1109/ICCV51701.2025.02292 |
| 2026 | SegmentAnyTreeV2 & FOR-instance v3 (Wielgosz et al.) | arXiv (2026.06) | PTv3 + 交叉注意力解码器，大幅提升复杂阔叶/热带林分割 | arXiv:2606.08206 |
| 2026 | Forest Point Cloud Foundation Model (Yue, Puliti et al.) | arXiv (2026.09) | LitePT 自监督预训练，迈向通用 3D 森林点云基础模型 | arXiv:2609.24787 |