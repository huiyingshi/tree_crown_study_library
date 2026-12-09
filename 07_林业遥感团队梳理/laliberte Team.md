Mila × UdeM (Laliberté / Rolnick / Ouaknine / Baudchon) 森林 AI 生态版图
│
├── 【2023–2024 阶段：加拿大温带/寒带 UAV 原始数据奠基】
│   ├── 📂 [数据集] Quebec Trees / SBL Dataset (2023, Zenodo)
│   │   ├── 规模：魁北克 SBL 温带林，7 个物候期 (5–10月)，23,000 棵树冠 (14 类)，UAV RGB + 摄影测量点云/DSM
│   │   └── 📄 Cloutier et al. (2024, RSE) —— 探究秋季物候变化对 UAV 深度学习树种分割的影响
│   │
│   └── 📂 [数据集] Quebec Plantations Dataset (2024, FRDR)
│       ├── 规模：魁北克碳汇人工林，UAV RGB + UAV-LiDAR + DSM + 人工树冠多边形 + 地面实测树种/树高/DBH
│       └── （后续成为 BalSAM 与 BIRCH-Trees 的核心寒带/人工林测试基准）
│
├── 【2025 阶段：跨尺度数据目录 + 多模态/大模型方法爆发】
│   ├── 📂 [数据目录] OpenForest (2025, Environmental Data Science)
│   │   └── 汇总全球 86 个开源森林 ML 数据集（地面/UAV/卫星/全球图谱）
│   │
│   ├── 📂 [高光谱基准] GreenHyperSpectra (NeurIPS 2025 D&B)
│   │   └── 面向全球植被/冠层性状预测的多源高光谱基准数据集（与你高光谱方向高度相关！）
│   │
│   ├── 📄 [森林基础模型] FoMo (AAAI 2025)
│   │   └── 面向大尺度森林监测的多模态、多尺度、多任务遥感基础模型
│   │
│   ├── 📄 [层级树种分割] Tree Semantic Segmentation from Aerial Time Series (2025, EDS)
│   │   └── 利用多时相航拍 + 植物分类学层级损失（种/属/高阶分类单元）做树种分割
│   │
│   └── 📄 [SAM + 高程] BalSAM / Bringing SAM to New Heights (NeurIPS 2025)
│       └── 联动 Quebec Plantations + SBL + BCI 三大生态区，用 DSM 高程分支微调 SAM 分割树冠
│
└── 【2025–2026 阶段：热带密集林大基准 + 开源工程生态 + 单木联合属性反演】
    ├── 🛠️ [底层工具链] geodataset & CanopyRS (2025–2026, GitHub 开源)
    │   ├── geodataset：大幅面地理栅格切片、拼接与矢量标注预处理库
    │   └── CanopyRS：统一树冠检测/分割框架（兼容 CNN、Mask2Former、SAM 2/3）
    │
    ├── 📂 [数据集] SelvaBox (arXiv 2025 → ICLR 2026)
    │   ├── 站点：BCI (巴拿马) + ZF2 (巴西) + Tiputini (厄瓜多尔)
    │   └── 规模：~4.5 cm/px UAV RGB，83,000+ 人工标注树冠边界框（热带树冠检测 & SAM Box Prompter）
    │
    ├── 📂 [数据集] SelvaMask (2026, arXiv:2602.02426)
    │   ├── 站点：同源 BCI + ZF2 + Tiputini
    │   └── 规模：8,800+ 人工精标完整树冠多边形掩膜；提出“框检测器 + SAM 变体”模块化分割管线
    │
    └── 📂 [多任务基准 + 模型] BIRCH-Trees & DINOvTree (ECCV 2026)
        ├── 基准：整合温带林 (SBL) + 热带林 (BCI 等) + 人工林 (Quebec Plantations) 的单木切片基准
        └── 模型：DINOvTree（视觉基础模型骨干 + 轻量多任务头），仅靠单张 UAV RGB 同步预测「单木树高 + 树种」


| 时间 | 名称 / 简称 | 类型 | 发表去向 | 核心亮点 | 链接 / DOI |
| :---: | --- | :---: | --- | --- | --- |
| 2023–2024 | Quebec Trees (SBL) & Cloutier et al. | 数据集 + 论文 | RSE 2024 | 7 期物候 RGB、23,000 棵树冠，量化季节物候对树种分割的影响 | 论文：10.1016/j.rse.2024.114283<br>数据：10.5281/zenodo.8148479 |
| 2024 | Quebec Plantations (Lefebvre & Laliberté) | 数据集 | FRDR | UAV RGB + LiDAR + DSM + 树冠多边形 + 地面实测树高/DBH/树种 | 数据：10.20383/103.0979 |
| 2025 | OpenForest (Ouaknine et al.) | 数据目录 | Environ. Data Sci. | 整理 86 个开源森林 ML 数据集（找外部对比数据的“黄页”） | arXiv / EDS 2025（注：EDS 2025 同刊） |
| 2025 | FoMo (Bountos, Ouaknine et al.) | 基础模型 | AAAI 2025 | 多模态、多尺度、多任务森林监测遥感基础模型 | AAAI 2025 |
| 2025 | Ramesh, Ouaknine et al. | 方法论文 | Environ. Data Sci. | 时序航拍 + 植物分类学层级 Loss 做树种分割 | 10.1017/eds.2025.21 |
| 2025 | BalSAM (Teng, Ouaknine, Bengio et al.) | 方法论文 | NeurIPS 2025 | 端到端 Prompt 微调 SAM + 独立 DSM 高程流，跨温/寒/热带验证 | 10.48550/arXiv.2506.04970 |
| 2025 | GreenHyperSpectra (Cherif, Ouaknine et al.) | 高光谱数据集 | NeurIPS 2025 D&B | 全球多源高光谱植被性状预测基准 | NeurIPS 2025 D&B |
| 2025–2026 | SelvaBox + `CanopyRS` / `geodataset` | 数据集 + 工具链 | ICLR 2026 | 83,000+ 热带树冠框（4.5 cm）+ 完整开源地理切片与训练框架 | 代码：CanopyRS / geodataset<br>数据：HF/SelvaBox |
| 2026 | SelvaMask (Duguay, Baudchon et al.) | 数据集 + 方法 | arXiv 2026 | 8,800+ 热带完整树冠多边形 + 检测器提示 SAM 模块化分割 | 数据：HF/SelvaMask |
| 2026 | BIRCH-Trees & DINOvTree (Endres et al.) | 基准 + 模型 | ECCV 2026 | 跨三类生物群系，用 DINO/VFM 骨干单图联合预测单木树高 + 树种 | ECCV 2026 |