---
title: "A benchmark dataset for canopy crown detection and delineation in co-registered airborne RGB, LiDAR and hyperspectral imagery from the National Ecological Observation Network"
authors:
  - "Weinstein, Ben G."
  - "Graves, Sarah J."
  - "Marconi, Sergio"
  - "Singh, Aditya"
  - "Zare, Alina"
  - "Stewart, Dylan"
  - "Bohlman, Stephanie A."
  - "White, Ethan P."
year: 2021
journal: "PLOS Computational Biology"
domain: "树冠提取"
sensor: "基准数据集"
platform: "固定翼机载多传感器平台 NEON AOP (10 cm RGB + ~5 pts/m² LiDAR + 1 m CHM + 1 m 426波段高光谱 420–2500 nm)"
method_family: "多传感器配准基准数据集 + 标准化评测 R 包 (NeonTreeEvaluation) + DeepForest 基线"
scene_type: "全美跨生态区多样森林 (22+ NEON 站点：佛罗里达到阿拉斯加，稀疏橡树林至密闭落叶林)"
dataset_scale: "评测集：6,490 图像标注框 (22站) + 562 实地平板多边形 (2站) + 4,365 过滤林冠树干点 (14站)；可选训练集：>10,000 图像标注框"
key_metrics: "DeepForest 基线 (IoU>0.4)：图像框 Recall 79.0% / Precision 65.9%；实地冠多边形 Recall 72.2%；实地树干点 Recall 74.0%；人工影像标注 vs 实地冠多边形一致性：Stem Recall 96.7%, Crown Recall 78.0%"
code_url: "https://github.com/weecology/NeonTreeEvaluation_package"
zotero_item: "zotero://select/library/items/U7GR5UFD"
zotero_pdf: "zotero://open-pdf/library/items/ZQTAYB7S"
concepts:
  - "[[痛点_跨区域跨传感器泛化与少样本]]"
  - "[[策略_多源跨模态融合机制]]"
  - "[[范式_高光谱空谱表征与降维]]"
status: "已精读梳理"
rating: 5
---

# NeonTreeEvaluation：NEON 配准 RGB-LiDAR-高光谱树冠检测基准数据集 (2021)

> **原文**：A benchmark dataset for canopy crown detection and delineation in co-registered airborne RGB, LiDAR and hyperspectral imagery from the National Ecological Observation Network | [在 Zotero 中查看](zotero://select/library/items/U7GR5UFD) | [打开 PDF](zotero://open-pdf/library/items/ZQTAYB7S)

## 1. 一句话研发定位（TL;DR）
针对树冠提取算法各自为战、传感器/林型/评测指标不统一而无法公平对比的行业痛点，基于美国 **NEON AOP 同期共配准机载 RGB（10 cm）+ LiDAR 点云（~5 $\text{pts/m}^2$）/1 m CHM + 426 波段高光谱（1 m）**，构建覆盖全美 22+ 生态区的开源基准 **NeonTreeEvaluation**，提供 **图像框（6,490）、实地平板勾绘多边形（562）与过滤林冠树干点（4,365）** 三维互补真值及标准化评测 R 包，并给出 DeepForest 公开基线与人工标注不确定性标定。

## 2. 核心痛点与动机
- **算法报告精度不可横向比较**：既有文献混用 50 cm 卫星到 10 cm 航拍、树干点到图像标注框、不同林型与不同匹配阈值，导致难以判别各算法的真实泛化能力与性价比。
- **单传感器与单类型真值各有天然盲区**：
  - 实地树干点（Field stems）定位确信度高，但存在树干倾斜导致的**干-冠水平偏心（可达数米）**，且通常只采样部分样方树木，无法计算误检率（Precision）；
  - 图像解译框（Image-annotated）易于全图覆盖、可同时算 Precision 与 Recall，但受二维视角限制易引入人工主观边界误差；
  - 实地平板对照影像勾绘的多边形（Field-annotated）精度最高但成本高昂、难以大规模扩展。
- **多源融合算法缺统一配准试验田**：LiDAR 有 3D 高度但缺光谱、RGB 高清但缺垂直结构、高光谱擅分相邻异种树但空间分辨率粗（1 m），亟需同期空间对齐的三模态标准基准。

## 3. 采集规格、标注协议、划分方式与基线评测设计
- **同期共配准四类机载遥感数据（2018–2019 叶期 5–10 月，航高 ~1,000 m，裁至 `40 m × 40 m` 样地）**：
  1. **正射 RGB 影像**（`DP3.30010.001`）：D8900 相机，**0.1 m/px**；经 1 m LiDAR DSM 正射纠正（边缘偶见轻微拉伸漩涡伪影，数据保留轻度伪影以反映真实工程条件）。
  2. **分类 LiDAR 点云**（`DP1.30003.001`）：平均点密度 **~5 $\text{pts/m}^2$**（`.laz`，含三维坐标、回波强度与地物分类），低于常见 UAV 点云（8–1000 $\text{pts/m}^2$）但覆盖面广。
  3. **LiDAR CHM 冠层高度栅格**（`DP3.30015.001`）：**1 m GSD**，明确规定本基准树冠最小高度阈值为 **3 m**。
  4. **高光谱地表反射率**（`DP1.30006.001`）：**420–2500 nm，5 nm 采样间隔，共 426 波段，1 m GSD**；标注时采用 **NIR (940 nm) + Red (650 nm) + Blue (430 nm)** 假彩色合成与 RGB 主成分去相关拉伸（decorrelation stretch）以拉大相邻不同树种的对比度。
- **三轨互补真值标注协议**：
  1. **图像标注框（Image-annotated, 6,490 冠, 22 站点, `.xml`）**：使用 RectLabel，标注员同步对照 RGB、RGB 去相关拉伸、三波段高光谱合成图与 LiDAR CHM，勾画 `40×40 m` 样地内全部可见树冠外接框（不论死活）。
  2. **实地平板冠多边形（Field-annotated, 562 冠, MLBS 与 OSBS 2 站点, `.shp`）**：调查员携 GPS 平板（加载高光谱/RGB/CHM）在林下仰望实木逐棵勾画活树边界，并经后续多年影像复核剔除倒木/被覆木。
  3. **实地过滤林冠树干点（Field-collected stems, 4,365 株, 14 站点, `.csv`）**：从 DBH $>10\text{ cm}$ 的木本样方记录中施加 **7 条严格过滤规则**剥离林下被遮挡木——有效坐标、唯一树高、年际高差 $<6\text{ m}$、存活、光照状态非 `shaded`、树高 $\ge 3\text{ m}$、且低于该点 CHM 不超过 **5 m**。
- **划分与评测机制（`NeonTreeEvaluation` R 包）**：
  - 另附 **>10,000 个可选训练冠框**（仅基于 RGB 快速标注，与所有评测样地**严格空间隔离**）；不强制限定训练数据或所用传感器，只要提交统一地理坐标 2D 框或多边形即可评测。
  - **关键匹配阈值设计**：经 0.3–0.6 敏感性测试，最终采用 **$\text{IoU} > 0.4$** 作为真阳性判定阈值（相较 CV 惯例 0.5 更贴合生态应用且避免误杀有效匹配），一对一匹配最高 IoU 预测；最终按 **每张图（per-image）均值** 聚合 Recall/Precision，以突出跨生态区方差而非被大密度站点主导。树干点则评估一对一落入预测框内的 **Stem Recall**。

## 4. 数据集、实验设计与关键定量结论
- **人工标注不确定性标定（极具参考价值）**：
  - **双图像标注员一致性（71 张评测图, 1,172 株）**：随 IoU 阈值变化匹配率在 **70%–90%**，样地株数与平均树高高度一致，分歧主要在**冠幅外缘界定**而非“有无树木”。
  - **图像标注 vs 实地平板冠多边形（MLBS 91 冠 + OSBS 27 冠）**：树干存在召回（Stem Recall）高达 **96.7%**，但边界匹配（Crown Recall, IoU>0.4）为 **78.0%**，误差略偏向**过分割**（将大冠枝桠拆成多冠）。
- **官方基线评测结果（DeepForest 仅 RGB 预训练模型，表 3）**：

| 评测真值类型 | 样本量 / 站点数 | 指标 | DeepForest 得分 (%) |
| :--- | :--- | :--- | :---: |
| Image-annotated Crowns（图像标注框） | 6,490 冠 / 22 站 | Recall / Precision | **79.0% / 65.9%** |
| Field-annotated Crowns（实地多边形） | 562 冠 / 2 站 | Recall | **72.2%** |
| Field-collected Stems（林冠树干点） | 4,365 株 / 14 站 | Stem Recall | **74.0%** |

## 5. 局限性、可借鉴点与研发启发
- **局限性与适用边界**：
  1. **图像标注主体为矩形框而非精细多边形**：仅 2 个站点（562 冠）提供真实多边形，其余 6,490 评测冠与 >10,000 训练冠均为外接框（BBox），适合目标检测与粗定位评测，**不直接支撑像素级精细实例掩膜监督**。
  2. **仅覆盖美国温带/亚热带生态区，缺乏热带雨林**；且明确排除林下木（Understory），仅评测上层林冠（Canopy trees）。
  3. **多源空间分辨率差异大**：RGB 为 0.1 m，而 LiDAR 仅 ~5 $\text{pts/m}^2$（CHM 1 m）、高光谱为 1 m，且 RGB 依托 1 m LiDAR DSM 正射纠正存在局部扭曲，做像素级早融合时需注意配准容错。
- **可直接复用的工程启发**：
  - **多模态辅助人工标注工作流**：即使模型只用 RGB 推理，人工建库阶段也可效仿本文同时叠加 **RGB 去相关拉伸（PCA stretch）+ 高光谱假彩色（940/650/430 nm）+ LiDAR CHM**，在密闭阔叶林（如 MLBS）能显著提升冠界判读质量。
  - **林下木过滤 7 条规则**：将野外样地实测树干点转化为遥感可见林冠真值时，直接复用“非 `shaded` + 树高 $\ge 3\text{ m}$ + 低于该点 CHM $\le 5\text{ m}$”过滤准则，可大幅净化地面真值噪声。
  - **评测标准设计**：跨区评测按 `per-image` 宏观平均避免被密集样地淹没，并用实地多边形 + 图像标注双轨交叉验证；且提醒我们：在密林中连人类对照多源遥感勾绘与实地真值的边界 IoU>0.4 召回上限也就在 ~78% 左右。
- **开源资源**：评测 R 包 [NeonTreeEvaluation_package (GitHub)](https://github.com/weecology/NeonTreeEvaluation_package) | 完整数据 [Zenodo 3770410](https://zenodo.org/record/3770410)。
- **关联技术专题卡**：
  - [[痛点_跨区域跨传感器泛化与少样本]]
  - [[策略_多源跨模态融合机制]]
  - [[范式_高光谱空谱表征与降维]]

> [!note]- Zotero 原始笔记与批注
> **笔记**：NEON 的高光谱传感器收集约 420-2500 nm 之间的可见光和红外光谱中的反射光，光谱采样间隔为 5 nm，总共 426 个波段。 NEON 在 1000m x 1000m 切片中提供像素大小为 1 m2 的正射校正图像，符合 RGB 和 LiDAR 文件命名约定。
>
> 在处理高光谱数据时，我们主要使用包含近红外（940nm）、红色（650nm）和蓝色（430nm）通道的复合三波段高光谱图像，该图像显示了不同类型的相邻树木之间的对比度（图5D和5H）。
> - (p.3) `band hyperspectral  data`
