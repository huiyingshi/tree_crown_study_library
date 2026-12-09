---
title: "GlobalGeoTree: a multi-granular vision-language dataset for global tree species classification"
authors:
  - "Mu, Yang"
  - "Xiong, Zhitong"
  - "Wang, Yi"
  - "Shahzad, Muhammad"
  - "Essl, Franz"
  - "Kreft, Holger"
  - "Van Kleunen, Mark"
  - "Zhu, Xiao Xiang"
year: 2026
journal: "Earth System Science Data"
domain: "树种分类"
sensor: "多模态基准"
platform: "星载 (Sentinel-2 全年 12 月时序) + 地形/土壤/气候多源栅格 + 分类学文本"
method_family: "全球多模态多粒度数据集 + 视觉-语言对比学习基础模型 (GeoTreeCLIP: ViT-B/16 时序注意力 + 环境 MLP + 分类学文本编码器)"
scene_type: "全球森林生态系统 (覆盖 221 个国家/地区)"
dataset_scale: "6,263,345 (~6.3M) 条林木样本，4 功能型 / 275 科 / 2,734 属 / 21,001 树种；GlobalGeoTree-6M 预训练 + GlobalGeoTree-10kEval (90/300/900 种长尾基准)"
key_metrics: "GlobalGeoTree-10kEval (90种) 零样本 Top-1/Top-5：科 20.99%/56.88%、属 18.39%/50.98%、种 16.71%/47.52% (CLIP/RemoteCLIP 属级仅 ~1.1%)；稀有种零样本 Top-1=15.25% (基线均 0%)；1-shot 种级 Top-1=25.80%"
code_url: "https://github.com/MUYang99/GlobalGeoTree"
zotero_item: "zotero://select/library/items/QXZNXM9E"
zotero_pdf: "zotero://open-pdf/library/items/PVVPSGEY"
concepts:
  - "[[痛点_跨区域跨传感器泛化与少样本]]"
  - "[[策略_多源跨模态融合机制]]"
  - "[[范式_SAM与视觉基础模型微调]]"
status: "已梳理"
rating: 5
---

# GlobalGeoTree & GeoTreeCLIP：全球多粒度视觉-语言树种分类基准 (2026)

> **原文**：GlobalGeoTree: a multi-granular vision-language dataset for global tree species classification | [在 Zotero 中查看](zotero://select/library/items/QXZNXM9E) | [打开 PDF](zotero://open-pdf/library/items/PVVPSGEY)

## 1. 一句话定位（TL;DR）
全球迄今规模最大的开放多模态树种分类数据集与视觉-语言基础模型基准：汇集 **630 万条、21,001 树种** 的“Sentinel-2 12 月时序 + 27 项环境变量 + 四级分类学层级文本”配对数据，并提出 **GeoTreeCLIP**，通过将树种语义编码为层级文本对齐对比空间，在严苛长尾分布的零样本与少样本全球树种识别上大幅碾压通用 CLIP 与 RemoteCLIP。

## 2. 核心方法 / 数据集规格与关键指标
- **GlobalGeoTree 数据集规格**：
  - **样本规模与溯源**：融合 TreeGOER 与 GlobalTreeSearch 建立 87,845 种全球树种名录，经 GBIF Occurrence API 严格筛选（2015–2024 人类观测、无空间异常、开放协议、~70% 来自 iNaturalist Research Grade 及瑞典/法国/哥伦比亚等国家森林清查 NFI）并与 EC JRC 10 m 全球 2020 森林掩膜交叉过滤，最终得到 **6,263,345 条** 覆盖 **221 个国家/地区** 的高质量样本（300 点 VHR 目视抽检森林落点准确率 **98.3%**；与 CGLS-LC100 交叉验证针/阔叶一致性 **80.38%**，南美 99.3%、非洲 98.7%）。
  - **四级分类学层级标签**：`level0` 4 大功能型 → `level1` **275 科** → `level2` **2,734 属** → `level3` **21,001 种**。
  - **多模态配对特征**：
    - **遥感时序**：2020 年 1–12 月 Sentinel-2 L2A（云量<30%）月度中值合成，10 波段（RGB+红边+NIR+SWIR）、$5\times5$ 像元块（$50\text{ m}\times50\text{ m}$），张量尺寸 `(12, 10, 5, 5)`；
    - **27 项环境先验**：5 项地形地理（经纬度 + SRTM 30 m 高程/坡度/坡向）、3 项土壤含水量（SoilGrid 250 m 三深度）、19 项生物气候（WorldClim 1 km）。
  - **长尾评测划分**：`GlobalGeoTree-6M` 用于预训练；严格隔离的 `GlobalGeoTree-10kEval`（90 种：Frequent >1500、Common 100–1500、Rare <100 各 30 种，约 1 万样本）及扩展版 `-300`、`-900`。
- **GeoTreeCLIP 基线架构**：
  1. **时序视觉分支**：基于 CLIP 初始化的 **ViT-B/16**，将每月的 10 通道 $5\times5$ 块双三次上采样至 $16\times16$ 并映射为单月 Visual Token，再经 **Temporal Attention 模块**动态加权 12 个月的物候关键期。
  2. **异构环境先验分支**：独立 **MLP（隐藏维 256 → 768）** 编码静态粗分辨率的 27 项气候/地形/土壤变量，避免将其强行复制进时序图像通道，在共享隐空间直接与视觉特征相加作为条件先验。
  3. **层级文本编码器**：77-token 因果 Transformer 编码完整分类学谱系文本（如 `"Evergreen Broadleaf, Family Myrtaceae, Genus Eucalyptus, Species Eucalyptus kybeanensis"`），利用同属/同科语义拓扑实现向稀有种的知识迁移。
  4. **预训练**：CLIP 对比损失在 6M 数据上用 5×RTX 3090 训练 25 epochs（约 2 天，全局 batch size 3840）。
- **关键定量指标（GlobalGeoTree-10kEval 90 种，5 次随机种子均值）**：
  - **域内零样本（Zero-shot Top-1 / Top-5）**：
    - 科级（Family）：**20.99% / 56.88%**；
    - 属级（Genus）：**18.39% / 50.98%**（同期 CLIP 仅 1.09%/9.34%，RemoteCLIP 仅 1.11%/6.25%）；
    - 种级（Species）：**16.71% / 47.52%**。
  - **长尾抗衰减能力**：种级零样本在 **Rare 稀有组达到 15.25% Top-1**，仅略低于 Frequent 组的 17.52%（而 CLIP 和 RemoteCLIP 在 Rare 组均暴跌至 **0.00%**）；各大洲种级 Top-1 稳定在 **7.64%–19.96%**（欧美最高，亚大较低）。
  - **少样本微调（仅解冻视觉编码器末 4 层 + 冻结文本编码器，10 epochs）**：**1-shot 种级 Top-1 跃升至 25.80%**（vs CLIP 1.67%，RemoteCLIP 1.94%），3-shot 优势进一步拉大。

## 3. 对上游“树冠提取”的倒逼需求与协同价值
- **10 m 卫星像元尺度的本质边界与高分单木提取的互补**：GlobalGeoTree 采用 $5\times5$ Sentinel-2 块（覆盖 $50\text{ m}\times50\text{ m}$），在纯林或大型突出冠上有效，但在高度混交林中必然包含多株邻树混合光谱，这也是其零样本 Top-1 绝对精度停留在 ~16.7% 的重要物理瓶颈。
- **跨尺度协同的黄金范式（“卫星气候/物候先验 + 无人机单木树冠提取”）**：
  - **GeoTreeCLIP 充当大尺度生态先验过滤/条件注入**：上游无人机/航空树冠提取给出亚米级单木实例位置与形态后，可直接查询该坐标的 GeoTreeCLIP 零样本 Top-K 候选取向（其 Top-5 已接近 50%），把全球 2 万种的开放集搜索空间瞬间压缩到当地最可能的十余个候选属/种；
  - **双分支融合与层级文本头迁移**：GeoTreeCLIP 的“动态遥感视觉编码器 + 静态环境 MLP 条件先验 + 分类学层级对比文本头”架构，可直接移植到**亚米级单木树冠 RGB/高光谱/LiDAR 分类**任务中，一举打破单木分类“只能分固定少数类别、长尾稀有树种失效”的魔咒。

## 4. 局限性与可复用资产
- **局限性**：
  - 空间分辨率受限于 10 m Sentinel-2，50 m×50 m 像元块存在严重混合像元效应，无法支撑单木级精准落位；
  - GBIF/iNaturalist 众包观测存在明显的地域采样偏置（欧美密集、热带与亚洲稀疏）和 GPS 定位误差，且仅使用 2020 单年影像匹配 2015–2024 观测；
  - 零样本评测属于“域内新样本零样本”（类别在 6M 预训练中出现过），尚未在完全未见物种（True Zero-shot）或高分单木数据集上验证绝对精度。
- **可复用资产**：
  - **代码与预训练权重**：[GitHub: MUYang99/GlobalGeoTree](https://github.com/MUYang99/GlobalGeoTree)；
  - **开源数据集 DOI**：[GBIF Derived Dataset (10.15468/dd.9qxqyy)](https://doi.org/10.15468/dd.9qxqyy)；
  - **可视化审计工具**：[GlobalGeoTree Explorer (GEE App)](https://ee-yangm.projects.earthengine.app/view/globalgeotree-explorer)；
  - **关联技术专题**：[[痛点_跨区域跨传感器泛化与少样本]]、[[策略_多源跨模态融合机制]]、[[范式_SAM与视觉基础模型微调]]。

## 📝 个人原有阅读笔记（完整保留）
作者认为，现有树种识别数据存在三个主要问题：

- **覆盖范围有限**：很多数据集只覆盖某个国家、森林或少数树种。
- **长尾分布严重**：常见树种样本多，稀有树种只有几个样本。
- **标签通常被当作独立编号**：模型不知道两个树种是否同属、同科，也没有充分利用这种关系。


构建全球多模态、多层级树种数据集 GlobalGeoTree。
整合约 626 万条树种出现记录，覆盖 221 个国家或地区、21,001 个物种，配对 Sentinel-2 时间序列和 27 个环境变量，并提供“功能类型—科—属—种”的层级标签。

提出融合分类学文本的树种识别模型 GeoTreeCLIP。
将多光谱时序影像、环境信息与分类学文本通过对比学习进行对齐，学习具有树种领域知识的多模态表征，提高树种识别及少样本适配能力。

建立面向长尾分布和多分类粒度的评测基准。
构建包含 90、300 和 900 个树种的评测集，从分类层级、物种稀有程度和地理区域等角度，系统评估模型的域内零样本与少样本识别能力，并公开数据、代码和模型权重。


![[Pasted image 20261022105315.png]]
