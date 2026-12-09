---
title: "Benchmarking tree species classification from proximally sensed laser scanning data: Introducing the FOR-species20K dataset"
authors:
  - "Puliti, Stefano"
  - "Lines, Emily R."
  - "Müllerová, Jana"
  - "Frey, Julian"
  - "Schindler, Zoe"
  - "Straker, Adrian"
  - "Allen, Matthew J."
  - "Winiwarter, Lukas"
  - "Rehush, Nataliia"
  - "Astrup, Rasmus"
year: 2025
journal: "Methods in Ecology and Evolution"
domain: "树种分类"
sensor: "LiDAR"
platform: "近距多平台 (TLS 70% / ULS 22% / MLS 8%)"
method_family: "大规模开放基准 + 7 大深度学习模型评测 (多视角 2D 投影 CNN vs 3D 点云/体素/图网络)"
scene_type: "跨生物地理区多林型 (欧洲温带 61%、北方林 25%、地中海 7%、非欧人工林 4%、热带稀树草原 3%)"
dataset_scale: "20,158 株高质量人工分割单木点云 (开发集 17,707 株 / 分层均衡测试集 2,254 株)；33 树种 (19 属)，整合 25 个子数据集与 14+ 种扫描仪"
key_metrics: "多视角 2D 平均 OA=77.8% > 3D 点云平均 OA=72.1%；冠军 DetailView OA=79.5% / F1=78.0% (针叶 87.4% vs 阔叶 71.3%)；YOLOv5 OA=77.9% / P=84.2%；Ensemble PointNet++ OA=75.6%；前 5 模型跨平台均 >70% OA"
code_url: "https://zenodo.org/records/13255198"
zotero_item: "zotero://select/library/items/XMNILS7Y"
zotero_pdf: "zotero://open-pdf/library/items/9HSBV6KY"
concepts:
  - "[[痛点_跨区域跨传感器泛化与少样本]]"
  - "[[范式_3D点云端到端实例分割]]"
  - "[[痛点_树冠粘连与下层木遮挡]]"
status: "已梳理"
rating: 5
---

# FOR-species20K：近距激光扫描单木树种分类基准 (2025)

> **原文**：Benchmarking tree species classification from proximally sensed laser scanning data: Introducing the FOR-species20K dataset | [在 Zotero 中查看](zotero://select/library/items/XMNILS7Y) | [打开 PDF](zotero://open-pdf/library/items/9HSBV6KY)

## 1. 一句话定位（TL;DR）
林业 3D 点云树种分类领域的里程碑开源基准：首次汇集跨 **TLS/MLS/ULS 多平台、25 个子库、20,158 株高质量单木点云（33 树种）**，并通过国际盲测竞赛系统对比 7 种主流 2D/3D 深度学习模型，揭示了**多视角 2D 投影模型（DetailView）现阶段全面领先原生 3D 点云网络**、且单一平台无关模型已可跨扫描仪稳定部署的关键规律。

## 2. 核心方法 / 数据集规格与关键指标
- **FOR-species20K 数据集规格**：
  - **规模与覆盖**：整合 25 个开源/协作数据集，总计 **20,158 株人工精分单木点云**（90% 来自欧洲，含少量加拿大、澳大利亚、新西兰），覆盖温带（61%）、北方林（25%）、地中海（7%）、非欧人工林（4%）与热带稀树草原（3%）。
  - **树种与长尾分布**：仅保留样本 ≥50 株的物种，共 **33 种（19 属，11 针叶 + 22 阔叶）**，涵盖从幼苗（0.3 m）到成熟大树（针叶最高 56.3 m、阔叶 42.1 m）；头部物种如欧洲赤松 3,296 株、山毛榉 2,482 株、挪威云杉 1,983 株，尾部如欧洲甜樱桃仅 50 株。
  - **多平台异构性**：**TLS 占 70%**（12 种不同扫描仪，含单站与多站）、**ULS 占 22%**（Riegl miniVUX/VUX1-UAV）、**MLS 占 8%**（GeoSLAM Horizon）。
  - **防泄露分层测试集**：开发集 17,707 株（90%），隐藏标签测试集 **2,254 株（10%）** 按树种（上限 100 株/种）× 20 个树高分层 × 3 类平台进行分层均衡采样。
- **7 种评测模型与竞赛榜单（测试集盲测）**：

| 排名 | 模型名称 | 输入模态 | 核心机制与推理增强 | OA (%) | Precision (%) | Recall (%) | F1 (%) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | **DetailView** | 7× 2D 深度图 (256²) | DenseNet-201 + 顶/底视图 + **高分树干树皮投影** + 树高融合 + 加权采样 + 50次平均 | **79.5** | 82.3 | **76.7** | **78.0** |
| 2 | **YOLOv5** | 4× 侧视正交图 (600×800) | 按点数着色的 4 侧视图 + 概率加权均值 | 77.9 | **84.2** | 75.0 | 77.3 |
| 3 | **SimpleView** | 6× 2D 深度图 (512²) | ResNet-18 + 6 正交深度投影 (16,384 pts) | 76.2 | 76.9 | 75.5 | 75.6 |
| 4 | **Ensemble PointNet++** | 3D 点云 (8,192 pts) | 10 模型集成 + Z 轴 6 折旋转增强 | 75.6 | 78.2 | 73.5 | 74.9 |
| 5 | **MinkNet** | 3D 稀疏体素 (0.1 m) | MinkowskiEngine 稀疏卷积 + 50 次旋转多数投票 | 73.7 | 79.9 | 70.6 | 72.3 |
| 6 | **PointMixer** | 3D 点云 (4,098 pts) | FPS 采样 + 100 轮软投票 | 71.1 | 74.4 | 65.5 | 71.1 |
| 7 | **PointAugment+DGCNN** | 3D 点云 (4,096 pts) | GAN 增强应对不平衡 + 动态图卷积 | 68.3 | 72.5 | 65.7 | 70.3 |

- **核心科学发现**：
  - **2D 多视角胜过 3D 点云**：2D 图像派平均 OA **77.8%** 显著高于 3D 点云派平均 **72.1%**（连最弱 2D 模型 SimpleView 也高于最强 3D 模型 PointNet++），主因在于 3D 网络受显存算力限制被迫大幅降采样（4k–8k 点），损失了枝干/树皮细粒度几何，而 2D 投影可容纳全量点信息并受益于成熟 CNN 预训练与多视角集成。
  - **针叶 vs 阔叶与长尾鲁棒性**：DetailView 针叶均 OA **87.4%** 远高于阔叶 **71.3%**（阔叶种数多且冠形可塑性强）；DetailView 的 F1 与训练样本数几乎无相关（Pearson $r=-0.03$），成功缓解数据不平衡；主要误分源于下层受压小树缺乏典型分枝架构线索。
  - **平台无关性（Platform-agnostic）**：前 5 名模型在 TLS、MLS、ULS 三个平台上 OA 均 >70%（部分超 80%），验证单一统一模型可替代繁琐的分平台管线。

## 3. 对上游“树冠提取”的倒逼需求与协同价值
- **单木点云分割质量是绝对前提**：作者明确强调，为保证基准质量，仅收录了**人工精分**的单木点云；并指出当前制约点云树种分类走向业务化替代人工调查的最大瓶颈正是**缺乏高可靠自动化单木分割**（需衔接 ForAINet、SegmentAnyTree 等 3D 全景分割进展）。
- **对上游 3D 结构完整性的具体倒逼**：
  1. **树干与枝下结构保留**：冠军 DetailView 夺冠的关键设计是新增了**高分树干投影（利用树皮与干形）**和底视图——若上游分割仅切出上冠 CHM 区域而丢失树干与下层主枝（如 ULS 严重遮挡），将直接丧失强判别特征；
  2. **邻树枝条串扰清理**：错分案例分析表明，林冠下层竞争强烈导致冠形畸变和残缺是分类失败主因（大于样本数影响），上游 3D 实例分割必须解决交错冠层的归属剥离问题。
- **协同价值**：FOR-species20K 与同团队的 FOR-instance 形成“3D 全景单木分割 → 单木树种识别”标准上下游闭环，可直接串联构建端到端全自动森林 3D 智慧清查流。

## 4. 局限性与可复用资产
- **局限性**：
  - 90% 样本集中在欧洲温带/北方林，热带高多样性林分与亚洲亚热带树种代表性不足；
  - MLS 数据仅涵盖 8 个树种，且均基于人工精分单木，未系统评估自动分割噪声（欠/过分割点云）输入下各模型的鲁棒性衰减；
  - 仅依赖纯 3D 几何（未纳入点云强度或光学光谱），阔叶林近缘种与受压小树识别仍有较大提升空间。
- **可复用资产**：
  - **全套开源数据 + 7 模型代码 + 预训练权重**：Zenodo 仓库 [FOR-species20K (zenodo.org/records/13255198)](https://zenodo.org/records/13255198)（内含 `submission_data_code/code/*.zip` 及官方训练/测试划分，配套 Codabench 评测榜单）；
  - **高性价比工程基线**：**DetailView**（多视角深度图 + 树干局部特写 + 树高融合 + 加权采样）是目前工业部署性价比最高的纯 LiDAR 树种分类基线；
  - **关联技术专题**：[[痛点_跨区域跨传感器泛化与少样本]]、[[范式_3D点云端到端实例分割]]、[[痛点_树冠粘连与下层木遮挡]]。
