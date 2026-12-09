---
title: "Automated forest inventory: Analysis of high-density airborne LiDAR point clouds with 3D deep learning"
authors:
  - "Xiang, Binbin"
  - "Wielgosz, Maciej"
  - "Kontogianni, Theodora"
  - "Peters, Torben"
  - "Puliti, Stefano"
  - "Astrup, Rasmus"
  - "Schindler, Konrad"
year: 2024
journal: "Remote Sensing of Environment"
domain: "树冠提取"
sensor: "LiDAR点云与CHM"
platform: "ALS-HD / ULS (无人机与直升机高密 LiDAR, RIEGL VUX-1 / MiniVUX-1, 498–9,529 pts/m²)"
method_family: "ForAINet: 稀疏3D U-Net (MinkowskiEngine) + 层次语义/3D偏移/5D嵌入三头多任务 + ScoreNet NMS + 几何属性反演"
scene_type: "跨国5大林区 (捷克/挪威针叶林、澳大利亚干硬叶桉树林、新西兰辐射松人工林、奥地利冲积阔叶林)"
dataset_scale: "FOR-instance (剔除 NIBIO2): 67 个样地 (42 训练 / 14 验证 / 11 测试), 5 语义类, 1,130+ 精细标注单木"
key_metrics: "单木实例分割 F-score > 85% (3D点云 IoU≥0.5), 5类语义分割 mIoU > 73%; 冠层参数(树高/冠径/冠体积)反演高精度, DBH与树位受机载视角限制精度偏低"
code_url: "https://github.com/bxiang233/ForAINet"
zotero_item: "zotero://select/library/items/DBHJJ9PS"
zotero_pdf: "zotero://open-pdf/library/items/IRBUJUYQ"
concepts:
  - "范式_3D点云端到端实例分割"
  - "策略_多任务协同分割与属性反演"
  - "痛点_树冠粘连与下层木遮挡"
  - "痛点_跨区域跨传感器泛化与少样本"
status: "已精读梳理"
rating: 5
---

# ForAINet：高密度机载 LiDAR 纯 3D 深度学习全景分割与自动森林清查 (2024)

> **原文**：Automated forest inventory: Analysis of high-density airborne LiDAR point clouds with 3D deep learning | [在 Zotero 中查看](zotero://select/library/items/DBHJJ9PS) | [打开 PDF](zotero://open-pdf/library/items/IRBUJUYQ)

## 1. 一句话研发定位（TL;DR）
本文（ETH Zürich + NIBIO）提出了高密度机载 LiDAR 森林自动清查的里程碑开源框架 **ForAINet**：以 **MinkowskiEngine 稀疏 3D U-Net** 为共享骨干，并行联合求解**5 类部件语义分割、二分类树/非树层次约束与“3D 质心偏移 + 5D 对比嵌入”双路单木实例分割**，并首创森林点云专用增强 **TreeMix**，在跨国基准 FOR-instance 上实现 **单木 F-score >85%、5 类语义 mIoU >73%**，随后衔接可解释几何模块一站式输出 DTM、林分密度、树高、冠径、冠体积、活冠体积、DBH 与树位。

## 2. 核心痛点与动机
1. **2.5D CHM 的结构盲区与多步级联管线的脆弱性**：传统 CHM 法及基于 CHM 的 2D CNN（如 Straker 2023）仅能看见主林冠表层，系统性漏检中间层与林下被压木；而早期 3D 方案多采用“逐步贪心级联”（先地面滤波→再树干检测→再聚类，如 Windrim & Bryson 2020; Wielgosz 2023），环节间超参数强耦合，跨林区/跨传感器极难迁移。
2. **多任务孤立割裂**：林分语义（地面/低矮植被）、单木实例 ID 与单木部件语义（树干/活枝/死枝）高度内生关联，拆开做不仅浪费算力，也失去了跨任务协同监督增益。
3. **森林点云地理极度不均衡与专用数据增强缺失**：FOR-instance 中挪威 NIBIO 独占 37 个训练样地，而捷克、澳洲、奥地利仅各 1 个训练样地；既有方法仅用简单旋转/镜像/抖动，缺乏针对森林弯曲树干、冠层遮挡稀疏和跨林分树形组合的专用增强。

## 3. 算法架构与核心机制（工程拆解）
整体采用 **“3D 深度全景分割网络（ForAINet） + 可解释几何属性反演”** 两阶段设计：

### 3.1 预处理、多维采样平衡与森林专用增强（TreeMix）
- **均匀体素降采样与输入特征**：全点云以 **$20\times 20\times 20\text{ cm}^3$**（上限 125 pts/m³）随机保留单点以统一超高密度；默认输入仅用重心归零的 $(x,y,z)$ 坐标，并系统对比了追加强度/回波号/扫描角以及局部二阶矩特征值几何描述符（线性度、平面度、球度、垂直度、特征熵等）。
- **圆柱采样与 4 种平衡策略**：按语义类频率平方根倒数 $P_i \propto \sqrt{1/N_i}$ 随机抽中心点，截取半径 **8 m** 的垂直圆柱（可完整覆盖单株大树）作为训练块；同时测试了语义损失类加权、**高度对数反比加权**（重点补偿机载视角下近地面稀疏点的权重）以及地理区域重加权。
- **森林专用增强三板斧**：
  1. 除常规抖动、Z 轴旋转、$[0.9, 1.1]$ 各向异性缩放、镜像外，引入 **50% 概率随机丢弃 40% 点**，显式模拟林冠遮挡与林下稀疏；
  2. **3D 弹性形变**：在粒度 $[0.2, 0.8]\text{ m}$ 网格生成幅度 $[0.4, 1.6]\text{ m}$ 的平滑高斯形变场并三线性插值，逼真模拟弯曲树干；
  3. **TreeMix（首创）**：借鉴 Mix3D/CoSMix，从源圆柱（可跨样地甚至跨国）随机抽取单木实例并施加随机变换后，替换目标圆柱中被移除的树；**关键约束**：仅当新插入树与目标点云的重叠率 **<10%** 时才接受，严格契合人工标注中不同树 ID 不穿插的物理逻辑。

### 3.2 共享稀疏 3D U-Net 与三头并行全景分割架构
- **共享骨干**：基于 `MinkowskiEngine`（Torch-Point3D）的子流形稀疏 3D 卷积 U-Net，高效提取每个点的 16 维 3D 特征。
- **头 1：层次化语义分割分支**：MLP 输出 5 类分数（地面、低矮植被、树干、活枝、死枝）做 5 类交叉熵监督；同时额外串接一层隐藏层输出**二分类（树 vs 非树）概率**并用交叉熵显式监督，把“标签层次结构”注入网络。推理时非树点直接排除出单木实例聚类。
- **头 2 + 头 3：双表征互补实例分割分支**：
  - **3D 质心偏移头**：预测逐点指向所属单木中心的 3D 偏移向量，由**余弦方向损失 + $L_1$ 端点距离损失**联合监督；推理时将点坐标加偏移后，用阈值 **0.3 m** 的简单区域生长聚出候选树。
  - **5D 对比嵌入头**：将每点映射至 5 维特征空间，用对比损失拉近同树点、推远异树点（较 3D 偏移多出的 2 维可编码几何中心以外的形态差异，实验证实维度 >5 无明显增益）；推理时在 5D 空间用带宽 **0.6** 的 **Mean-Shift** 聚出第二组候选树。
- **ScoreNet 融合去重与块合并**：两路无监督聚类产生的冗余候选输入轻量级 3D U-Net **ScoreNet**，回归每个候选与真值树的最大期望 IoU，按分数贪心 **NMS** 输出最终实例。测试时按规则 $(x,y)$ 网格滑窗采样重叠圆柱，**改进块合并规则**：按交集占**较小实例**的比例最大（而非占并集 IoU）贪心合并跨块截断树，最后用最近邻把体素降采样丢弃的原始点全部恢复语义与实例 ID。

### 3.3 学习无关的透明几何属性反演
- **DTM**：用语义地面点构建 0.5 m 格网 Voronoi 最近邻插值。
- **林分密度**：单木总数 ÷ 全部树点 2D 投影凸包面积。
- **树高**：单木点云先做 **HDBSCAN** 聚类过滤冠顶离群飞点/突枝，取主簇最高点减对应位置 DTM 高程。
- **冠径**：活枝+死枝投影至 $(x,y)$ 平面，用 **Welzl 算法**求最小包围圆直径。
- **冠体积 & 活冠体积**：HDBSCAN 去噪后计算主簇 **3D 凸包体积**（单独计算仅含活枝的“光合有效冠体积”）。
- **DBH & 树位**：提取胸高 1.3 m $\pm 0.5\text{ m}$（不足 10 点则自动扩大高程区间）内的树干语义点投影至 2D，**HDBSCAN 滤除误分噪点 + RANSAC 圆拟合**，直径为 DBH、圆心为树干位置。

## 4. 数据集、实验设计与关键定量结论
- **基准与划分**：使用 **FOR-instance**（Puliti et al., 2023，无人机/直升机载 RIEGL VUX-1/MiniVUX-1，剔除缺少 DBH 及下层木漏标的 NIBIO2），共 **67 个样地**（42 训练 / 14 验证 / 11 测试），涵盖 5 国迥异林型与密度梯度：CULS（捷克赤松，2,585 pts/m²）、NIBIO（挪威云杉为主，9,529 pts/m²）、RMIT（澳洲桉树，498 pts/m²）、SCION（新西兰辐射松，4,576 pts/m²）、TUWIEN（奥地利冲积阔叶林，1,717 pts/m²）。
- **严格 3D 点云评估协议**：借鉴计算机视觉标准，按 3D 点集 **IoU $\ge 0.5$** 判定 TP（解决传统仅凭距离匹配对林分密度敏感的弊病），并引入边界贴合度指标 **Coverage ($\text{Cov} = \frac{1}{N_{gt}}\sum \max_j \text{IoU}(I_i^{gt}, I_j^{pre})$)**。因 FOR-instance 未对下层被压木单独标实例 ID（归入 low vegetation），定量指标仅统计高于样地最高树 1/3 的优势/主林层树，下层木以可视化定性检验。
- **核心定量与工程结论**：
  - **全景分割 SOTA 性能**：ForAINet 在 FOR-instance 测试集上取得单木实例分割 **F-score > 85%**、5 类部件语义分割 **mIoU > 73%**，大幅超越常用商业/开源点云处理软件基线。
  - **层次二分类显式监督有效**：尽管树/非树二分类可由 5 类聚合推导，显式增加二分类分支与损失提供了标签层次先验，可显著减少树体点与地面/低矮植被的跨层混淆。
  - **双嵌入 + 传统聚类优于端到端网络聚类**：将“3D 几何偏移+区域生长”与“5D 对比嵌入+Mean-Shift”双路候选交给 ScoreNet 排序 NMS，比单一分支或纯网络聚类更稳健。
  - **生物物理属性反演规律**：基于高精度 3D 部件与实例分割反演出的**冠层参数（树高、冠径、冠体积、活冠体积）及林分级 DTM/株数密度精度很高**；而 **DBH 与精确树干位置**受限于机载自上而下扫描的树冠遮挡与低处树干点稀疏，反演可靠性明显低于地面 TLS。

## 5. 局限性、可借鉴点与研发启发
- **局限性**：
  1. **非完全端到端，仍依赖超参聚类与两阶段 ScoreNet**：推理阶段包含区域生长（0.3 m）、Mean-Shift（带宽 0.6）、ScoreNet 打分、NMS 以及重叠圆柱块合并多个手工衔接模块，速度与扩展性受限（这正是作者团队次年推出纯端到端 Transformer 框架 **ForestFormer3D** 的直接动机）。
  2. **地理不均衡与机载树干观测物理上限**：部分区域仅 1 个训练样地，且机载高密点云在郁闭林下仍难获取足够 1.3 m 树干环面点，导致 DBH 反演误差偏大。
  3. **固定 8 m 圆柱半径**：面对热带巨树或超大冠幅古树时需手工调整圆柱半径，跨极端生物群系适应性有待提升。
- **研发启发**：
  - **“TreeMix + 随机丢点 + 弹性形变”是森林 3D 点云增强黄金组合**：尤其 TreeMix 强制新插入树重叠率 <10% 的碰撞检测逻辑，可以直接移植到任何 3D 森林实例分割或跨传感器域泛化训练管线中。
  - **“深度网络只做最难的分割，几何算法做可解释反演”的工程哲学**：作者将深度学习严格限定在语义+实例分割阶段，而树高/冠径/冠体积/DBH 全部采用 HDBSCAN + Welzl + 3D 凸包 + RANSAC 等完全透明的几何算子，既保证林业业务可审计性，又大幅降低端到端回归的过拟合风险。
  - **改用“交集/小实例”准则合并分块实例**：大场景滑窗推理时，传统按 IoU 合并极易漏合在边界处被切得很碎的半棵树，改用“交集占较小实例比例”是极为实用的工程 Trick。

## 关联技术专题卡
- [[范式_3D点云端到端实例分割]]
- [[策略_多任务协同分割与属性反演]]
- [[痛点_树冠粘连与下层木遮挡]]
- [[痛点_跨区域跨传感器泛化与少样本]]

> [!note]- Zotero 原始笔记与批注
> - **Zotero 笔记**：已读
> - **P.1**（核心痛点）：`(1) the bias introduced by the relatively low detection rates, caused by the omission of non-dominant trees, and (2) a lack of transferability across different forest conditions and datasets.`
> - **P.2**（相关工作与潜在应用）：`CHM based segmentation by using YOLOv5 network.` / `PointNet++` / `erive a suite of useful tree analytics and insights from per-tree ALS-HD data, such as species` / `owth trajectory` / `segment the raw scan data into individual trees.`
> - **P.3**（任务拆解与数据增强空白）：`only the localization of individual trees, or the segmentation of tree crowns, or the segmentation of a given, individual tree into its components` / `D projections onto the ground, and to derive crown attributes such as the area, width or overlap` / `A few studies have proposed pipelines that greedily carry out several tasks step by step (Wielgosz et al.,2023;Windrim and Bryson,2020), or have collected existing solutions for individual tasks into a common software package (Roussel et al.,2020). S` / `rotation, mirroring and coordinate jittering` / `ot aware of data augmentation strategies that take into account the specific characteristics of LiDAR point clouds`
> - **P.4**（手工几何特征）：`eigenvalues of the local second moment matrix,`
> - **P.5**（森林专用增强）：`TreeMix, a dedicated data augmentation strategy for forest point clouds`
> - **P.6**（网络分支与嵌入维度）：`semantic segmentation branch` / `instance segmentation branch` / `3D offset vector` / `5-dimensional embedding space` / `in line with existing literature` / `did not produce significant accuracy gains`
> - **P.7**（属性反演几何算子）：`at plot level, a digital terrain model (DTM) of the plot and its stand density; and for each individual tree the height, crown diameter, crown volume, crown volume of live branches, DBH and location.` / `HDBSCAN` / `crown points (live branches and dead branches) to the (x, y)-plane and find their smallest enclosing circle with Welzl’s algorithm (Welzl, 1991). The diameter of this enclosing circle is our estimated crown diameter (Fig. 1).` / `ind all stem points within a given height range around the breast height, project them onto the (x, y)-plane, and fit a circle to them (Fig. 1). Specifically, we use a default height interval of ±0.5 m around the breast height, but increase that interval if necessary to ensure that at least 10 points are found. Additionally, we filter the projected 2D stem points with HDBSCAN clustering to remove isolated points due to stem segmentation errors.`
> - **P.8**（评估匹配）：`find the predicted instance with the highest IoU score, formally:`
