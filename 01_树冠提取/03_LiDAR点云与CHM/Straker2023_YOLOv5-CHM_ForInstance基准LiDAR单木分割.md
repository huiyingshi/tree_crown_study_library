---
title: "Instance segmentation of individual tree crowns with YOLOv5: A comparison of approaches using the ForInstance benchmark LiDAR dataset"
authors:
  - "Straker, Adrian"
  - "Puliti, Stefano"
  - "Breidenbach, Johannes"
  - "Kleinn, Christoph"
  - "Pearse, Grant"
  - "Astrup, Rasmus"
  - "Magdon, Paul"
year: 2023
journal: "ISPRS Open Journal of Photogrammetry and Remote Sensing"
domain: "树冠提取"
sensor: "LiDAR点云与CHM"
platform: "ULS / UAV-LS (RIEGL VUX-1 / MiniVUX-1, 498–9529 pts/m²) 及抽稀模拟中低密度 ALS (50 / 10 pts/m²)"
method_family: "CHM伪彩色映射 + YOLOv5l-seg 2D实例分割 CNN"
scene_type: "跨国多林型 (5国6子集: 寒温带针叶林、温带针叶/阔叶林、干硬叶桉树林、辐射松人工林)"
dataset_scale: "FOR-instance 国际基准: 80 个原始样地 (切分后 82 块点云, 5.77 ha), 4,192 株人工3D标注树 (70% 训验 56 样地 / 30% 测试 26 样地)"
key_metrics: "测试集 ITC 分割 F1 = 0.74, 全林木检测率 DET% = 64% (领先 Silva2016 传统法 +41% F1 / +33% DET%), 冠面积 RMSE = 3.19 m²; 抽稀至 50/10 pts/m² 仍达 F1 = 0.69 / 0.62"
code_url: "文中声明公开 (Straker 2023, 提取文本未含具体URL)"
zotero_item: "zotero://select/library/items/KDZ2FR6S"
zotero_pdf: "zotero://open-pdf/library/items/2RFMLSVD"
concepts:
  - "痛点_跨区域跨传感器泛化与少样本"
  - "痛点_树冠粘连与下层木遮挡"
status: "已精读梳理"
rating: 4
---

# Straker2023：基于 YOLOv5-seg 与 CHM 伪彩色图的跨林型 LiDAR 单木分割 (2023)

> **原文**：Instance segmentation of individual tree crowns with YOLOv5: A comparison of approaches using the ForInstance benchmark LiDAR dataset | [在 Zotero 中查看](zotero://select/library/items/KDZ2FR6S) | [打开 PDF](zotero://open-pdf/library/items/2RFMLSVD)

## 1. 一句话研发定位（TL;DR）
本文针对传统 CHM 单木分割算法**严重依赖树种/林分先验调参、跨林区迁移困难、大面积计算慢**的痛点，提出了一套轻量高效的 **2.5D LiDAR → 相对高度伪彩色图 → YOLOv5l-seg 实例分割**全自动流水线，并在国际多国基准 **FOR-instance**（4,192 株树）上首次系统验证了 CNN 在 498–9529 pts/m² 至 10 pts/m² 常规机载密度下的显著优势（最优 F1 = **0.74**，10 pts/m² 时仍达 **0.62**，全面碾压传统 Voronoi 剖分法）。

## 2. 核心痛点与动机
1. **传统 ITC 管线的先验调参瓶颈**：以 `lidR` / `PyCrown` 中常见的局部极大值 + 分水岭/区域生长/Voronoi 剖分（如 Silva et al., 2016; Dalponte & Coomes, 2016）为例，搜树顶核尺寸、冠幅生长阈值、去噪高度均需事先掌握林分结构与树高-冠幅关系，跨林型、跨龄组或跨点密度时往往只能靠经验反复试错。
2. **纯 3D 点云深度学习在大尺度低密度 ALS 上的落地门槛**：早期 PointNet++ 等 3D 网络主要依赖超高密度 TLS 点云，而实际大面积林业业务仍以低密度有人机 ALS（10–50 pts/m²）为主；将点云转为易大规模生成的 2D CHM 并借助成熟的实时实例分割 CNN（YOLOv5 v7），兼具高精度、免手工调参与极高推理速度。
3. **跨国多林型与低密度退化评测空白**：此前缺少在统一跨国基准数据集上同时检验“深度学习 vs 传统方法”和“超高密 ULS → 常规 ALS 密度退化”的系统对照实验。

## 3. 算法架构与核心机制（工程拆解）
整套方案将 3D LiDAR 降维为 **2.5D CHM 伪彩色影像**，再交由 2D 单阶段实例分割网络处理：

### 3.1 点云归一化、多档抽稀与无空洞 CHM 构建
- **地形归一化**：地面/非地面分类后，用 kNN 反距离权重（IDW）生成 1 m DTM，点云减 DTM 完成高程归一化。
- **4 档点密度场景设计**：原始密度（498–9,529 pts/m²）、统一基准高密 **498 pts/m²**（对齐原数据最低密度子集 RMIT）、高密有人机模拟 **50 pts/m²**、常规业务 ALS 模拟 **10 pts/m²**（随机丢弃点抽稀）。
- **自适应分辨率 CHM**：按像素最高点栅格化，并以“不产生空像元的最小分辨率”为原则确定 CHM 像元尺寸——原始与 498 pts/m² 用 **0.2 m**，50 pts/m² 用 **0.5 m**，10 pts/m² 用 **0.75 m**。

### 3.2 消除绝对树高漂移的 CHM 伪彩色编码
- 为适配 RGB 输入的预训练 YOLOv5 并防止不同树高林分的色彩尺度失配，对每幅 CHM 执行**单图相对高度标准化**：
  1. Z-score 标准化：像素减全图均值再除标准差；
  2. 非负平移：加上最小值消除负数；
  3. 相对拉伸：除以最大值并乘 100 映射至 `[0, 100]`；
  4. 渲染为 `640 × 640` 像素的 `ggplot2` **`inferno` 伪彩色 RGB 图**。
- **参考真值编译**：仅保留天底视角 CHM 可见树（占全集 89%），按对应场景分辨率生成最高点 Tree ID 栅格，空像元经 3×3 多数投票填补，提取连通域的 2D 凸包作为 ITC 分割多边形、极值坐标作为包围盒。

### 3.3 YOLOv5l-seg 架构与小样本两阶段训练
- **模型架构**：采用 `YOLOv5l-seg`（v7 实例分割版），由 CSPDarknet 主干 + PANet 特征金字塔颈部 + 目标检测头 + 类似 YOLACT 的 3 层 SiLU **Prototype Mask 掩码分支**组成；总损失含包围盒回归、掩码回归、目标置信度与类别 BCE 损失，加载 COCO `640×640` 预训练权重以缓解林分样本量偏小问题（AdamW 优化器）。
- **两阶段防过拟合训练策略**：
  1. 先在 45 训练 / 11 验证样地上训练 400 epochs，以 COCO 加权指标 $0.1 \times \text{mAP}_{0.5} + 0.9 \times \text{mAP}_{0.5:0.95}$ 锁定不过拟合的最优 epoch 数；
  2. 随后将全部 **56 个训练+验证样地**合并，按第一步锁定的最优 epoch 数重训最终模型，充分榨干小样本标注数据。
- **推理后处理**：使用训练期最高 F1 对应的置信度阈值 + 默认 IoU 阈值做 NMS，直接输出每个树冠的多边形顶点与包围盒。
- **传统对比基线（TESSELLATION）**：采用 `lidR` 实现的 Silva et al. (2016) 局部极大值 + Voronoi 剖分，在测试集上遍历搜索核尺寸（2, 3.5, 4, 6, 8 像素）择优对比，并将 CHM 分割反投影至点云以完全一致的方式转凸包评估。

## 4. 数据集、实验设计与关键定量结论
- **FOR-instance 跨国数据集**：涵盖 5 国 6 个子集、80 个原始 UAV-LS 样地（RIEGL VUX-1 / MiniVUX-1，总标注面积 **5.77 ha**，**4,192 株** CloudCompare 人工 3D 标注树）：
  - NIBIO（挪威寒带针叶，20 样地，575 株，9,529 pts/m²）
  - NIBIO2（挪威寒带针叶，50 样地，3,062 株，1,175 pts/m²）
  - CULS（捷克温带针叶，3 样地，47 株，2,585 pts/m²）
  - TUWIEN（奥地利温带阔叶，1 大样地，150 株，1,717 pts/m²）
  - RMIT（澳大利亚干硬叶桉树，1 大样地，223 株，498 pts/m²）
  - SCION（新西兰纯针叶，5 样地，135 株，4,576 pts/m²）
  - 分层切分 70%（56 样地）训验 / 30%（26 样地）测试（单大样地 TUWIEN/RMIT 按 70/30 空间切分且保证整树不截断，合计 82 块点云）。
- **双轨评估指标**：按 IoU > 0.5 判定 TP（计算 Precision、Recall、F1 与 TP 平均 IoU，分母为 CHM 可见树）；同时定义**全林木检测率** $\text{DET\%} = \text{TP}_{\text{bbox}} / N_{\text{all\_trees}}$（分母包含全部被遮挡下层木）。
- **核心定量结论**：
  - **高密对比优势**：最优 YOLOv5 模型在测试集上实现 ITC 分割 **F1 = 0.74**、全林木检测率 **DET% = 64%**，较需先验参数的传统 Silva (2016) Voronoi 剖分法在 **F1 上领先 41%、DET% 上领先 33%**。
  - **树冠面积估算精度**：最优 YOLO 输出的 ITC 投影面积与参考真值高度一致，**RMSE = 3.19 m²**，具备单木级属性提取实用性。
  - **低密度 ALS 退化鲁棒性**：当点密度大幅抽稀至 **50 pts/m²**（0.5 m CHM）和 **10 pts/m²**（0.75 m CHM）时，YOLOv5 的 F1 仅温和下降至 **0.69** 和 **0.62**，依然领先传统先验方法 **27%–34%**，证实其可直接落地于常规低密度有人机 ALS 业务生产。

## 5. 局限性、可借鉴点与研发启发
- **局限性**：
  1. **2.5D CHM 的下层木“物理盲区”**：全数据集仅有 89% 的树在天底 CHM 上可见，导致即使最优模型的全林木检测率 DET% 也仅 64%，完全无法检出主林冠遮挡下的被压木与林下更新木（后续 ForAINet / ForestFormer3D 在同一数据集上通过纯 3D 点云将 F1 推升至 >85%）。
  2. **类别严重偏斜与空间自相关**：FOR-instance 中 91% 为针叶树，阔叶林（TUWIEN）和桉树林（RMIT）仅各占 1 个大样地且按同图 70/30 切分，存在空间自相关，跨地区零样本泛化能力未充分检验。
  3. **相对高度标准化丢弃绝对尺度线索**：每图单独 Z-score 拉伸虽统一了色带，但也抹去了绝对树高信息，可能干扰模型利用树高-冠幅异速比例先验。
- **研发启发**：
  - **低成本大面积业务的极佳基线**：当算力受限或仅有 10–50 pts/m² 常规 ALS 数据、且业务核心只关注主林层树冠投影时，“CHM 伪彩色化 + 2D 实例分割（YOLO-seg / Mask2Former）”是部署最快、泛化远胜传统 `lidR` 规则法的工程方案。
  - **小样本“两步锁 epoch 重训”技巧**：先 80/20 划验证集找到防过拟合拐点 epoch，再合并 100% 训验集按该 epoch 重训，非常值得在仅有几十个样地的林业遥感深度学习项目中复用。
  - **伪彩色通道升级空间**：本文仅把单通道相对 CHM 映射为伪彩色 RGB，后续完全可将 R/G/B 三通道替换为 `[相对CHM, 绝对CHM, 局部高度方差/强度/坡度]` 构成物理多通道 2.5D 张量，为 2D CNN 补回丢失的绝对尺度与冠层纹理信息。

## 关联技术专题卡
- [[痛点_跨区域跨传感器泛化与少样本]]
- [[痛点_树冠粘连与下层木遮挡]]
