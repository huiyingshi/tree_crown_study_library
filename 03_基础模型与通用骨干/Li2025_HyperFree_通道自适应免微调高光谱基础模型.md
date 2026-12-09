---
title: "HyperFree: A Channel-adaptive and Tuning-free Foundation Model for Hyperspectral Remote Sensing Imagery"
authors:
  - "Li, Jingtao"
  - "Liu, Yingyi"
  - "Wang, Xinyu"
  - "Peng, Yunning"
  - "Sun, Chen"
  - "Wang, Shaoyu"
  - "Sun, Zhendong"
  - "Ke, Tian"
  - "Jiang, Xiao"
  - "Lu, Tangwei"
  - "Zhao, Anran"
  - "Zhong, Yanfei"
year: 2025
journal: "CVPR 2025"
domain: "基础模型与通用骨干"
sensor: "高光谱"
platform: "机载高光谱(AVIRIS)为主 + 卫星多光谱补充"
method_family: "通道自适应免微调基础模型 / 提示工程(SAM范式)"
scene_type: "农田、湿地、机场、海岸带等多场景通用遥感解译"
dataset_scale: "Hyper-Seg 数据集：41,946 张机载 AVIRIS 高光谱影像（0.6–5.0 m，512×512，224 波段）+ fMoW/SpaceNet 多光谱，总计近 150K 影像与 1,544 万个自动掩码"
key_metrics: "免微调(1-prompt/zero-shot)：LongKou OA 93.39%、HanChuan OA 75.47%、HongHu HOCC F1 72.52%、Hermiston HCD F1 73.82% / IoU 58.51%"
code_url: "https://rsidea.whu.edu.cn/hyperfree.htm"
zotero_item: "zotero://select/library/items/GZRGH3IP"
zotero_pdf: "zotero://open-pdf/library/items/7RRLLDV6"
concepts:
  - "范式_SAM与视觉基础模型微调"
  - "痛点_跨区域跨传感器泛化与少样本"
  - "范式_高光谱空谱表征与降维"
status: "已梳理"
rating: 5
---

# HyperFree (2025) — 波长权重字典驱动的任意通道免微调高光谱分割基础模型

> **原文**：HyperFree: A Channel-adaptive and Tuning-free Foundation Model for Hyperspectral Remote Sensing Imagery | [在 Zotero 中查看](zotero://select/library/items/GZRGH3IP) | [打开 PDF](zotero://open-pdf/library/items/7RRLLDV6)

## 1. 一句话组件定位（TL;DR）
基于 SAM 提示分割元架构，通过“全谱段可学习波长权重字典”与“提示-掩码-特征空间交互（PMF）”，首次实现了面向任意波段数、任意波长组合的高光谱影像**免微调（1-prompt / zero-shot）**通用密集解译，打破了传统高光谱基础模型逐图微调与固定输入通道数的瓶颈。

## 2. 核心架构与可插拔模块拆解
1. **输入波段自适应机制（Channel-Adaptive Embedding）**：
   - 借鉴 NLP 词表思想，构建覆盖 400–2500 nm（10 nm 光谱分辨率，论文设计 221 个索引通道作为键）的可学习卷积权重字典 $\beta \in \mathbb{R}^{221 \times p \times p \times j}$。
   - 根据任意未知高光谱影像的真实波长元数据 $b = [b_1, \dots, b_n]$，动态检索并拼接卷积核 $W = g(b, \beta) \in \mathbb{R}^{n \times p \times p \times j}$，无需重训即可将任意通道数映射至统一维度的视觉 Token。
   - **双分支先验解耦**：参考经典星载传感器关键波段先验，将输入影像拆分为“关键波段 $X_k$”与“中间光谱子立方体 $X_c$”，分别使用独立字典 $\beta_k$ 和 $\beta_c$ 动态卷积编码后按元素相加：$T = f(X_k \mid b_k, \beta_k) + f(X_c \mid b_c, \beta_c)$。消融实验证明打乱真实波长顺序会导致 HC/HOCC/HCD 精度暴跌 5–40 个百分点，验证了字典的波长物理感知能力。
2. **骨干网络与全谱段提示预训练（Full-Spectrum Promptable Training）**：
   - 以 SAM（ViT-Base）元架构与预训练权重初始化，包含 Image Encoder、Prompt Encoder 与 Mask Decoder。
   - 训练阶段每次迭代随机采样全谱段通道子集并匹配对应波长，每图随机抽取 16 个掩码及每掩码 1–2 个点提示，采用加权 Focal + Dice 损失（$L = 20 L_f + L_d$）进行端到端提示分割训练。
   - **Hyper-Seg 自动数据引擎**：依据专家先验选出 9 个关键波段分组为多组 3 通道伪彩色影像，分别用 SAM-H 生成掩码并通过 NMS 去重融合，在无人工标注成本下自动构建高分辨率高光谱分割数据集。
3. **提示-掩码-特征空间交互模块（PMF Interactive Inferring）**：
   - 冻结预训练模型，先生成全图特征立方体 $D$ 与候选掩码集 $M \in \mathbb{R}^{h \times w \times k}$。
   - **Mode 1（提示→特征原型）**：利用包含点提示 $(x, y)$ 的最小有效掩码在 $D$ 上平均池化得到语义原型 $d(x, y)$。
   - **Mode 2（特征相似度→多掩码检索）**：计算所有候选掩码的特征均值并与 $d(x, y)$ 度量余弦相似度，配合任务特定阈值 $\tau$ 实现“单点提示召回全图同类多掩码”。
   - 统一支持 5 类免微调任务：多类分类（HC，每类 1 点）、单类分类（HOCC，目标点 + 类别先验 $\tau$）、目标检测（HTD，目标光谱匹配最近像素转点提示）、异常检测（HAD，零样本按掩码面积过滤大目标）、变化检测（HCD，零样本双时相掩码特征余弦距离）。

## 3. 预训练规模、核心实验与效率表现
- **预训练数据规模**：41,946 张机载 AVIRIS 高光谱影像（空间分辨率 0.6–5.0 m，尺寸 512×512，224 波段，400–2500 nm @ 10 nm），辅以 fMoW、SpaceNet 多光谱数据，Hyper-Seg 总计近 150K 张影像与 1,544 万个分割掩码（远高于 30 m 卫星级 HyperGlobal-450K 的空间细节分辨率）。
- **训练成本与参数规模**：基于 ViT-Base（SAM-B 量级），在 8×A100 GPU 上仅训练约 10 小时即完成预训练（AdamW，lr=8e-5，batch size=16）。
- **核心基准表现**：
  - **免微调（P-E，1-prompt / zero-shot）对比 5-shot 专有模型（5 任务 11 数据集）**：LongKou（270 波段）OA 93.39%（第 1，超 MambaHSI 92.65%）、HanChuan（274 波段）OA 75.47%（第 1）；HongHu HOCC F1 72.52%（第 1）、XiongAn HOCC F1 52.50%（第 1）；Beach1/Beach2 HAD 的 $\text{AUC}_{\text{ODP}}$ 分别达 1.9191 / 1.8697（均第 1）；Hermiston HCD 零样本 F1 73.82% / IoU 58.51%（第 1）。相比原版 SAM+PMF，各任务指标提升 10–30 个百分点。
  - **微调模式（P-T，8 任务 14 数据集）**：扩展至去噪（HD）、解混（HU）、目标跟踪（HOT）后，微调版 HyperFree 在绝大多数数据集上刷新 SOTA。
- **开源情况**：代码与 Hyper-Seg 数据集发布于 [HyperFree 项目页](https://rsidea.whu.edu.cn/hyperfree.htm)。

## 4. 迁移到“树冠提取 / 树种分类”的可行性与改法
- **直接复用可行性（极高，5/5）**：
  - **空间分辨率高度匹配**：预训练核心数据为 0.6–5.0 m 机载 AVIRIS 高光谱影像，相比 30 m 卫星基础模型（如 HyperSIGMA）更贴近无人机/机载亚米级林冠尺度。
  - **任意波段即插即用**：只要提供无人机高光谱仪（如 400–1000 nm VNIR 或 400–2500 nm 全谱段）的中心波长表，即可直接动态构建 Embedding 层，完美应对跨传感器/坏波段剔除场景。
  - **原生提示分割头契合树冠提取**：可直接将 LiDAR CHM 局部极大值（树顶点）或树干检测点作为 Point Prompts 输入 HyperFree 的 Prompt Encoder + Mask Decoder，实现“树顶提示→高光谱单木树冠分割”，再用 PMF 或轻量分类头完成少样本树种识别。
- **潜在坑点与针对性改法**：
  1. **密闭林冠粘连与伪标签偏差**：Hyper-Seg 掩码由 SAM-H 在 3 通道伪彩色图上自动生成，在密集郁闭林分中容易把相邻同种树冠合并成大斑块；建议在林区树冠标注集上冻结或 LoRA 微调 Image Encoder，并重点微调 Mask Decoder（结合树顶正提示 + 邻树负提示或边界损失）。
  2. **10 nm 离散波长字典的细粒度光谱损失**：树种区分常依赖 680–750 nm 红边窄带（2–5 nm 间隔），10 nm 步长查表可能将相邻精细波段映射到同一字典条目；改法是将最近邻查表替换为**连续波长线性插值/高斯核加权字典检索**，或在字典后增加窄带残差谱间卷积。
  3. **林冠阴影导致单点原型漂移**：PMF 依赖单点掩码均值余弦相似度，在同树种阳坡/阴坡冠层辐射差异大时易漏检（例如 HanChuan 上 AA 为 62.35% 低于 OA）；建议对每树种构造“阳面+阴面”多原型匹配，或切入 P-T 微调范式接入多尺度特征解码器。

- **关联技术专题卡**：[[范式_SAM与视觉基础模型微调]]、[[痛点_跨区域跨传感器泛化与少样本]]、[[范式_高光谱空谱表征与降维]]

> [!note]- Zotero 原始笔记与批注
> - **PDF 批注 (p. 23051)**：`from 400nm to 2500nm and the 10nm is of high spectral resolution currently, 221 index channels`
