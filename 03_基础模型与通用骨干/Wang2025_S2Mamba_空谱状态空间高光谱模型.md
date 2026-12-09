---
title: "S²Mamba: A Spatial-spectral State Space Model for Hyperspectral Image Classification"
authors:
  - "Wang, Guanchun"
  - "Zhang, Xiangrong"
  - "Peng, Zelin"
  - "Zhang, Tianyang"
  - "Jiao, Licheng"
year: 2025
journal: "IEEE Transactions on Geoscience and Remote Sensing"
domain: "基础模型与通用骨干"
sensor: "高光谱"
platform: "机载高光谱(AVIRIS / ROSIS / CASI-1500)"
method_family: "空谱状态空间模型(Mamba) / 线性复杂度骨干"
scene_type: "农田、城市复杂纹理与校园林木混合场景"
dataset_scale: "无预训练（单场景监督训练）；评测于 Indian Pines、Pavia University、Houston 2013（沿用 SpectralFormer 不相交划分）"
key_metrics: "仅 ~0.12M 参数、O(4N+2K) 线性复杂度；OA：Indian Pines 97.92%、PaviaU 97.81%（Trees 97.73%）、Houston 2013 93.36%（Tree 98.20%）"
code_url: "https://github.com/PURE-melo/S2Mamba"
zotero_item: "zotero://select/library/items/35E4UZZA"
zotero_pdf: "zotero://open-pdf/library/items/4QVAJJGD"
concepts:
  - "范式_高光谱空谱表征与降维"
status: "已梳理"
rating: 4
---

# S²Mamba (2025) — 线性复杂度双向空谱状态空间高光谱骨干网络

> **原文**：S²Mamba: A Spatial-spectral State Space Model for Hyperspectral Image Classification | [在 Zotero 中查看](zotero://select/library/items/35E4UZZA) | [打开 PDF](zotero://open-pdf/library/items/4QVAJJGD)

## 1. 一句话组件定位（TL;DR）
为突破 Transformer 在高光谱空谱长程建模中的二次方复杂度 $O(N^2 + K^2)$ 与参数冗余瓶颈，首次将选择性状态空间模型（Mamba）引入高光谱分类，构建仅 **0.12M 参数**、线性复杂度 $O(4N + 2K)$ 的极简双维空谱骨干 `S²Mamba`，并通过逐像元竞争门控（SMG）自适应权衡均质区光谱主导与复杂纹理区空间主导的融合难题。

## 2. 核心架构与可插拔模块拆解
1. **浅层输入映射**：
   - 给定高光谱立方体 Patch $X \in \mathbb{R}^{P \times P \times K}$，先经单层 $1 \times 1$ 卷积嵌入至低维隐空间 $E \in \mathbb{R}^{P \times P \times D}$（论文中默认仅堆叠 $H=1$ 层，$D=64$），随后并行输入空间扫描与光谱扫描两条 SSM 支路。
2. **四向空间交叉扫描模块（Patch Cross Scanning, PCS）**：
   - 将 $P \times P$ 空间 Patch 按上→下、下→上、左→右、右→左 4 条路径展平为像元序列，送入输入依赖的选择性 SSM（参数 $B, C, \Delta$ 由输入动态生成），递推聚合全局空间上下文后再按逆变换翻转/转置融合回 $Y \in \mathbb{R}^{P \times P \times K}$，复杂度 $O(4N)$（$N=P^2$）。
3. **双向光谱扫描模块（Bi-directional Spectral Scanning, BSS）**：
   - 将空间维展平得到 $S \in \mathbb{R}^{K \times P^2}$，沿连续光谱维执行正向（短波→长波）与反向（长波→短波）两次选择性 SSM 扫描，打破单向 SSM 的因果局限，以线性复杂度 $O(2K)$ 充分捕获全谱段连续吸收趋势并输出光谱增强特征 $P$。
4. **空谱竞争混合门控（Spatial-Spectral Mixture Gate, SMG）**：
   - **物理动机**：均质地物内部缺乏空间纹理、强依赖光谱曲线；而复杂边界/纹理区强依赖空间上下文，盲目拼接易引入冲突噪声。
   - **逐像元动态门控与冗余剪枝**：采用 2 层 FC + GELU + Softmax 为每个空间位置预测一对竞争概率权重 $\tilde{M}_0, \tilde{M}_1 \in \mathbb{R}^{P \times P \times 2}$，并引入阈值 $\tau=0.1$ 硬截断低贡献分支：
     $$F = (\tilde{M}_0 \cdot \mathbb{1}(\tilde{M}_0 > \tau)) \odot Y + (\tilde{M}_1 \cdot \mathbb{1}(\tilde{M}_1 > \tau)) \odot P$$
   - 消融实验证实 SMG 在 3 个数据集上均带来稳定增益（如 Indian Pines 从 97.19% → 97.92%）。

## 3. 预训练规模、核心实验与效率表现
- **训练规模与极端轻量化**：无大规模预训练，逐数据集从零训练（单张 RTX 4090 24GB，AdamW lr=1e-4，400 epochs，batch size=64，Patch 尺寸 IP=7 / PU=11 / Houston=9）。模型参数量仅约 **0.12M**，计算复杂度 $O(4N + 2K)$ 远低于 Transformer 的 $O(N^2 + K^2)$，参数量与训练耗时均显著优于 SpectralFormer、SSFTT、morphFormer 与 GraphGST。
- **核心基准成绩（沿用 SpectralFormer 不相交划分）**：
  - **Indian Pines (200 波段, 20 m)**：OA **97.92%** / AA **98.88%** / $\kappa$ **0.9761**（超 GraphGST +0.86%，超 SpectralFormer 81.76% 达 +16.16%）。
  - **Pavia University (103 波段, 1.3 m)**：OA **97.81%** / AA **97.14%** / $\kappa$ **0.9705**（超 SpectralFormer +6.74%、超 GraphGST +11.42%；Trees 类 97.73%）。
  - **Houston 2013 (144 波段, 2.5 m)**：OA **93.36%** / AA **94.09%** / $\kappa$ **0.9279**（超 GraphGST +2.56%；Tree 类 98.20%，且定性图显示能准确识别阴影遮挡下的道路）。
- **组件消融（Indian Pines / PaviaU / Houston2013 OA）**：仅 PCS（96.45% / 96.42% / 90.78%）→ 仅 BSS（96.51% / 96.24% / 92.19%）→ PCS+BSS（97.19% / 97.17% / 92.74%）→ PCS+BSS+SMG（**97.92% / 97.81% / 93.36%**）。
- **开源情况**：PyTorch 代码发布于 [S2Mamba GitHub](https://github.com/PURE-melo/S2Mamba)。

## 4. 迁移到“树冠提取 / 树种分类”的可行性与改法
- **可行性评估（4/5，极具潜力的轻量级可插拔“空谱特征提取 Block”）**：
  - **为何契合林冠高光谱任务**：
    1. **大分辨率 + 高波段数算力破局**：亚米级无人机森林高光谱往往兼具高空间像素数与 200–400 窄波段，S²Mamba 的线性复杂度 $O(4N+2K)$ 与 0.12M 极轻参数使其非常适合替换高耗显存的空谱 Transformer 模块，用于大图密集编码或端侧部署。
    2. **SMG 门控天然适配树冠“边界-内部”异质性**：树冠内部叶片光谱均质区需要 BSS 光谱主导以区分近缘树种，而树冠边缘与林隙交界需要 PCS 空间纹理主导以界定轮廓，SMG 逐像元竞争机制非常值得直接复用。
  - **潜在坑点与针对性改法**：
    1. **输入层固定波段耦合、缺乏跨传感器预训练**：前端 $1 \times 1$ 卷积绑定了数据集波段数 $K$，无波长感知与大规模预训练；**改法**是将前端替换为 HyperFree 的波长权重字典或 HyperSL 的多尺度 1D Tokenizer，或作为下游微调轻量融合头接在预训练骨干之后。
    2. **单层 Patch 分类架构不能直接做树冠实例分割**：原网络仅 $H=1$ 层且面向中心像元分类，缺乏多尺度空间下采样与实例解码头；**改法**是将「PCS + BSS + SMG」封装为标准残差块，堆叠为 4 阶段金字塔编码器接入 Mask2Former / U-Net 解码器，或与 LiDAR CHM 特征图做双模态 Mamba 融合（参考 #26 DFTD 的 DSSM 思路）。

- **关联技术专题卡**：[[范式_高光谱空谱表征与降维]]

> [!note]- Zotero 原始笔记与批注
> - **Zotero 笔记**：Comment: 12 p/ages, 7 figures
