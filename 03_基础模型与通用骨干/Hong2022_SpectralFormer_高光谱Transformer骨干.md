---
title: "SpectralFormer: Rethinking Hyperspectral Image Classification with Transformers"
authors:
  - "Hong, Danfeng"
  - "Han, Zhu"
  - "Yao, Jing"
  - "Gao, Lianru"
  - "Zhang, Bing"
  - "Plaza, Antonio"
  - "Chanussot, Jocelyn"
year: 2022
journal: "IEEE Transactions on Geoscience and Remote Sensing"
domain: "基础模型与通用骨干"
sensor: "高光谱"
platform: "机载高光谱(AVIRIS / ROSIS / CASI-1500)"
method_family: "高光谱序列Transformer骨干(GSE + CAF)"
scene_type: "农田、城市校园与林木混合地物分类"
dataset_scale: "无预训练（端到端单场景训练）；评测于 Indian Pines（695 训练/9,671 测试）、Pavia University（3,921/40,002）、Houston2013（2,832/12,197）3 个经典基准"
key_metrics: "Indian Pines（patch-wise 7×7）：OA 81.76%、AA 87.81%、κ 0.7919（较经典 ViT 提升约 +9.9% OA，pixel-wise 亦达 78.55% OA）"
code_url: "https://github.com/danfenghong/IEEE_TGRS_SpectralFormer"
zotero_item: "zotero://select/library/items/TGU3G7R7"
zotero_pdf: "zotero://open-pdf/library/items/8JVHTT3Y"
concepts:
  - "范式_高光谱空谱表征与降维"
status: "已梳理"
rating: 3
---

# SpectralFormer (2022) — 面向连续光谱序列建模的高光谱 Transformer 经典骨干

> **原文**：SpectralFormer: Rethinking Hyperspectral Image Classification with Transformers | [在 Zotero 中查看](zotero://select/library/items/TGU3G7R7) | [打开 PDF](zotero://open-pdf/library/items/8JVHTT3Y)

## 1. 一句话组件定位（TL;DR）
首次将高光谱分类从“局部空域卷积”重新审视为“连续光谱序列建模”问题，提出不依赖任何 CNN/RNN 前处理的纯 Transformer 高光谱骨干 `SpectralFormer`，通过**分组光谱嵌入（GSE）**捕获邻近波段局部吸收特征、通过**跨层自适应融合（CAF）**缓解浅层光谱记忆流失，成为后续大量高光谱 Transformer 与基础模型的奠基性基线。

## 2. 核心架构与可插拔模块拆解
1. **分组光谱嵌入（Group-wise Spectral Embedding, GSE）**：
   - 针对经典 ViT 逐波段线性映射（BSE）丢失连续光谱局部吸收谷形态的缺陷，以滑窗重叠方式聚合每个波段 $q$ 周围 $n$ 个邻近波段 $x_q = [x_{q-\lfloor n/2\rfloor}, \dots, x_{q+\lfloor n/2\rfloor}]^T \in \mathbb{R}^{n \times 1}$，经共享线性投影 $W \in \mathbb{R}^{d \times n}$ 生成局部光谱组 Token（$\dot{A} = W g(x)$）。
   - **空谱双模式灵活输入**：支持单像元（pixel-wise）直接输入，也支持将 $w \times h$（论文取 $7 \times 7$）空间邻域内每个波段的二维 Patch 展平为一维向量 $\vec{x}_i \in \mathbb{R}^{wh \times 1}$ 后再执行 GSE，在不破坏光谱序列顺序的前提下引入局部空间上下文。
2. **轻量化纯 Transformer 编码器主干**：
   - 采用 5 层级联 Transformer Encoder，隐藏嵌入维数 $d=64$，每层配备 4 头自注意力、8 维隐藏层 MLP 与 GELU 激活，位置编码与 MLP 后加 10% Dropout；patch-wise 模式额外引入 $5 \times 10^{-3}$ 的 $L_2$ 权重衰减防止小样本过拟合。
3. **跨层自适应跳跃融合（Cross-layer Adaptive Fusion, CAF）**：
   - 在浅层网络中，短程残差（ResNet 式）记忆受限，而长程跳跃（U-Net 式）因高低层语义鸿沟反而导致特征融合退化（消融中长程 SC 使 OA 从 71.86% 降至 67.70%）。
   - CAF 设计为**中程跨一层跳跃连接**（跳过 1 个 Encoder，从 $z^{(l-2)}$ 连向 $z^{(l)}$），用 2 维可学习软权重 $\ddot{w} \in \mathbb{R}^{1 \times 2}$ 自适应加权融合：$\hat{z}^{(l)} = \ddot{w}[z^{(l)}; z^{(l-2)}]^T$，既保留浅层细微光谱诊断特征，又显著加快模型收敛。

## 3. 预训练规模、核心实验与效率表现
- **数据与训练配置**：无大规模预训练，逐场景监督训练；在单张 GTX 1080Ti（11GB）即可训练（Adam, lr=5e-4, batch size=64）。引入 CAF 后收敛轮次从约 1000 epochs 大幅缩短至 Indian Pines 300 epochs、PaviaU/Houston2013 600 epochs。
- **计算复杂度**：单层自注意力复杂度为 $O(m^2 d + m d^2)$（$m$ 为波段数，$d=64$），相比 RNN 可完全并行训练，且比 3D/高通道 CNN（$O(k m d^2)$）更具全局长程谱间建模能力。
- **核心消融与基准成绩（Indian Pines, 200 波段, 695 训练样本）**：
  - 经典 ViT（pixel-wise）：OA 71.86% / AA 78.97% / $\kappa$ 0.6804；
  - +GSE（仅组嵌入，$n=7$）：OA 75.05% / AA 82.91% / $\kappa$ 0.7175；
  - +CAF（仅跨层融合）：OA 74.37% / AA 80.87% / $\kappa$ 0.7084；
  - **SpectralFormer（pixel-wise，GSE+CAF，$n=3$）**：OA **78.55%** / AA **84.68%** / $\kappa$ **0.7554**；
  - **SpectralFormer（patch-wise $7 \times 7$）**：OA **81.76%** / AA **87.81%** / $\kappa$ **0.7919**（较经典 ViT 提升近 +10% OA）。
- **开源情况**：PyTorch 源码开源于 [IEEE_TGRS_SpectralFormer](https://github.com/danfenghong/IEEE_TGRS_SpectralFormer)。

## 4. 迁移到“树冠提取 / 树种分类”的可行性与改法
- **可行性评估（3/5，适合作为轻量可插拔“光谱编码支路”，不适合作独立分割骨干）**：
  - **优势**：GSE + CAF 结构极其简洁轻巧（$d=64$、5 层、单卡低显存），在像元级即可捕捉精细的红边/近红外连续吸收差异，非常适合接入单木树冠掩码后的**冠层均值光谱/多像元光谱树种分类头**，或与 LiDAR 点云分支并行做双流融合。
  - **关键局限与坑点**：
    1. **无预训练与固定波段耦合**：位置编码和投影层绑定单数据集波段长度，换传感器需从头重训，不具备跨区零样本/少样本泛化能力（若需跨传感器预训练光谱骨干，应优先考虑 HyperSL 或 HySens）。
    2. **空间表达偏弱、无密集分割头**：patch-wise 仅将 $7\times 7$ 邻域粗暴展平，缺乏多尺度空间特征金字塔，无法直接完成树冠边界提取或粘连冠层实例分割。
    3. **长波段二次复杂度**：当无人机高光谱超过 300 波段且批量像元数大时，$O(m^2)$ 自注意力开销显著上升（可考虑替换为 S²Mamba 的双向光谱 SSM 或先按谱段分组）。
- **建议改法**：保留 GSE（可升级为多尺度 1D 卷积）与 CAF 中程跳跃连接思想，作为多模态树种识别网络中的**纯光谱子编码器**，空间维度则交由 Swin/ConvNeXt 或 LiDAR 3D 分支承担。

- **关联技术专题卡**：[[范式_高光谱空谱表征与降维]]
