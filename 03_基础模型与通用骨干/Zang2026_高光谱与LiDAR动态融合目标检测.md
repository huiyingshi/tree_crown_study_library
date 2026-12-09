---
title: "Dynamic Fusion of Hyperspectral and LiDAR Data for Target Detection"
authors:
  - "Zang, Xukun"
  - "Xu, Lina"
  - "Zhang, Yuxiang"
  - "Dong, Yanni"
  - "Shi, Qian"
  - "Fang, Lei"
  - "Du, Bo"
year: 2026
journal: "IEEE Transactions on Geoscience and Remote Sensing"
domain: "基础模型与通用骨干"
sensor: "高光谱+LiDAR融合"
platform: "机载/无人机高光谱 + LiDAR(DSM/CHM栅格)"
method_family: "跨模态动态融合 / 双分支Mamba + 交互注意力 + 强化学习动态掩码(MaskDDPG)"
scene_type: "阴影遮挡校园城市场景与城市树种(鸡蛋花 Plumeria rubra)精细目标检测"
dataset_scale: "无预训练（弱监督先验光谱自选样本单景训练）；验证于 Houston2013（144 波段）、Muufl（64 波段）与 SZUTreeData-R2 深圳大学树种数据集（98 波段 399–924 nm，1000×1000 ROI）"
key_metrics: "在 Houston2013、Muufl 与 SZUTreeData-R2（鸡蛋花单树种检测）3 个数据集上全面超越 6 种高光谱深度检测器，显著消除阴影虚警并输出清晰目标轮廓（注：具体 AUC 数值表位于提取文本截断页之后）"
code_url: "未提及"
zotero_item: "zotero://select/library/items/DABPNGL4"
zotero_pdf: "zotero://open-pdf/library/items/CAT2BTPS"
concepts:
  - "策略_多源跨模态融合机制"
  - "痛点_树冠粘连与下层木遮挡"
  - "范式_高光谱空谱表征与降维"
status: "已梳理"
rating: 4
---

# DFTD (2026) — 面向阴影与异物同谱难题的高光谱-LiDAR 强化学习动态融合网络

> **原文**：Dynamic Fusion of Hyperspectral and LiDAR Data for Target Detection | [在 Zotero 中查看](zotero://select/library/items/DABPNGL4) | [打开 PDF](zotero://open-pdf/library/items/CAT2BTPS)

## 1. 一句话组件定位（TL;DR）
直击被动高光谱成像中的**“异物同谱”与“阴影光谱退化”**两大痛点，引入主动 LiDAR 高程信息，提出由**双分支空谱 Mamba 交互编码器（CFIE）**与**基于深度强化学习的空间自适应动态掩码融合（MaskDDPG）**构成的 `DFTD` 框架，打破传统全图统一融合权重假设，按各空间位置上 HSI 与 LiDAR 的实时判别能力动态分配模态权重，并在城市单树种（深圳大学 `SZUTreeData-R2` 鸡蛋花）检测上完成实证。

## 2. 核心架构与可插拔模块拆解
1. **跨模态弱监督样本构造（Cross-Modal Sample Selection）**：
   - 仅需高光谱少量先验目标光谱（3 个中心像元），通过光谱信息散度（SID）筛选最相似像元作正样本、k-means 聚类中心最近像元作代表性背景样本，再凭借像元级空间配准直接将伪标签同步映射到 LiDAR 数据。
2. **跨模态特征交互提取模块（CFIE = DSSM + CAM，高度可复用）**：
   - 输入配准后的 $3 \times 3$ 小 Patch：HSI（$3 \times 3 \times c_1$）与 LiDAR（$3 \times 3 \times c_2$）。
   - **双分支空间序列 Mamba 编码器（DSSM）**：
     - HSI 分支采用 `1×1×7` 3D 卷积（光谱步长 2，减半冗余波段并提局部光谱特征）+ BN + LeakyReLU + Mamba 块；
     - LiDAR 分支采用 `3×3` 2D 卷积 + BN + LeakyReLU + Mamba 块，在线性复杂度下捕获双模态长程依赖。
   - **跨模态注意力图交互与 KL 对齐（CAM）**：
     - 独立计算 HSI 与 LiDAR 的自注意力 Logits $A_{\text{HSI}}, A_{\text{LiDAR}}$，堆叠后经级联 `1×1` 卷积投影 `Proj` 生成跨模态注意力互补增量 $G$，同时残差叠加至双方 Logits：$A'_{\text{HSI}} = A_{\text{HSI}} + G$，$A'_{\text{LiDAR}} = A_{\text{LiDAR}} + G$。
     - 引入 **KL 散度约束** $L_{\text{KL}} = D_{\text{KL}}(p_{\text{HSI}} \| p_{\text{LiDAR}})$ 协同正则化双模态注意力分布，最后经 Softmax 加权 Value 与 MLP 输出编码特征 $Z_h, Z_l$。
3. **基于 MaskDDPG 的空间自适应动态融合模块（CDF）**：
   - **Actor–Critic 连续动作掩码生成**：Actor 以当前位置编码特征对 $s_t = (Z_h, Z_l)$ 为状态，输出确定性连续动作 $b \in [-1, 1]^2$（训练加 $\sigma=0.1$ 高斯探索噪声），映射为 $[0, 1]$ 的双模态动态权重 $\text{mask}_h, \text{mask}_l$，对每个空间位置独立调制特征：$F_h = Z_h \times \text{mask}_h$，$F_l = Z_l \times \text{mask}_l$，拼接后接 FC + Sigmoid 输出检测概率。
   - **检测导向复合奖励函数**：$R_{\text{total}} = R_{\text{sep}} + \lambda_1 R_{\text{conf}}$，其中分离度奖励 $R_{\text{sep}} = (D_{\text{HSI}} + D_{\text{LiDAR}}) / (D_{\text{HSI}}^{\text{intra}} + D_{\text{LiDAR}}^{\text{intra}})$ 度量目标与背景的“类间距离/类内距离”比值，置信度奖励 $R_{\text{conf}}$ 鼓励提升正样本预测概率。
   - 训练配套目标网络软更新与经验回放池（每个主网训练 batch 前执行 15 次 Actor-Critic 内部更新），主网总损失为 $L_{\text{total}} = L_{\text{BCE}} + \lambda_2 L_{\text{KL}}$。

## 3. 预训练规模、核心实验与效率表现
- **训练配置**：无预训练，单卡 NVIDIA RTX 3090 从零随机初始化训练（PyTorch，AdamW lr=2e-4，300 epochs，batch size=256）。
- **核心评测数据集（含真实树种基准）**：
  - **Houston2013**（144 波段 380–1050 nm，含阴影区，目标为人造草坪 0.10%）；
  - **Muufl**（64 波段 375–1050 nm，目标为水体 0.95%）；
  - **SZUTreeData-R2（深圳大学粤海校区树种库）**：98 波段（399–924 nm），从 $4040 \times 2444$ 全景中取 $1000 \times 1000$ 区域，以**鸡蛋花（*Plumeria rubra*，占比 0.67%）**为特定检测树种。
- **对比结果表现**：对比 6 种纯高光谱深度检测器（LCNN-CD、SSDCTD、TSTTD、OS-VAE、GSSTD、CS-TTD），定性检测图与 ROC 曲线表明 DFTD 在 3 个数据集上均取得最贴近左上角的 ROC 曲线，轮廓最清晰、有效消除了 LCNN-CD/GSSTD 在阴影区出现的大量虚警，尤其在 Muufl 与 **SZUTreeData-R2 树种检测**上拉开显著优势（注：具体 AUC 数值表与消融表位于 PDF 第 9 页之后，本次提取文本未覆盖）。
- **开源情况**：原文未提供代码链接（未提及）。

## 4. 迁移到“树冠提取 / 树种分类”的可行性与改法
- **可行性评估（4/5，极佳的“高光谱 + LiDAR 空间自适应跨模态融合组件”参考）**：
  - **精准直击林冠多模态痛点**：
    1. **实证验证了林区阴影与树种混淆缓解**：已在 `SZUTreeData-R2` 实景树种数据上验证有效——在冠层阴影区与林下低矮灌木/草坪（异物同谱）区域，LiDAR 高程权重自动升高；在高度相近的阳面林冠内部，HSI 精细光谱权重自动主导。
    2. **CFIE（DSSM + CAM）即插即用**：双分支 Mamba 编码器 + 注意力 Logits 互增强（$A' = A + G$）+ KL 分布对齐模块非常轻量且端到端可微，可直接迁移至多分类树种分割或高光谱+CHM 树冠提取骨干的跨模态融合层。
  - **潜在坑点与针对性改法**：
    1. **MaskDDPG 强化学习训练开销与调参门槛偏高**：每个 batch 内需循环更新 15 次 Actor-Critic 与回放池，在多类别密集语义/实例分割中极难稳定扩展；**工程替代改法**是保留其“逐空间位置按模态判别力动态加权”的核心思想，用端到端可微的**不确定性门控 / 空间路由 MoE（类似 #08 S²Mamba 的 SMG）**替代 DDPG，并将类间/类内分离度作为监督对比辅助损失。
    2. **输入局限于 $3 \times 3$ 栅格 Patch 与二分类单目标检测**：未利用原始 3D LiDAR 点云的冠下垂直分层结构，无法直接分离同种粘连单木树冠，且 HSI 前端 `1×1×7` 3D Conv 绑定单数据集波段配置；面向林区多树种单木提取时，需将空间感受野扩大为多尺度特征金字塔，并把二分类 BCE 头升级为多类分割/实例头（或前端接入 HyperFree/HyperSIGMA 预训练特征）。

- **关联技术专题卡**：[[策略_多源跨模态融合机制]]、[[痛点_树冠粘连与下层木遮挡]]、[[范式_高光谱空谱表征与降维]]
