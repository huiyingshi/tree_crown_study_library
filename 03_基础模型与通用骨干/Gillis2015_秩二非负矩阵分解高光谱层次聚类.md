---
title: "Hierarchical Clustering of Hyperspectral Images Using Rank-Two Nonnegative Matrix Factorization"
authors:
  - "Gillis, Nicolas"
  - "Kuang, Da"
  - "Park, Haesun"
year: 2015
journal: "IEEE Transactions on Geoscience and Remote Sensing"
domain: "基础模型与通用骨干"
sensor: "高光谱"
platform: "机载/高分辨率高光谱(AVIRIS/HYDICE等)"
method_family: "凸几何非负矩阵分解(NMF) / 层次聚类与端元提取"
scene_type: "城市、矿区、地形等高分辨率高光谱通用场景"
dataset_scale: "无预训练（纯无监督逐图求解）；验证于 6 端元 188 波段合成数据及 Urban、San Diego、Terrain、Cuprite 4 个真实高光谱数据集"
key_metrics: "含离群点合成数据(噪声 ε≤0.3)平均聚类精度 >95%；单图复杂度 O(mn log r)（最坏 O(mnr)），笔记本 CPU 可秒级运行"
code_url: "https://sites.google.com/site/nicolasgillis/"
zotero_item: "zotero://select/library/items/G8QBTLDP"
zotero_pdf: "zotero://open-pdf/library/items/K9Q2RCIK"
concepts:
  - "范式_高光谱空谱表征与降维"
  - "范式_深度学习与传统几何先验结合"
status: "已梳理"
rating: 2
---

# H2NMF (2015) — 基于秩二非负矩阵分解的高光谱层次聚类与无监督解混算法

> **原文**：Hierarchical Clustering of Hyperspectral Images Using Rank-Two Nonnegative Matrix Factorization | [在 Zotero 中查看](zotero://select/library/items/G8QBTLDP) | [打开 PDF](zotero://open-pdf/library/items/K9Q2RCIK)

## 1. 一句话组件定位（TL;DR）
面向高分辨率高光谱影像（多数像元由单一主导端元构成），利用线性混合模型（LMM）与凸几何性质设计了一种免迭代、解析求解的秩二非负矩阵分解（Rank-2 NMF）层次分裂聚类算法 `H2NMF`，在光照缩放与离群噪声干扰下显著优于 k-means、球面 k-means 和标准 NMF，同时可直接作为鲁棒端元提取器。

## 2. 核心架构与可插拔模块拆解
1. **输入建模（完全波段数无关）**：
   - 将整幅高光谱影像展开为非负矩阵 $M \in \mathbb{R}_+^{m \times n}$（$m$ 为任意波段数，$n$ 为像元数），完全不依赖预训练权重或固定波段配置。
2. **贪心误差最小化叶节点选择（Leaf Selection）**：
   - 理想纯净聚类的子矩阵 $M(:, K_k)$ 在允许像元级光照缩放时近似为秩一矩阵，其近似误差定义为 $E_k = \|M(:, K_k)\|_F^2 - \sigma_1^2(M(:, K_k))$。
   - 每步分裂选择能使总误差下降量 $\sigma_1^2(M(:, K_k^1)) + \sigma_1^2(M(:, K_k^2)) - \sigma_1^2(M(:, K_k))$ 最大的叶节点进行二分，形成可随时增减聚类数 $r$ 而不必重算的层次材质树。
3. **基于凸几何的解析式秩二 NMF 分裂器（Algorithm 4）**：
   - 利用“二维非负尖锥恒可由两条极射线精确张成”的几何定理（高秩 $r>2$ 不成立）：
     1. 对子矩阵做截断秩二 SVD（$O(mn)$）投影至最大方差二维子空间；
     2. 在二维投影上运行连续投影算法（SPA，$O(n)$）快速锁定两个极端顶点并截断非负得到端元 $W \in \mathbb{R}_+^{m \times 2}$；
     3. 将丰度矩阵求解解耦为 $n$ 个独立的二变量非负最小二乘（NNLS）子问题，通过闭式活性集法（Algorithm 5，$O(mn)$）解析求得最优丰度 $H \in \mathbb{R}_+^{2 \times n}$，避免传统 NMF 的慢速迭代与局部极小。
4. **平衡性与稳定性联合自适应阈值分裂**：
   - 将每个像元映射到一维归一化丰度比 $x(i) = H(1,i) / (H(1,i) + H(2,i)) \in [0, 1]$。
   - 摒弃次优固定阈值 $\delta = 0.5$，通过最小化目标 $g(\delta) = -\log(\hat{F}_X(\delta)(1 - \hat{F}_X(\delta))) + \exp(\hat{G}_X(\delta))$ 寻优 $\delta^*$，同时防止空类/极度偏斜（第一项）并把切分点落在像元密度极低的谷底区间（第二项，邻域窗口 $\hat\delta = 0.05$）。

## 3. 预训练规模、核心实验与效率表现
- **训练规模与复杂度**：零预训练样本、纯无监督在线计算；单次分裂 $O(mn)$，总体复杂度最坏 $O(mnr)$，聚类树平衡时仅 **$O(mn \log r)$**。实测在普通笔记本 CPU（Intel Core i5-3210M 2.5 GHz, 6 GB RAM, MATLAB）即可高效运行。
- **核心实验表现**：
  - **合成实验（Cuprite 6 端元，188 波段，2,250 像元，条件数 $\kappa(W)=91.5$）**：在引入 0.8–1.0 随机光照缩放、10 个强离群点与 40 个零背景像元条件下，H2NMF 在所有测试噪声水平上全面领先 KM/SPKM/HKM/HSPKM/NMF，含离群点且 $\epsilon \le 0.3$ 时平均精度稳定在 **>95%**；验证了其对光照强度变化天然鲁棒（HKM 在光照缩放下崩溃）。
  - **真实高光谱验证**：在 Urban、San Diego、Terrain、Cuprite 等真实影像上可输出清晰的地物层次树（如植被/土壤/道路逐级细分），且作为端元提取器优于 VCA 与 SPA。
- **开源情况**：MATLAB 源码开源于作者主页（`https://sites.google.com/site/nicolasgillis/`）。

## 4. 迁移到“树冠提取 / 树种分类”的可行性与改法
- **定位评估（2/5，非深度骨干，但可作为高价值无监督几何先验插件）**：
  - **不可直接替代深度分割 Encoder**：属于纯光谱像素级矩阵分解，不含空间卷积/注意力感受野，无法识别树冠几何形状，也无法分开相邻同树种的粘连冠层。
  - **高价值的林业可插拔用途**：
    1. **光照不变的林冠-阴影-林下背景快速分层预分割**：定理 Corollary 2 证明其在像元光照系数缩放 $M(:,j) = \alpha_j W(:,k)$ 下仍能精确恢复锥顶点，天然适配树冠阳面/半阴面光谱幅值剧烈变化但方向一致的特性，可用于无标注场景下的“背景/土壤/深阴影 vs. 植被冠层 → 针叶 vs. 阔叶”粗分层或弱监督伪标签生成。
    2. **树冠边缘混合像元提纯**：在深度树种分类前，可利用 H2NMF 在每个树冠多边形内剔除林隙土壤/阴影离群像元、提取纯净冠层端元光谱。
- **潜在坑点与改法**：
  - 林冠多次散射存在非线性混合，纯 LMM 难以分离光谱极其相近的细粒度树种；且需人为指定簇数 $r$。实际系统中建议仅用作前端无监督掩码/伪标签生成或光谱提纯模块，与深度空谱骨干或 LiDAR 实例分割串联。

- **关联技术专题卡**：[[范式_高光谱空谱表征与降维]]、[[范式_深度学习与传统几何先验结合]]
