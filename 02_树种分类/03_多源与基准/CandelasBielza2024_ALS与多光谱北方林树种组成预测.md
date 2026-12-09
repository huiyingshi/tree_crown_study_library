---
title: "Predicting tree species composition using airborne laser scanning and multispectral data in boreal forests"
authors:
  - "Candelas Bielza, Jaime"
  - "Noordermeer, Lennart"
  - "Næsset, Erik"
  - "Gobakken, Terje"
  - "Breidenbach, Johannes"
  - "Ørka, Hans Ole"
year: 2024
journal: "Science of Remote Sensing"
domain: "树种分类"
sensor: "多源融合"
platform: "机载 (ALS + 0.25 m 航空多光谱) + 星载 (Sentinel-2 多季相)"
method_family: "面积法 (ABA) + 非线性蓄积回归 + 图引导融合 Lasso (gflasso) + 参数化 Dirichlet 成分回归"
scene_type: "北欧北方经营针阔混交林 (挪威东南部 8 个林区)"
dataset_scale: "1,184 块 250 m² 样地 (8 个林区, DBH≥10 cm) + 5 个林区独立大样地验证集 (最大 3,700 m²，总验证面积 0.38 km²)；3 类树种 (云杉/松树/阔叶)"
key_metrics: "ALS+多季相 Sentinel-2 (夏+秋最佳) 独立验证：优势树种中位 OA=0.90 (QD=0.07, AD=0.00，超越人工目视解译 OA=0.75–0.82)；树种比例 RMSD=0.15/0.15/0.07 (r²=0.74/0.79/0.51)；分树种蓄积 RMSD=63/48/23 m³/ha (r²=0.84/0.60/0.53)"
code_url: "未提及"
zotero_item: "zotero://select/library/items/XF822SLQ"
zotero_pdf: "zotero://open-pdf/library/items/6W8HNZCH"
concepts:
  - "[[策略_多源跨模态融合机制]]"
  - "[[策略_多任务协同分割与属性反演]]"
status: "已梳理"
rating: 4
---

# ALS 与多季相 Sentinel-2 北方林树种组成预测 (2024)

> **原文**：Predicting tree species composition using airborne laser scanning and multispectral data in boreal forests | [在 Zotero 中查看](zotero://select/library/items/XF822SLQ) | [打开 PDF](zotero://open-pdf/library/items/6W8HNZCH)

## 1. 一句话定位（TL;DR）
面向业务化森林经营清查（FMI）的大范围多源融合标杆研究：在挪威 8 个林区、1,184 块样地上对比 ALS、航空 RGBI 与多季相 Sentinel-2 的 20 种组合，证明**“机载 ALS 结构/归一化强度 + 免费夏/秋双季相 Sentinel-2”配合 Dirichlet 成分回归**显著优于昂贵的单期航空正射影像，且精度全面超越传统人工航空目视解译。

## 2. 核心方法 / 数据集规格与关键指标
- **数据规格（8 大林区业务级规模）**：
  - **地面样地**：挪威东南部 8 个林区共 **1,184 块** 建模样地（250 m²，B 区 233 m²；保留 DBH ≥ 10 cm，利用 2015–2018 NDVI 差分剔除采伐扰动样地），以及 5 个林区的独立大验证样地（1000–3700 m²，按 250 m² 预测单元切分聚合），目标为 3 类树种（挪威云杉、欧洲赤松、阔叶树）的**蓄积比例、优势树种与分树种蓄积量**。
  - **三源遥感特征**：
    1. **ALS（4–15 pts/m²）**：基于 R `lidR` 执行 Hopkinson 距离归一化强度校正与 TIN 高程归一化，分首/末回波提取冠高分位数（H10–H90、标准化高度比）、密度分位数（D0–D9）及强度统计/累积占比特征。
    2. **航空多光谱 RGBI（0.25 m GSD）**：采用 Packalen (2009b) 严格内外方位元素反投影，将四波段 DN 值精确挂接到 ALS 首回波三维点上，计算均值/标准差与波段比。
    3. **多季相 Sentinel-2（10 m）**：2018 年春（5月）、夏（7月）、秋（10月）三期 L2A 影像，提取 11 个波段与 6 种植被指数（含针叶指数 CI、云杉指数 SI 等）的面积加权均值。
- **核心建模方法（Area-Based Approach, ABA）**：
  1. **总蓄积量建模**：采用幂函数非线性回归 $y = \beta_0 \prod x_i^{\beta_i} + \epsilon$（`leaps` BIC 最优子集限 ≤2 变量且 VIF ≤ 5）。
  2. **树种蓄积比例建模**：采用图引导融合 Lasso（R `gflasso`，5 折 CV 为每树种优选 Top-5 共 15 个变量）+ **参数化 Dirichlet 回归**（`DirichletReg`），天然保证多树种比例非负且和为 1，适配商业 FMI 每区仅 120–180 块样地的小样本现实。
  3. **联合推导**：优势树种 = 预测比例最大者；分树种蓄积 = 预测总蓄积 × 预测树种比例。
- **关键定量指标（独立验证集）**：
  - **总蓄积量**：各林区独立验证 RRMSD = **14%–24%**，$r^2 = \mathbf{0.71\text{–}0.93}$。
  - **树种比例（ALS + 多季相 S2 最佳，夏+秋次之几乎持平）**：云杉/松树/阔叶 RMSD = **0.15 / 0.15 / 0.07**（相对 RMSD 30% / 68% / 128%），$r^2 = \mathbf{0.74 / 0.79 / 0.51}$。
  - **优势树种（INTENSITY + S2_summer_fall 最佳）**：中位 **OA = 0.90**，数量不一致度 **QD = 0.07**，空间配置不一致度 **AD = 0.00**；在 B 林区全面超越人工航空目视解译（样地级 OA 0.82 / AD 0.17；林分级 OA 0.75 / AD 0.20）。
  - **分树种蓄积量（ALS + S2）**：云杉/松树/阔叶 RMSD = **63 / 48 / 23 m³/ha**（相对 RMSD 39% / 94% / 158%），$r^2 = \mathbf{0.84 / 0.60 / 0.53}$。
  - **传感器对比结论**：**多季相 Sentinel-2（尤其夏+秋物候差异）显著击败单期高分航空 RGBI**（后者跨航带光照和大气波动大且缺物候与红边/SWIR 信息）。

## 3. 对上游“树冠提取”的倒逼需求与协同价值
- **对“单木法 (ITC) vs 面积法 (ABA)”的系统反思**：论文明确指出，单木级方法（ITC）在业务化大范围（100–1000 km²）清查中的核心短板是**漏检下层木/错检导致聚合到林分尺度产生系统偏差**；因此商业 FMI 仍优先用 ABA。但 ABA 无法给出单株定位与精细单木碳/材积明细。
- **对未来单木提取与多源融合的协同启示**：
  1. **ALS 距离归一化强度是低成本强特征**：即便仅用低密度（4–15 pts/m²）ALS 的距离归一化强度，也能在优势种判别上发挥核心作用——上游 3D 单木提取应保留经距离校正的回波强度通道，供下游树种分支复用；
  2. **免费多季相 Sentinel-2 物候先验赋能单木分割/分类**：单期高分航空/无人机影像常受日照与辐射漂移困扰，将 10 m 多季相 Sentinel-2 物候特征作为林分/邻域上下文先验注入高分单木网络，可显著提升跨区域稳定性；
  3. **多任务协同**：本文用“总蓄积 × Dirichlet 成分比例”联合输出优势种与分树种蓄积，提示单木级与林分级可构建**约束一致的多任务分层反演**（单木求和受林分 ABA 守恒约束）。

## 4. 局限性与可复用资产
- **局限性**：
  - 仅区分 3 个大类（云杉、松树、阔叶），且阔叶类因在北方林占比极低，相对误差依然较高（比例 rRMSD 128%，蓄积 rRMSD 158%）；
  - 为纯统计面积法（ABA），分辨率受限于 250 m² 样地网格，无法提供单木空间分布与冠幅结构；
  - 需分林区独立拟合参数化模型，未验证跨林区零校准迁移能力。
- **可复用资产**：
  - **低成本业务化特征组合配方**：`距离归一化 ALS（高程+密度+强度） + 夏/秋双季相 Sentinel-2（红边 B05–B07 + CI/SI 指数）` 是兼顾成本与精度的最优多源基线；
  - **工具链与统计范式**：R 语言 `lidR` + `gflasso` + `DirichletReg` 完整建模范式，以及利用 `NDVI_diff` 自动剔除采伐扰动样地的质控策略；
  - **关联技术专题**：[[策略_多源跨模态融合机制]]、[[策略_多任务协同分割与属性反演]]。
