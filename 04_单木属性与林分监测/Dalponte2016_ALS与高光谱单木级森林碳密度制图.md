---
title: "Tree-centric mapping of forest carbon density from airborne laser scanning and hyperspectral data"
authors:
  - "Dalponte, Michele"
  - "Coomes, David A."
  - "Murrell, David"
year: 2016
journal: "Methods in Ecology and Evolution"
domain: "单木属性与林分监测"
sensor: "多源融合"
platform: "机载 (Riegl LMS-Q680i ALS + AISA Eagle II 高光谱)"
method_family: "单木中心法 (Tree-centric)：CHM 区域生长 ITC 分割 + SFFS-SVM 树种识别 + 分位数非线性 DBH 反演 + 树种特异异速生长 AGB/碳密度汇总"
scene_type: "温带高山针叶为主混交林 (意大利阿尔卑斯山 Pellizzano, 32 km², 900–2200 m)"
dataset_scale: "32 km² 林区；48 pts/m² ALS + 1 m 65波段高光谱；52 块角规训练样地 (2,478 株, 匹配 1,762 ITC) + 3,039 株树种单木 + 47 块 15 m 半径固定验证样地"
key_metrics: "大树 (>80 cm DBH) 检测率 DET=100% (CE=0%)，全径阶总 DET=30.6%；树高 R²=0.90 (RMSE=2.3 m)；冠幅 R²=0.20 (RMSE=17 m²)；树种测试集 OA=84.4% (K=0.775) / 验证样地 OA=80.9%；DBH RMSE=11 cm；样地碳密度 R²=0.98，下层木校正 (×1.23) 后 RMSE=20 Mg C/ha (18%)"
code_url: "未提及"
zotero_item: "zotero://select/library/items/SIGCB44V"
zotero_pdf: "zotero://open-pdf/library/items/CCZRQ88G"
concepts:
  - "[[策略_多任务协同分割与属性反演]]"
  - "[[策略_多源跨模态融合机制]]"
  - "[[痛点_树冠粘连与下层木遮挡]]"
status: "已梳理"
rating: 5
---

# ALS 与高光谱“单木中心”森林碳密度制图框架 (2016)

> **原文**：Tree-centric mapping of forest carbon density from airborne laser scanning and hyperspectral data | [在 Zotero 中查看](zotero://select/library/items/SIGCB44V) | [打开 PDF](zotero://open-pdf/library/items/CCZRQ88G)

## 1. 一句话定位（TL;DR）
“以单木为中心（Tree-centric）”森林碳储量制图的经典全链路范式：打通**机载 ALS 树冠提取 (itcSegment) → 高光谱+ALS 树种识别 → (树高+冠面积) 反演胸径 DBH → 树种特异木材密度/异速方程估算单木生物量 → 样地碳密度汇总与下层漏检木校正**，证明单木法比传统面积法边缘效应更小且具备全尺度无缝缩放能力（$R^2=0.98$）。

## 2. 核心方法 / 数据集规格与关键指标
- **数据规格**：
  - **研究区**：意大利阿尔卑斯山（Trento 省 Pellizzano）**32 km²** 山地林（海拔 900–2200 m，低海拔复层混交、高海拔稀疏），以挪威云杉为主，混有冷杉、落叶松、三种松树及阔叶树（共 7 类）。
  - **空地数据**：**Riegl LMS-Q680i ALS**（平均点密度 **48 pts/m²**）+ **AISA Eagle II** 高光谱（400–990 nm，**65 波段**，**1 m** 分辨率，像元波段和归一化）；地面含 52 块角规训练样地（2,478 株，匹配 1,762 个 ITC）、3,039 株单木树种样本、**47 块 15 m 半径（0.07 ha）**全测验证样地（DBH > 4 cm）。
- **四步全链路技术方案**：
  1. **ITC 树冠提取（R 包 `itcSegment`）**：低通平滑 CHM → 圆形移动窗口搜寻局部极大值作为树顶 → 相对高度比与绝对高差双阈值四邻域区域生长 → 提取冠内首回波点构建 2D 凸包作为 ITC 多边形。
  2. **多源树种分类**：SFFS + JM 距离优选 **27 个高光谱波段** + ALS 首回波 99 分位树高 $H_{99}$，利用 `kernlab` **SVM** 对冠内阳光像元分类后执行树冠级多数投票，从而为每株单木匹配准确的树种异速参数与木材密度 $WD$。
  3. **DBH 分位数非线性回归**：基于树高 $H$ 与树冠面积 $CA$ 拟合树种特异分位数回归（`quantreg` `nlrq`, $\tau=0.5$，抗异方差）：
     $$\widehat{\mathrm{DBH}} = e \cdot H^q \cdot (1 + \theta \cdot CA)$$
  4. **单木生物量与碳密度汇总**：代入意大利林业局树种特异异速生长方程 $\widehat{\mathrm{AGB}}_{\mathrm{TREE}} = a \cdot WD^b \cdot (\mathrm{DBH} - d_0)^c \cdot H^d$，乘以含碳率（针叶 0.50、阔叶 0.48）汇总到样地，并引入**下层漏检树乘性校正因子（$\text{Field } CD = 1.23 \times \text{ARS } CD$）**。
- **关键定量指标**：
  - **ITC 分割与几何提取**：大树（DBH > 80 cm）**检测率 DET = 100%，错检率 CE = 0%**；但因小树居于下层，全径阶总 DET 仅 **30.6%**（CE = 8.3%，AI = 22.3%）；树高提取 **RMSE = 2.3 m ($R^2 = 0.90$)**；冠面积与野外十字测量相关性弱（**RMSE = 17 m², $R^2 = 0.20$**）。
  - **树种分类**：独立单木测试集 **OA = 84.4%**（Table 3；Kappa = 0.775，平均类精度 85.1%）；47 块验证样地 **OA = 80.9%**。
  - **DBH 与单木 AGB**：DBH 估计总 RMSE = **11 cm**（各树种 8.2–12.9 cm），纳入 $CA$ 显著降低偏差；456 株验证单木 AGB 相对不确定度约 **13%**（相对野外测算误差 6%）。
  - **样地碳密度（核心成果）**：ARS 汇总值与实测值高度线性相关，**调整后 $R^2 = \mathbf{0.98}$**（若 DBH 模型仅用树高不含冠面积 CA，则 $R^2$ 降至 0.96，RMSE 从 20 升至 25 Mg C/ha）；经 1.23 倍隐蔽小树校正后 **RMSE = 20 Mg C/ha（相对误差 18% @ 0.07 ha）**，小样地抗边缘效应能力显著优于面积法（0.02 ha 仅 30% RMSE vs 传统面积法 65%）。

## 3. 对上游“树冠提取”的倒逼需求与协同价值
- **证明“冠面积精度”直接决定碳汇反演天花板**：尽管当前 CHM 凸包冠面积与实测 $R^2$ 仅 0.20，但即便如此粗糙的 $CA$ 纳入 DBH 模型仍将样地碳密度 RMSE 从 25 降到了 20 Mg C/ha（降幅 20%）。这直接倒逼上游树冠提取必须从粗糙 2D 凸包升级为**高精度真实冠幅轮廓分割**。
- **大树低错检（CE ≈ 0%）比小树高召回更关键**：大径阶树木占据绝大部分生物量，因此大树 100% 检出且 0% 错检保证了样地级碳密度 $R^2=0.98$；而林冠下层小树漏检（总 DET 仅 30.6%）虽可用经验系数 1.23 补偿，但该系数**高度依赖林分郁闭度与复层结构、无法跨林区泛化**——这正是倒逼上游从 2D CHM 转向**全点云 3D 端到端下层木实例分割**的核心生态学动因！
- **多任务协同闭环**：树冠分割（位置、$H$、$CA$）→ 树种识别（$WD$、异速系数）→ DBH/AGB/碳密度形成天然级联因果链，上游任何一个几何或边界错误都会按幂律指数 $c, d$ 放大到单木生物量误差中。

## 4. 局限性与可复用资产
- **局限性**：
  - 上游 `itcSegment` 基于 2D CHM 且需人工调参（窗口大小、最低树高、高差阈值），无法探测冠下小树，导致不同复杂林分需重新标定隐蔽树校正系数；
  - 高光谱与 ALS 同步采集成本高，且热带高多样性林分难以逐种识别；
  - 实测冠幅与 ALS 冠幅相关性低（$R^2=0.20$），小树 AGB 略高估、超大树略低估。
- **可复用资产**：
  - **开源数据与工具**：Dryad 公开验证/标定数据集 [doi:10.5061/dryad.hf5rh](http://datadryad.org/resource/doi:10.5061/dryad.hf5rh)；R 语言经典树冠分割包 `itcSegment`；
  - **核心公式资产**：抗异方差分位数 DBH 反演模型 $\widehat{\mathrm{DBH}} = e \cdot H^q (1 + \theta \cdot CA)$ 及“大树零错检 + 下层木半单木（semi-ITC）校正”工程思路；
  - **关联技术专题**：[[策略_多任务协同分割与属性反演]]、[[策略_多源跨模态融合机制]]、[[痛点_树冠粘连与下层木遮挡]]。
