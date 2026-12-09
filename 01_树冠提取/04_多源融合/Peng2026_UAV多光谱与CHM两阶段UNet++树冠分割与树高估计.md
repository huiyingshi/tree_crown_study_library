---
title: "UAV-based two-stage deep learning for tree crown segmentation and height estimation in Camellia oleifera plantations"
authors:
  - "Peng, Yongkang"
  - "Yan, Enping"
  - "Xu, Xiaocheng"
  - "Mo, Dengkui"
  - "Wei, Wei"
year: 2026
journal: "Ecological Informatics"
domain: "树冠提取"
sensor: "多源融合"
platform: "UAV (DJI Mavic 3M: 20MP RGB + 4波段5MP多光谱 + SfM衍生DSM/CHM)"
method_family: "两阶段任务特化编码-解码网络 (Stage 1: EfficientNet-B0 U-Net++ 分割; Stage 2: ResNet50+scSE U-Net++ 像素级树高回归)"
scene_type: "南方低山丘陵经济林（湖南邵阳新邵县油茶人工林，72.892 ha，覆盖稀疏/中密/高密及跨区大面积林地）"
dataset_scale: "DJI Mavic 3M(150 m航高, 8045张影像, 5光谱波段+NDVI+DSM+CHM); 人工标注4650株油茶树冠(树高0.51-3.62 m), 256x256切片, 8:1:1划分训练/验证/测试"
key_metrics: "Stage 1分割最优(Multiband-CHM): P=0.9041, R=0.8513, F1=0.8719, IoU=0.7807 (较单RGB F1+0.0161/IoU+0.0334); Stage 2树高最优(Multiband-DSM): R2=0.7996, RMSE=0.2620 m, rRMSE=27.06% (较单RGB R2+0.0449); 跨区大面积泛化: 分割F1=0.8174/IoU=0.6912, 树高R2=0.7422/rRMSE=31.32%"
code_url: "未提及"
zotero_item: "zotero://select/library/items/8IIY64C6"
zotero_pdf: "zotero://open-pdf/library/items/FTGUWEVU"
concepts:
  - "策略_多源跨模态融合机制"
  - "策略_多任务协同分割与属性反演"
  - "痛点_树冠粘连与下层木遮挡"
  - "痛点_跨区域跨传感器泛化与少样本"
status: "已精读梳理"
rating: 3
---

# 两阶段任务特化 U-Net++：消费级多光谱无人机与高程融合的油茶树冠分割与树高估计 (2026)

> **原文**：UAV-based two-stage deep learning for tree crown segmentation and height estimation in Camellia oleifera plantations | [在 Zotero 中查看](zotero://select/library/items/8IIY64C6) | [打开 PDF](zotero://open-pdf/library/items/FTGUWEVU)

## 1. 一句话研发定位（TL;DR）

面向南方丘陵低矮灌木状经济林（油茶，树高 0.51–3.62 m），仅凭一台消费级 **DJI Mavic 3M** 多光谱无人机单航次获取 RGB、红边/近红外多光谱与 SfM 衍生 DSM/CHM，提出**任务解耦的两阶段 U-Net++ 框架**：Stage 1 用轻量 **EfficientNet-B0 + U-Net++** 融合 **Multiband-CHM**（6 通道）精细勾勒树冠掩码（F1=0.8719, IoU=0.7807）；Stage 2 用 **ResNet50 + scSE 注意力 + 线性输出头 U-Net++** 融合 **Multiband-DSM**（6 通道）像素级回归冠层高度（$R^2=0.7996$, rRMSE=27.06%），系统量化了 9 种光谱-高程组合在丘陵矮林中的融合规律。

## 2. 核心痛点与动机

- **油茶矮林的特殊形态痛点**：与高大乔木不同，油茶为南方低山丘陵常见的低矮灌木状木本油料作物（0.5–3.6 m），中/高密栽植下冠层不规则、局部相互粘连、冠间边界微弱，且极易与杂草灌木、裸土、局部阴影及丘陵坡面高程起伏混淆。
- **单参数研究局限与多任务耦合冲突**：产量估算需同时掌握冠幅/冠面积（水平结构）与树高（垂直结构），但此前油茶研究多局限于小样地单参数提取；而直接在一个统一网络里同时做“二值边界分割”和“连续树高回归”，易因优化目标冲突导致冠层粘连边界误差污染树高预测。

## 3. 算法架构与核心机制（工程拆解）

### 3.1 单机多源数据生成、配准与输入级融合
- **低成本同源获取与配准**：DJI Mavic 3M 搭载 20 MP RGB + 4×5 MP 多光谱（绿、红、红边、近红外），150 m 航高（70% 旁向 / 80% 航向重叠）单航次获取 8045 张影像 → Agisoft Metashape 1.7.2 生成 DOM 与 DSM → 对 DSM 施加 **$20\times 20$ 最小值滤波 + $5\times 5$ 均值平滑**近似生成 DEM → $\text{CHM} = \text{DSM} - \text{DEM}$ → 以 DOM 为空间基准将所有多光谱与高程栅格统一重采样配准。
- **融合层级**：**输入级多通道堆叠（Early/Input-level Band Stacking）**。
  - Stage 1 系统对比 **9 种输入组合**（1–6 通道）：NDVI、NDVI-DSM、NDVI-CHM、RGB、RGB-DSM、RGB-CHM、Multiband（B/G/R/RE/NIR）、Multiband-DSM、Multiband-CHM。
  - Stage 2 对比 **6 种输入组合**（严格剔除 CHM，因为 CHM 即像素级回归真值目标，输入 CHM 会导致数据泄露）。

### 3.2 任务特化的两阶段解耦 U-Net++ 架构
1. **Stage 1：冠层边界分割（EfficientNet-B0 + U-Net++）**
   - 保留 U-Net++ 密集嵌套跳跃连接（缩小编解码语义鸿沟，强化不规则弱边界恢复），将默认编码器替换为 **EfficientNet-B0**（复合缩放轻量化骨干，兼顾细粒度纹理边界与大面积推理效率）。
   - 损失与训练：像素级二元交叉熵（BCE），Adam（初始 lr=0.001），batch size=8，150 epochs，切片尺寸 $256\times 256$。输出单木冠层掩码，并提取冠层质心与边界范围以约束 Stage 2 高度统计。
2. **Stage 2：像素级冠层高度回归（ResNet50 + scSE + U-Net++）**
   - 编码器升级为表征容量更强的 **ResNet50**，捕获连续高度变化所需的深层光谱-纹理-高程交互特征；
   - 解码器嵌入 **scSE（空间与通道压缩激励注意力）**：空间分支抑制裸土/阴影/背景杂草，通道分支重标定对高度敏感的多光谱与 DSM 通道响应；
   - 输出层移除 Sigmoid 改为**线性激活（Linear Activation）**直接回归连续归一化冠高表面，采用 **MSE 损失**，Adam（初始 lr=$1\times 10^{-4}$），batch size=4，200 epochs。
   - 最终将 Stage 1 冠层掩码叠加至 Stage 2 预测高度表面，取冠内第 **95 百分位数**作为单木树高。

## 4. 数据集、实验设计与关键定量结论

- **研究区与标注规模**：
  - 湖南邵阳新邵县陈家坊镇华益农业油茶种植园（72.892 ha，南方低山丘陵），2023 年 11 月 4 日采集。
  - 在 ArcMap 10.8 中手工勾勒 **4650 株**油茶树冠多边形（冠内 CHM 第 95 分位树高分布 0.51–3.62 m），切为 $256\times 256$ 切片，按 **8:1:1** 随机划分训练/验证/测试集；检测正样本阈值 **$\text{IoU} > 50\%$**。
- **Stage 1 冠层分割多源融合消融（Table 3）**：

| 输入组合（通道数） | Precision | Recall | F1-score | IoU | 融合规律解析 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| NDVI (1) | 0.8010 | 0.7757 | 0.7881 | 0.6504 | 单指数基线最弱 |
| NDVI-DSM (2) / NDVI-CHM (2) | 0.8384 / 0.8257 | 0.7717 / 0.8356 | 0.8037 / 0.8306 | 0.6718 / 0.7104 | 加 CHM 使 IoU 大涨 +0.0600 |
| RGB (3) | 0.8816 | 0.8307 | 0.8558 | 0.7473 | 可见光强基线 |
| RGB-DSM (4) | 0.8845 | 0.8213 | 0.8518 | 0.7418 | **丘陵地形下原始 DSM 略拖累 RGB** |
| RGB-CHM (4) | 0.8968 | 0.8445 | 0.8699 | 0.7697 | 去地形 CHM 显著提点（IoU +0.0224） |
| Multiband (5) | 0.8998 | 0.8331 | 0.8651 | 0.7623 | 增红边+近红外较 RGB 提升 IoU +0.0150 |
| Multiband-DSM (6) | **0.9115** | 0.8314 | 0.8695 | 0.7692 | 精确率全场最高 |
| **Multiband-CHM (6)** | 0.9041 | **0.8513** | **0.8719** | **0.7807** | **分割综合最优（较RGB F1+0.0161, IoU+0.0334）** |

- **Stage 2 树高回归多源融合消融（Table 4）**：
  - NDVI：$R^2=0.5780$, rRMSE=39.27% → NDVI-DSM：$R^2=0.6018$, rRMSE=38.23%；
  - RGB：$R^2=0.7547$, RMSE=0.2898 m, rRMSE=29.94% → RGB-DSM：$R^2=0.7615$, rRMSE=29.52%；
  - Multiband：$R^2=0.7638$, RMSE=0.2844 m, rRMSE=29.38% → **Multiband-DSM（最优）**：**$R^2=0.7996$, RMSE=0.2620 m, rRMSE=27.06%**（融合 DSM 较纯多光谱 $R^2$ 提升 +0.0358，较纯 RGB +0.0449）。
- **不同种植密度与跨区域大面积压力测试**：
  - **三类密度区（稀疏 A / 中密 B / 密集 C）**：冠面积 $R^2$ 均 >0.85（rRMSE 5.50% / 14.88% / 6.23%）；冠径 $R^2$ 分别为 0.9187 / 0.9034 / 0.8556（rRMSE 2.66% / 7.70% / 3.03%）；树高 $R^2$ 分别为 0.7770 / 0.8168 / 0.7584，但密集+陡坡区（C）树高 rRMSE 恶化至 **21.10%**（A 区仅 12.34%）。
  - **跨区域另一片大面积油茶林测试（4 个抽样验证区）**：总体分割 **F1 = 0.8174, IoU = 0.6912**，树高 **$R^2 = 0.7422$, RMSE = 0.3492 m, rRMSE = 31.32%**；其中 1/3/4 号样区稳健（F1 0.836–0.846，$R^2 > 0.7$），但 **2 号样区受强阴影与杂草背景干扰大幅滑坡**（F1=0.6554, IoU=0.5328, $R^2=0.4592$, rRMSE=46.43%）。

## 5. 局限性、可借鉴点与研发启发

- **局限性**：
  1. **树高“真值”存在系统性自洽偏差（核心审视点）**：Stage 2 的训练与验证树高真值并非野外实测或 LiDAR 高度，而是由摄影测量 DSM 经 $20\times 20$ 最小值形态学滤波近似减出的伪 CHM！在郁闭度高、林下不可见的密植油茶区和陡坡区，固定窗口最小值滤波本身会引入显著 DEM 高估/坡度误差，这限制了树高反演的绝对物理精度。
  2. **二值语义分割对紧密粘连树冠的实例分离不足**：Stage 1 使用二元交叉熵（BCE）输出前景/背景二值图，缺乏距离变换、边界权重或实例 Query 机制，若相邻油茶冠完全连片无缝隙，仅靠语义掩码难以物理拆分成独立单株。
  3. **抗阴影与抗杂草背景泛化偏弱**：跨区 2 号样区在阴影与相似灌木干扰下 F1 骤降近 0.18，表明简单输入级通道堆叠缺乏对光照不变特征的显式建模。
  4. **未开源代码**（注：论文第 10–15 页与 PSPNet/DeepLabV3+/Mask R-CNN/SegFormer/ResU-Net 的横向对比表在抽取文本截断之后，故不编造对比数值）。
- **工程可借鉴点与研发启发**：
  1. **低成本消费级经济林普查样板**：Mavic 3M 单架次即可同时产出多光谱与 DSM/CHM，适合县域级油茶/果园低成本规模化巡检。
  2. **丘陵林冠分割中“CHM vs. DSM”的选型教训**：Table 3 清晰显示，在低矮丘陵林中，**把未经去地形的原始 DSM 直接堆给 RGB 会轻微掉点（0.8558→0.8518）**，因为地形高差掩盖了 1–3 m 的矮冠起伏；必须做地形剔除（CHM）或像 #43 SCG 那样改用 DSM 多阶梯度！而树高回归阶段输入 DSM 结合多光谱上下文则能隐式学习局部相对高差（$R^2$ 提升 +0.0358）。
  3. **任务解耦双阶段与轻量编码器分工**：分割任务重空间边界（轻量 EfficientNet-B0 + 密集跳跃连接），回归任务重连续数值建模（深层 ResNet50 + scSE 通道空间重标定 + 线性头），比强行共享权重的多任务头更易收敛与调优。

## 6. 关联技术专题卡

- [[策略_多源跨模态融合机制]]
- [[策略_多任务协同分割与属性反演]]
- [[痛点_树冠粘连与下层木遮挡]]
- [[痛点_跨区域跨传感器泛化与少样本]]

> [!note]- Zotero 原始笔记与批注
> **Zotero 笔记**：
> “included PSPNet (Zhao et al., 2017), DeepLabV3+ (Yue et al., 2025), Mask R-CNN (Dersch et al., 2023), SegFormer (Gibril et al., 2023), and ResU-Net (Ji et al., 2022),” (Peng 等, 2026, p. 11)
>
> **Zotero 批注**：
> - `[p.12]` "Evaluation of segmentation performance across different models"
