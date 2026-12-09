---
title: "Very high resolution canopy height maps from RGB imagery using self-supervised vision transformer and convolutional decoder trained on aerial lidar"
authors:
  - "Tolan, Jamie"
  - "Yang, Hung-I"
  - "Nosarzewski, Benjamin"
  - "Couairon, Guillaume"
  - "Vo, Huy V."
  - "Brandt, John"
  - "Spore, Justine"
  - "Majumdar, Sayantan"
  - "Haziza, Daniel"
  - "Vamaraju, Janaki"
  - "Moutakanni, Theo"
  - "Bojanowski, Piotr"
  - "Johns, Tracy"
  - "White, Brian"
  - "Tiecke, Tobias"
  - "Couprie, Camille"
year: 2024
journal: "Remote Sensing of Environment"
domain: "树冠提取"
sensor: "光学RGB与多光谱"
platform: "亚米级光学卫星 (Maxar Vivid2 ~0.59 m RGB) + 机载 LiDAR (NEON 1 m CHM) + 星载激光雷达 (GEDI 25 m RH95)"
method_family: "卫星自监督视觉基础模型 + 密集预测解码器 + GEDI 尺度校准 (DINOv2 ViT-H + DPT 256-bin + GEDI CNN)"
scene_type: "亚国家/全球多生态区 (美国加州 & 巴西圣保罗州全境制图，跨 15 个全球地理分区验证)"
dataset_scale: "SSL 无标注 1,800 万张 256×256 Maxar 缩略图；监督训练 ~5,800 景 1 km² NEON ALS CHM (80/10/10)；GEDI 1,300 万观测；9,000 张人工树冠二值分割验证图"
key_metrics: "ALS 跨区平均 MAE 2.8 m / RMSE 4.4 m / ME 0.6 m / Block-R² 0.63 (NEON 2.7 m, CA-Brande 0.6 m, São Paulo 5.1 m); 全球 2 万 GEDI 验证总 R² 从 0.52 提至 0.61"
code_url: "未提及"
zotero_item: "zotero://select/library/items/2YLMJ2U9"
zotero_pdf: "zotero://open-pdf/library/items/6MAQ327Z"
concepts:
  - "[[痛点_跨区域跨传感器泛化与少样本]]"
  - "[[范式_SAM与视觉基础模型微调]]"
  - "[[策略_多源跨模态融合机制]]"
  - "[[策略_多任务协同分割与属性反演]]"
status: "已精读梳理"
rating: 5
---

# Meta/WRI：基于 DINOv2 自监督 ViT 的亚米级卫星 RGB 冠层高度与树冠制图 (2024)

> **原文**：Very high resolution canopy height maps from RGB imagery using self-supervised vision transformer and convolutional decoder trained on aerial lidar | [在 Zotero 中查看](zotero://select/library/items/2YLMJ2U9) | [打开 PDF](zotero://open-pdf/library/items/6MAQ327Z)

## 1. 一句话研发定位（TL;DR）
针对 **10–30 m 星载 CHM（Sentinel/Landsat+GEDI）无法分辨单木** 且 **机载 LiDAR 地域稀缺难以全球泛化** 的瓶颈，Meta FAIR 与 WRI 提出 **两阶段基础模型方案**：先在 **1,800 万张全球 0.59 m Maxar RGB 切片**上用 **DINOv2 自监督预训练 ViT-Huge 编码器**，冻结编码器后接 **DPT 256-bin 分类解码器** 在美国 NEON 1 m ALS CHM 上监督回归冠高，最后用 **1,300 万全球 GEDI RH95 训练的轻量 CNN 施加逐像素尺度校准**；首次生成加州与圣保罗州亚米级 CHM（同时可阈值分解为树冠分割图），平均 **MAE 2.8 m、ME 0.6 m**。

## 2. 核心痛点与动机
- **粗分辨率全球树高图无法支撑单木与农林复合监测**：现有 Potapov (30 m) 与 Lang (10 m) 全球冠高产品在农林复合（agroforestry）、退化林恢复与单木碳核算中空间粒度过粗。
- **CNN 有效感受野局限于局部**：在近乎郁闭的密林中，单目 RGB 估高高度依赖远距离地面参考点与阴影线索，传统 CNN 的高斯有效感受野难以建模全局空间上下文。
- **机载 LiDAR 地理覆盖严重偏斜**：NEON 等高质量公开 ALS 集中在北美，直接用于南美热带林（如巴西圣保罗）会产生严重的系统性高度偏差。
- **ImageNet/社交图预训练模型迁移至卫星遥感效果欠佳**：消融表明直接用 ImageNet 或 Instagram (SWAG) 预训练的 ViT 做卫星冠高预测，表现甚至不如轻量 ResUNet-18。

## 3. 算法架构与核心机制（工程拆解）
- **输入表征与等地面尺度标准化**：
  - 源数据为 Maxar Vivid2 镶嵌 RGB（云量 $<2\%$，侧视角 $<30^\circ$，太阳天顶角 $<60^\circ$，赤道 GSD 0.597 m）；
  - 为消除 Web Mercator 随纬度的像元畸变，统一在**局部切平面坐标系**中按固定地面边长 `152.7 m × 152.7 m` 重采样为 `256 × 256` 缩略图，确保全球各纬度 GSD 严格一致。
- **阶段一：全球遥感领域自监督预训练（DINOv2 ViT-Huge）**
  - 在 **1,800 万张无标注 Maxar 全球缩略图**上运行 DINOv2 师生多视角掩码自监督学习（ViT-H, `16×16` patch），训练面向植被与卫星视角的通用编码器；随后**完全冻结教师编码器权重**，提取 4 个不同深度的多层空间特征图。
- **阶段二：DPT 卷积解码器 + 256-bin 分类式回归 + Sigloss**
  - 在冻结的 SSL 特征上从零训练 Dense Prediction Transformer (**DPT**) 卷积融合解码器，使用 NEON 1 m 机载 LiDAR CHM（约 5,800 景 `1 km × 1 km`，与卫星时间差 $<2$ 年）监督训练。
  - **防小值坍缩的关键输出头**：不直接回归标量高度，而是借鉴 AdaBins（Bhat et al., 2021）输出 **$B=256$ 个均匀高度分箱概率分布**，再与 $[0, B]$ 线性向量做内积求期望高度。
  - **单目深度尺度不变损失（Sigloss, Eigen et al. 2014）**：
    $$L = \alpha \sqrt{\frac{1}{T}\sum_i \delta_i^2 - \frac{\lambda}{T^2}\left(\sum_i \delta_i\right)^2}, \quad \delta_i = \log(\hat{c}_i) - \log(c_i), \ \lambda=0.85, \ \alpha=10$$
- **阶段三：全球 GEDI CNN 后处理尺度校准 + 地形坡度去偏技巧**
  - 仿真证明 NEON ALS CHM 的 95 分位数与 GEDI RH95 强相关（$R^2 = 0.88$）；
  - 另训一个轻量 CNN（5 层卷积 + 5 层 FC，输入 `128×128` RGB + 地理元数据 + 地形坡度），在 **1,300 万全球 GEDI RH95** 上用 L1 损失回归大尺度冠高 $G(x)$；**巧妙的地形去偏设计：训练时喂入地形坡度特征，推理时将坡度强制置 0**，从而剥离陡坡造成的 GEDI RH95 正向偏差！
  - 用块级 95 分位 CHM $Q(x)_{95}$ 构造平滑修正因子（20 px 高斯平滑 $s_\sigma$，裁剪至 $[0.5, 2.0]$）对高分 CHM 逐像素缩放：
    $$C'(x) = \gamma(x) \odot C(x), \quad \gamma(x) = \frac{1 + s_\sigma(G(x))}{1 + s_\sigma(Q(x)_{95})}$$
  - 分子分母 `+1` 用于抑制近零高度处的噪声比值爆炸。

## 4. 数据集、实验设计与关键定量结论
- **验证体系**：① 严格按站点隔离的 **NEON test**；② 外部独立 ALS：**CA-Brande**（加州海岸带）与 **São Paulo**（巴西圣保罗，pit-free CHM）；③ **20,000 条全球 15 分区独立 GEDI 观测**；④ 巴西圣埃斯皮里图州 **1,450 个 10×10 m 国家森林清查（NFI）实测样方**；⑤ **9,000 张人工标注 Maxar 二值树冠分割验证图**（冠高 $>1\text{ m}$ 且冠径 $>3\text{ m}$ 判为树）。
- **预训练数据源与解码头消融（无 GEDI 校准，表 1）**：

| 模型 / 输出头 (R回归 / C 256-bin) | 预训练数据 | NEON MAE / Block-R² / ME | São Paulo MAE / Block-R² / ME | CA-Brande MAE / Block-R² / ME |
| :--- | :--- | :---: | :---: | :---: |
| ResUNet (RN18) | ImageNet-1k | 3.1 / 0.63 / 0.0 | 5.2 / 0.42 / -2.2 | 0.6 / 0.74 / <0.1 |
| SWAG C (ViT-L) | Instagram | 3.0 / 0.63 / -1.6 | 5.8 / 0.16 / -4.3 | 0.7 / 0.56 / -0.6 |
| DINOv2 R (ViT-H) | ImageNet-22k+ | 3.0 / 0.62 / -1.4 | 5.7 / 0.27 / -2.9 | 0.6 / 0.62 / -0.4 |
| DINOv2 R (ViT-L) | Sat 3.5M | 2.8 / 0.67 / -1.2 | 6.0 / 0.14 / -4.2 | 0.6 / 0.70 / -0.5 |
| DINOv2 R (ViT-L) | Sat 18M | 2.9 / 0.66 / -1.4 | **4.9** / **0.46** / -1.9 | 0.6 / 0.68 / -0.5 |
| DINOv2 C (ViT-L) | Sat 18M | 2.7 / **0.70** / -0.9 | 5.0 / **0.46** / -2.1 | 0.6 / 0.80 / -0.3 |
| **DINOv2 C (ViT-H, SSL)** | **Sat 18M** | **2.6 / 0.70 / -0.9** | 5.2 / 0.39 / **0.4** | **0.6 / 0.81 / <0.1** |

- **GEDI 后处理校准与全球泛化结果（表 2 & 表 3）**：
  - **ALS 三区均值**：`SSL + GEDI` 取得 **MAE 2.8 m / RMSE 4.4 m / Block-R² 0.63**，且在跨大洲 OOD 的圣保罗数据集上将 MAE 从 5.2 降至 **5.1 m**、RMSE 从 7.5 降至 **7.3 m**、Block-R² 从 0.39 升至 **0.41**。
  - **全球 15 分区 20,000 GEDI 评测**：加入 GEDI 校准在 **42/45** 组合中提升 $R^2$，总体 $R^2$ 由 **0.52 跃升至 0.61**（SSL+GEDI 在 13/15 分区居首；北美 0.73、东欧 0.70、拉美 0.68、撒哈拉以南非洲 0.68、东亚 0.50，但北非 0.12、中亚 0.22 稀疏区仍低）。
- **公开产品**：完整亚米 CHM 数据已发布于 [AWS Open Data](https://registry.opendata.aws/dataforgood-fb-forests/) 与 [GEE App](https://wri-datalab.earthengine.app/view/submeter-canopyheight)。

## 5. 局限性、可借鉴点与研发启发
- **局限性与失效场景**：
  1. **输出为像素级 CHM 与二值冠层覆被，非直接单木实例掩膜**：虽可按 $>1\text{ m}$ 阈值分解出极高质量的亚米树冠覆被图并供下游分水岭/局部极大值提取单木，但本身未直接输出粘连树冠的实例 ID。
  2. **跨大洲绝对误差与侧视几何偏移**：在高度结构迥异的圣保罗热带林 MAE 仍达 5.1 m（Block-R² 0.41）；且 Maxar 高达 $30^\circ$ 的侧视角导致树冠投影位移，与正射 ALS 存在天然配准差。
  3. **干旱稀疏区与极高算力门槛**：北非（$R^2=0.12$）、中亚（$R^2=0.22$）矮灌疏林区精度偏低；1,800 万张图预训练 ViT-H 的算力门槛仅大厂可承受（但下游研究者可直接复用其开源权重/产品）。
- **可直接复用的工程启发**：
  - **遥感域内 SSL 远胜自然图像预训练**：不要盲信 ImageNet/通用 ViT 权重——卫星/航拍数据上的域内 DINOv2 自监督预训练是跨洲泛化的决定性因子；研发中应优先尝试遥感预训练主干（如 SatMAE、DINOv2-Sat、Meta CHM backbone）。
  - **“256-bin 分类求期望 + Sigloss”回归范式**：在用单目 RGB/多光谱反演树高、冠幅或生物量等长尾连续属性时，用分箱 Softmax 期望替代直接标量回归，能有效缓解向均值/小值坍缩的通病。
  - **“高分伪 CHM 赋能纯 RGB 单木提取”**：直接把这类高精度亚米 RGB→CHM 模型的预测高度图作为第 4 通道输入单木实例分割模型（如 StarDist / Mask2Former / SAM），有望在无 LiDAR 地区为纯 RGB 树冠分割注入关键 3D 高度分离先验！
  - **“训练输入干扰因子、推理置零”去偏技巧**：将地形坡度/太阳高度角等已知观测偏差源在训练期喂入网络，推理期置零来剥离系统偏差，极具普适工程美感。
- **关联技术专题卡**：
  - [[痛点_跨区域跨传感器泛化与少样本]]
  - [[范式_SAM与视觉基础模型微调]]
  - [[策略_多源跨模态融合机制]]
  - [[策略_多任务协同分割与属性反演]]
