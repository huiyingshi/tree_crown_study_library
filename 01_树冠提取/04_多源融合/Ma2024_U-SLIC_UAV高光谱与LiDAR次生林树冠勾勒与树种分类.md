---
title: "A deep-learning-based tree species classification for natural secondary forests using unmanned aerial vehicle hyperspectral images and LiDAR"
authors:
  - "Ma, Ye"
  - "Zhao, Yuting"
  - "Im, Jungho"
  - "Zhao, Yinghui"
  - "Zhen, Zhen"
year: 2024
journal: "Ecological Indicators"
domain: "树冠提取"
sensor: "多源融合"
platform: "UAV (150波段HSI + DJI M600 Pro / Riegl miniVUX-1UAV LiDAR; 跨区验证含6波段多光谱)"
method_family: "深度学习与超像素混合分割 (U-SLIC: U-Net + SLIC) + RFECV特征选择多源融合注意力分类 (1D/2D/3D-CNN + CBAM)"
scene_type: "东北天然次生林（帽儿山针阔混交林/阔叶混交林；跨区泛化验证：黑龙江穆棱地区）"
dataset_scale: "主区(帽儿山): 0.5 m HSI(150波段, 390-1065 nm) + 270 pts/m2 LiDAR(0.5 m CHM), 50块30x30 m样地共2104株(DBH>10 cm), 6类(7:3划分, 训练增强后4335株, 测试630株); 跨区(穆棱): 6样地351株(LiDAR + 0.2 m 6波段多光谱)"
key_metrics: "U-SLIC树冠分割: Recall=0.92, Precision=0.79, F-score=0.85 (超MCW 0.70与SLIC 0.74; 穆棱跨区F=0.86); 树种分类: 1D-CNN+CBAM+RFECV最优OA=0.83(摘要/Table 4; 融合+筛选较单HSI 0.68升+0.15, 较单LiDAR 0.55升+0.28; 穆棱跨区OA=0.84)"
code_url: "未提及"
zotero_item: "zotero://select/library/items/RN98FKFQ"
zotero_pdf: "zotero://open-pdf/library/items/L477DYFN"
concepts:
  - "范式_深度学习与传统几何先验结合"
  - "策略_多源跨模态融合机制"
  - "痛点_树冠粘连与下层木遮挡"
  - "痛点_跨区域跨传感器泛化与少样本"
status: "已精读梳理"
rating: 4
---

# U-SLIC + 1D-CNN-CBAM：UAV 高光谱与 LiDAR 天然次生林树冠勾勒与树种分类 (2024)

> **原文**：A deep-learning-based tree species classification for natural secondary forests using unmanned aerial vehicle hyperspectral images and LiDAR | [在 Zotero 中查看](zotero://select/library/items/RN98FKFQ) | [打开 PDF](zotero://open-pdf/library/items/L477DYFN)

## 1. 一句话研发定位（TL;DR）

针对东北天然次生林多层次复层混交、冠层粘连破碎导致的单木勾勒失真与树种标签混杂难题，提出“**CHM 驱动的 U-SLIC 混合分割 + 特征级融合 RFECV 筛选 + 1D-CNN-CBAM 分类**”框架：先用 **U-Net（去背景提连片冠层）+ SLIC（精细化冠缘边界）** 在 0.5 m LiDAR CHM 上实现高精度树冠勾勒（F=0.85，跨区穆棱 F=0.86）；再从 916 维 HSI+LiDAR 特征池筛选 95 维核心特征，借助 Grad-CAM 与 SHAP 揭示**冠层中心像素比边缘更纯净**的机理，证明 **1D-CNN + CBAM（OA=0.83）在复层次生林中反超 2D/3D-CNN**，并在跨区异源多光谱数据上保持 0.84 OA。

## 2. 核心痛点与动机

- **天然次生林的冠层模糊与破碎化**：历经长期采伐更新的东北天然次生林（针阔混交与阔叶混交）树种多、郁闭高、多层次重叠。传统局部标记分水岭（MCW）与纯超像素（SLIC）过/欠分割严重；纯语义分割网络（U-Net）在像元级分类时易出现**树冠破碎与粘连边界不清**。
- **高光谱单模态的“同物异谱/异物同谱”与空间块混杂陷阱**：
  - 仅用高光谱易受光照阴影与类内变异干扰，需引入 LiDAR 三维垂直结构特征互补；
  - 更关键的是，常规认为 2D/3D-CNN 利用空间邻域必然优于 1D-CNN，但在天然次生林中，以树顶为中心截取的方形图像块常混入相邻不同树种的枝叶，造成 **2D/3D 空间卷积的样本类别混杂（Class Blending）**。

## 3. 算法架构与核心机制（工程拆解）

### 3.1 跨模态配准与分工融合层级
- **空间分辨率统一配准**：UAV HSI（航高 300 m，150 波段 390–1065 nm，4.5 nm 宽，RTK 几何校正 + Megacube 辐射/白板反射率校正）与 UAV LiDAR（DJI M600 Pro + Riegl miniVUX-1UAV，905 nm，100 kHz，**270 pts/m²**）均输出 **0.5 m 空间分辨率**（HSI 与 CHM 像素级对齐）。
- **两阶段跨模态分工融合**：
  1. **分割阶段（纯 LiDAR CHM 驱动，避免 HSI 噪声）**：对比实验证实，在 HSI 上直接跑 U-Net 会导致树冠严重破碎不连续，而 **CHM 能提供连续完整的冠层形态**，因此分割阶段专由 CHM 驱动。
  2. **分类阶段（对象/特征级多源融合 + RFECV 冗余压缩）**：在勾勒出的树冠上联合提取 HSI 与 LiDAR 高维特征，经递归特征消除交叉验证（RFECV）压缩后送入带注意力机制的 CNN 分类器。

### 3.2 阶段一：U-SLIC 混合单木树冠勾勒（深度学习 + 传统超像素）
- **第一步（U-Net 冠层前景提取）**：利用编码-解码 U-Net 在 0.5 m CHM 上区分树冠区域（白）与非冠层背景（黑），充分发挥深度网络抑噪与背景剔除能力。
- **第二步（SLIC 边界细化）**：在 U-Net 输出的冠层掩码约束下运行 SLIC 超像素聚类，合并纹理、亮度相似的局部像素块，精准勾勒相邻单木冠层边界，弥补纯 U-Net 边界模糊与碎片化短板。

### 3.3 阶段二：916→95 维多源特征融合 + 1D/2D/3D-CNN + CBAM + 可解释性
- **多源特征池构建（共 916 维）**：
  - **HSI 特征（819 维）**：150 维原始光谱 + 496 维 GLCM 纹理（仅针对光谱差异显著的 500–600 nm 和 750–900 nm 波段计算）+ 23 种植被指数 + 150 维一阶微分光谱（FOD）；
  - **LiDAR 特征（97 维）**：45 维高度特征 + 42 维回波强度特征 + 10 维点云密度特征。
- **RFECV 贪心特征筛选**：剔除高维冗余与无关变量，最终保留 **95 维最优特征子集**（21 光谱[集中于 90–150 号近红外及 1–10 号紫光波段] + 18 可见光 GLCM + 13 FOD + 15 植被指数 + 17 LiDAR 高度 + 11 LiDAR 强度）。
- **分类模型与 CBAM 注入**：系统对比 1D-CNN（输入树冠中心像素特征向量）、2D-CNN（光谱+纹理，$7\times 7$ 切片 = $3.5\times 3.5$ m 匹配约 4 m 均冠幅）与 3D-CNN（空-谱-纹理），每两层卷积后加 BN 与 Dropout 防过拟合，并在输出层前嵌入 **CBAM（通道注意力 + 空间注意力）**；RMSProp（lr=0.0001），随机搜索超参（batch size 48–63，epoch 185–241）。
- **双重可解释性诊断**：利用 **Grad-CAM** 可视化像素空间重要性，利用 **SHAP** 量化 95 个多源特征对各树种的全局/局部贡献。

## 4. 数据集、实验设计与关键定量结论

- **研究区与样本量**：
  - **主研究区（黑龙江帽儿山实验林场，264.08 km²）**：2021–2022 年夏季采集；实地调查 **50 块 $30\times 30$ m 样地**（42 块针阔混交 + 8 块阔叶混交），记录 DBH > 10 cm 的 RTK 定位单木 **2104 株**，分为 **6 类**：红松（519）、白桦（376）、水曲柳（213）、胡桃楸（240）、榆树（335）、其他阔叶（山杨/蒙古栎/椴树/五角枫共 421）。严格按 **7:3 先划分训练/测试再仅对训练集做翻转旋转增强**以防数据泄露（增强后训练集 4335 株，测试集 630 株）。
  - **跨区域异源传感器验证区（黑龙江穆棱地区）**：6 块样地共 **351 株**（7 类含云杉等），使用相同参数 LiDAR + **0.2 m 分辨率 6 波段 UAV 多光谱**（R/G/B/红边/2×NIR）。
- **单木分割定量对比（Table 3，50 样地均值；正样本判定为重叠 >50% 且 1-to-1 唯一对应）**：
  - **MCW（标记分水岭）**：匹配 1538 株，Recall = 0.72, Precision = 0.68, **F-score = 0.70**；
  - **SLIC**：匹配 1599 株，Recall = 0.75, Precision = 0.73, **F-score = 0.74**；
  - **U-SLIC（本文）**：匹配 **1830 株**，**Recall = 0.92, Precision = 0.79, F-score = 0.85**（较 MCW 提升 +0.15，较纯 SLIC 提升 +0.11）；
  - **穆棱跨区迁移**：Recall = 0.92, Precision = 0.83, **F-score = 0.86**，跨区泛化极稳。
- **多源融合、特征选择与 CBAM 消融实验（Table 4，OA 指标）**：

| 特征配置 | 1D-CNN | 1D-CNN+CBAM | 2D-CNN | 2D-CNN+CBAM | 3D-CNN | 3D-CNN+CBAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 仅 HSI（未筛选） | 0.61 | 0.68 | 0.54 | 0.66 | 0.56 | 0.69 |
| 仅 LiDAR（未筛选） | 0.51 | 0.55 | 0.44 | 0.53 | 0.46 | 0.54 |
| HSI + LiDAR（未筛选） | 0.71 | 0.73 | 0.52 | 0.68 | 0.61 | 0.72 |
| **RFECV 筛选 HSI + LiDAR** | **0.75** | **0.83** | 0.62 | 0.73 | 0.68 | 0.77 |

  *(注：正文结论第 6 节有一处笔误写作 OA=0.85，而摘要、第 4.2 节正文及 Table 4 均一致报告最优 OA 为 **0.83**。)*
- **核心发现与穆棱跨传感器验证（Table 5）**：
  - **多源融合 + 特征选择增益**：在 1D-CNN+CBAM 下，HSI+LiDAR 筛选后达到 **0.83**，较单 HSI（0.68）**+0.15**，较单 LiDAR（0.55）**+0.28**，较未筛选直接拼接（0.73）**+0.10**；且融合大幅降低了“Others”类与红松/胡桃楸间的误分。
  - **CBAM 稳定增效**：对 1D / 2D / 3D-CNN 分别带来 **+0.08、+0.11、+0.09** 的 OA 提升，并缓解了树种制图斑块碎片化。
  - **穆棱异源多光谱+LiDAR 泛化**：1D-CNN+CBAM 取得 **OA = 0.84**（高于 3D-CNN+CBAM 的 0.81 与 2D-CNN+CBAM 的 0.78），验证了框架在降级为 6 波段多光谱时的稳健性。
  - **Grad-CAM 与 SHAP 机理解析**：Grad-CAM 证实树冠中心（树顶）像素分类权重远高于易混杂的边缘像素，解释了 1D-CNN 胜过 2D/3D-CNN 的根源；SHAP 表明**植被指数（单特征贡献最高）、近红外光谱、可见光 GLCM 纹理与 LiDAR 高度特征**是最核心判别因子。

## 5. 局限性、可借鉴点与研发启发

- **局限性**：
  1. **矮小下层木漏检与边缘截断**：U-SLIC 仍基于 0.5 m CHM 栅格，对林下矮树存在漏检（地面参考仅记录了 UAV 可见的 DBH > 10 cm 单木），且样地边界处树冠勾勒不准、U-Net 掩码仍有轻微碎片化。
  2. **非端到端且依赖重特征工程**：916 维手工提取 + RFECV 筛选 + 随机搜索调参链路较长，且需先分割再分类，人工标注样本工作量大（作者建议未来引入自监督/半监督或自动样本生成）。
  3. **未利用多时相物候特征**：仅用夏季单期影像，未利用温带落叶阔叶林春秋季显著物候色差。
- **工程可借鉴点与研发启发**：
  1. **“CHM 负责分割、HSI+LiDAR 负责分类”的模态解耦原则**：当手头同时具备无人机 LiDAR 与高光谱时，**切忌强行用含噪高光谱做底层树冠分割**；用高信噪比 CHM + 轻量 U-Net+SLIC 拿到干净边界，再做多源特征融合分类，工程稳定性更高。
  2. **密集混交林分类慎用大窗口 2D/3D-CNN**：Grad-CAM 给出的核心警示——**在冠层重叠严重的天然林中，边缘像素是毒药（类别混杂）**。分类特征提取应聚焦树顶/冠层核心区（或引入中心注意力掩码），用 1D-CNN+CBAM 或树冠核心池化往往比直接切方框喂 2D/3D-CNN 更准、更省算力。
  3. **融合前必须做特征选择**：未经 RFECV 降噪直接拼接 HSI+LiDAR 在 2D-CNN 上甚至倒退（0.54 → 0.52），经特征筛选后才实现跃升（0.73 → 0.83）。

## 6. 关联技术专题卡

- [[范式_深度学习与传统几何先验结合]]
- [[策略_多源跨模态融合机制]]
- [[痛点_树冠粘连与下层木遮挡]]
- [[痛点_跨区域跨传感器泛化与少样本]]

> [!note]- Zotero 原始笔记与批注
> **Zotero 笔记**：
> 已读
>
> **Zotero 批注**：
> - `[p.2]` "extensive logging activities spanning numerous years in the region"
> - `[p.2]` "mixed broadleaf and mixed coniferous-broadleaf forests"
> - `[p.4]` "tree crown fragmentation and unclear boundary demarcation"
> - `[p.4]` "The reference crown, manually outlined based on individual tree location and crown size, was considered accurate when the overlap with the detected crown exceeded 50 %, and simultaneously, the reference crown corresponded solely to one detected crown."
> - `[p.8]` "Model importance of individual trees for tree species classification based on Grad-CAM."
