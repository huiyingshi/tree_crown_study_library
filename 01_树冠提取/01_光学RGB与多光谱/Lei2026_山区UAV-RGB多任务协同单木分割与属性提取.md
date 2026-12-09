---
title: "A multi-task collaborative method for individual tree segmentation and multi-dimensional attribute extraction in mountainous areas using deep learning technologies"
authors:
  - "Lei, Guangbin"
  - "Li, Ainong"
  - "Bian, Jinhu"
  - "Zhang, Zhengjian"
  - "Lin, Xiaohan"
  - "Nan, Xi"
  - "Naboureh, Amin"
  - "Chen, Yulan"
  - "Deng, Yi"
year: 2026
journal: "International Journal of Applied Earth Observation and Geoinformation"
domain: "树冠提取"
sensor: "光学RGB与多光谱"
platform: "无人机 UAV RGB (Feima V500 61MP, 0.2 m GSD, 仿地飞行) + 局部样地 UAV LiDAR (Livox Avia 400 pts/m², 0.2 m CHM)"
method_family: "深度学习语义+核密度与标记控制分水岭两阶段 ITS + 序贯迁移学习多任务协同 (U-Net++ Self-Attention)"
scene_type: "复杂高山自然林 (四川王朗国家级自然保护区 5 km × 5 km, 高差 >1000 m, 针叶/阔叶/灌丛)"
dataset_scale: "30 个空间隔离 100 m × 100 m 样地共 5,523 个人工树冠 (21 样地 4,109 冠训练 / 9 样地 1,414 冠独立验证); 全区制图 290,192 株"
key_metrics: "ITS: Precision 95.40%, Recall 95.33%, F1 0.9537 (Omission 9.12%→4.67%), mIoU 0.8481; 冠幅 R² 0.9457 / RMSE 0.43 m; 树高 RMSE 7.15 m→3.48 m; 林型分类 OA 81.68%→92.51%"
code_url: "https://github.com/leiguangbin/MTC-ITSMAE"
zotero_item: "zotero://select/library/items/BFR86IRP"
zotero_pdf: "zotero://open-pdf/library/items/8WGZDU55"
concepts:
  - "[[痛点_树冠粘连与下层木遮挡]]"
  - "[[范式_深度学习与传统几何先验结合]]"
  - "[[策略_多任务协同分割与属性反演]]"
status: "已精读梳理"
rating: 4
---

# 山区 UAV-RGB 两阶段单木分割与多任务序贯属性协同提取 (2026)

> **原文**：A multi-task collaborative method for individual tree segmentation and multi-dimensional attribute extraction in mountainous areas using deep learning technologies | [在 Zotero 中查看](zotero://select/library/items/BFR86IRP) | [打开 PDF](zotero://open-pdf/library/items/8WGZDU55)

## 1. 一句话研发定位（TL;DR）
面向 **高差超 1000 m 的高山复杂多层次自然林（四川王朗保护区 5 km × 5 km）**，仅用 **0.2 m 仿地飞行 UAV RGB**（辅以局部 3 个样地 LiDAR CHM 训练树高回归），提出 **“带自注意力与冠隙加权的 U-Net++ + 核密度局部极大值驱动标记控制分水岭”两阶段单木分割**，并通过 **编码器权重序贯迁移（Sequential Transfer Learning）** 串联单木分割、冠幅、树高与林型分类，将单木漏检率由 **9.12% 压至 4.67%**（F1 **0.9537**），同时令树高 RMSE 减半（**7.15 m → 3.48 m**）、林型 OA 大升（**81.68% → 92.51%**）。

## 2. 核心痛点与动机
- **山地复杂森林单木粘连与欠分割严重**：地形剧烈起伏带来严重阴影与冠层遮挡，纯传统分水岭对参数敏感，而纯端到端深度学习语义模型即便引入冠隙加权，在阔叶林紧密粘连处仍有明显欠分割（漏检率达 9.12%）。
- **单木多维属性反演高度碎片化**：树高依赖昂贵 LiDAR（难以覆盖整片 25 $\text{km}^2$ 高山区）、冠幅依赖光学、林型依赖光谱；若各任务彼此割裂独立建模，不仅重复计算且忽略了冠型、树高与林型间的内在物理关联。
- **传统联合多任务网络（MTL）难平衡异构任务**：分割、连续回归（CHM）与多分类（林型）损失尺度与收敛速度迥异，同时端到端联合优化易产生梯度冲突；改用**序贯迁移学习**复用共享 U-Net++ 编码器表征更为稳健。

## 3. 算法架构与核心机制（工程拆解）
- **输入数据与样本防泄漏设计**：
  - Feima V500（61MP）仿地 500 m 采集 **0.2 m RGB**（RTK 控点平面误差 $<3\text{ cm}$）；DJI D2000 + Livox Avia 在针叶、阔叶、灌丛 3 类代表区采 400 $\text{pts/m}^2$ 点云，经布料模拟滤波（CSF，适配陡坡）+ 普通克里金插值生成 0.2 m LiDAR CHM。
  - 沿海拔/坡度/林型布设 **30 个空间不重叠 `100 m × 100 m` 样地**（阔叶 12、针叶 9、灌丛 9），按 **样地级 70%/30% 隔离划分**（21 样地 4,109 冠训练，9 样地 1,414 冠验证），彻底规避同样地空间自相关。
- **阶段一：U-Net++ (Self-Attention) 双头初步分割**
  - 采用 TreeCountSegHeight（Li et al., 2023a）的 **U-Net++ + Self-Attention** 骨干，同时输出：① **初步树冠语义掩膜**；② **树核密度图（Tree Kernel Density Map）**（真值由树冠中心高斯核密度估计生成）。
  - **冠隙加权联合损失**：对冠间隙像素赋予更高分类权重（作者在 1–7 间网格调优，选定 **weight=3** 替代原文献推荐的 5，平衡去粘连与单冠完整性），联立核密度回归损失共同优化。
- **阶段二：标记控制分水岭几何精修 + 冠幅计算**
  - 对 UAV RGB 用 `3×3` Sobel 算子提灰度边缘图，经 `3×3` 形态学开闭运算降噪；
  - 以 **阶段一初步掩膜作空间约束**（保护已正确分割的单冠与背景），以 **核密度图提取的局部极大值作分水岭种子标记（Markers）**，执行标记控制分水岭，专攻残余粘连/合并冠的几何劈分；
  - **冠幅估算**：对最终单冠轮廓求凸包（消除局部凹陷干扰）后取 **最小外接圆直径**。
- **阶段三：多任务序贯迁移学习（ITS → 树高 / 林型）**
  - 统一复用 U-Net++ 编码器结构，探索多种传递路径：
    - **树高预测（CHM 回归）**：解码头换线性激活，用局部 LiDAR CHM 监督训练；对比“直接 RGB 训练”、“ITS→Height 迁移”和“ITS→Classification→Height 迁移”；单木树高取冠内预测 CHM 的 **99 分位数**（$H_{\text{tree}} = \text{quantile}_{0.99}$，抗异常噪点）。
    - **林型分类（针叶/阔叶/灌丛 3 通道 Softmax）**：对比“直接分类”、“ITS→Classification 迁移”和“Height→Classification 迁移”；针对类别不平衡与冠内光谱异质性，采用 **改进多尺度 Focal Loss + 冠心空间加权机制**（以冠质心为圆心、半冠幅为半径的核心圆内像素赋予 **1.5× 损失权重**，弱化冠缘阴影与混合像元干扰）。

## 4. 数据集、实验设计与关键定量结论
- **训练配置**：TensorFlow 2.5，RTX 3090 (24GB)，Adam LR=`1e-4`，batch size=16；ITS 训练 1,000 epochs，树高与林型各训练 600 epochs。一对一拓扑匹配阈值 $\text{IoU} \ge 0.5$。
- **两阶段 ITS 消融对比（9 个独立验证样地，1,414 株参考树，表 1）**：

| 阶段 | Omission (株 / %) | Commission (株 / %) | Precision (%) | Recall (%) | F1-score | mIoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 仅 U-Net++ 深度学习分割 | 129 / 9.12% | 65 / 4.81% | 95.19 | 90.88 | 0.9298 | 0.8369 |
| **+ 标记控制分水岭精修** | **66 / 4.67%** | **65 / 4.60%** | **95.40** | **95.33** | **0.9537** | **0.8481** |

- **分林型与多属性核心指标（据正文与摘要）**：
  - **分林型召回**：分水岭精修在粘连最严重的**阔叶林**提升最大，但阔叶林最终 Recall（**93.80%**）仍低于针叶林（**96.20%**）和灌丛（**96.56%**）。
  - **冠幅几何精度（1,348 匹配树）**：$R^2 = \mathbf{0.9457}$，RMSE = **0.4307 m**，MAE = **0.3118 m**（回归斜率略低于 1:1，存在轻微系统性低估，源于冠隙加权损失对冠缘的侵蚀效应）。
  - **多任务序贯迁移收益（摘要总指标）**：树高预测 RMSE 从 **7.1504 m 降至 3.4825 m**（误差腰斩）；林型分类 OA 从 **81.68% 升至 92.51%**（+10.83 pp）。
  - **大区制图规模**：在王朗 5 km × 5 km 全区共提取 **290,192 株单木**（平均密度 116 株/ha）。

## 5. 局限性、可借鉴点与研发启发
- **局限性与失效场景**：
  1. **冠隙加权导致冠幅轻微低估**：为拆粘连提高冠隙权重（weight=3）会使预测掩膜向冠心轻微收缩，造成冠幅系统性偏小（虽总体 RMSE 仅 0.43 m）。
  2. **缺乏与主流实例分割模型的横向对比**：ITS 部分仅做了自身两阶段消融（DL vs DL+Watershed），未与 Mask R-CNN、StarDist、Mask2Former 等单阶段/两阶段实例模型在同样地上对比；且树高/林型迁移仅在单一保护区验证，跨山地泛化能力未知。
  3. **林型分类粒度较粗**：当前仅分 3 大林型（针叶/阔叶/灌丛），尚未精细至具体树种级别。
- **可直接复用的工程启发**：
  - **“语义掩膜限域 + 核密度局部极大值标记 + Sobel 边缘分水岭”轻量后处理**：在不增加误检（Commission 几乎不变，65 株）的前提下将漏检直接砍半（9.12%→4.67%），非常适合挂载在任何语义+中心热图分割模型后端专治阔叶林粘连！
  - **冠心 1.5× 空间加权 Focal Loss**：做单木树种/林型分类时，给冠幅内圈核心区（半径 $0.5 \times \text{CW}$）加权 1.5 倍，可非常干净地规避冠缘阴影、背景透出与边界配准误差对分类器的污染。
  - **“局部 LiDAR + 全区 RGB + 序贯编码器迁移”范式**：实际林业调查中 LiDAR 往往只够飞样地而 RGB 能飞全区，先训全区 RGB 分割编码器再序贯迁移到局部 LiDAR CHM 回归，能把单目 RGB 估高 RMSE 从 7.15 m 压到 3.48 m，工程性价比极高。
- **开源代码**：[MTC-ITSMAE (GitHub)](https://github.com/leiguangbin/MTC-ITSMAE)
- **关联技术专题卡**：
  - [[痛点_树冠粘连与下层木遮挡]]
  - [[范式_深度学习与传统几何先验结合]]
  - [[策略_多任务协同分割与属性反演]]
