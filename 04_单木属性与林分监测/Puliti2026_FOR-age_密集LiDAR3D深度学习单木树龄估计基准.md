---
title: "FOR-age: Benchmarking individual tree age estimation using 3D deep learning on dense laser scanning data"
authors:
  - "Puliti, Stefano"
  - "Xiang, Binbin"
  - "Wielgosz, Maciej"
  - "Handegard, Eivind"
  - "Cattaneo, Nicolas"
  - "Vergarechea, Marta"
  - "Gobakken, Terje"
  - "Hyyppä, Juha"
  - "Næsset, Erik"
  - "Vastaranta, Mikko"
  - "Yrttimaa, Tuomas"
  - "Astrup, Rasmus"
year: 2026
journal: "Remote Sensing of Environment"
domain: "单木属性与林分监测"
sensor: "LiDAR"
platform: "空天地多平台 (TLS / MLS / ULS / 直升机与固定翼高密 ALSHD)"
method_family: "森林 3D 全景分割骨干迁移微调 (ForestFormer3D 稀疏 U-Net) vs PointTransformerV3 从头训练 + GPS-time 航线稀疏增强"
scene_type: "北欧北方与亚高山针叶林 (挪威/瑞典/芬兰，涵盖同龄人工林、择伐复层林与原始老龄林)"
dataset_scale: "FOR-age 基准：1,775 株次单木点云 (992 株实测单木，199 块样地，84% 具地空同步配准)；云杉 581 株 + 赤松 411 株，树龄跨度 1–348 年 (均龄 53 年)"
key_metrics: "FineTune-FF3D 最佳：RMSE=21 年、MD=2 年、R²=0.74 (离散龄级分类 OA=76–77%)；Scratch-PT3 RMSE=23 年 (R²=0.68)；传统线性回归 RMSE=34 年 (100 年处饱和)；地空跨平台一致 (ALSHD RMSE=16 年 vs 地面 22 年)；双树种联合模型较单树种降低最高 6 年 RMSE"
code_url: "未提及"
zotero_item: "zotero://select/library/items/F5LEJGCN"
zotero_pdf: "zotero://open-pdf/library/items/8LRCLIQW"
concepts:
  - "[[策略_多任务协同分割与属性反演]]"
  - "[[范式_3D点云端到端实例分割]]"
  - "[[痛点_跨区域跨传感器泛化与少样本]]"
status: "已梳理"
rating: 5
---

# FOR-age：密集 LiDAR 3D 深度学习单木树龄估计基准 (2026)

> **原文**：FOR-age: Benchmarking individual tree age estimation using 3D deep learning on dense laser scanning data | [在 Zotero 中查看](zotero://select/library/items/F5LEJGCN) | [打开 PDF](zotero://open-pdf/library/items/8LRCLIQW)

## 1. 一句话定位（TL;DR）
开创森林 3D 视觉全新下游任务——**无损单木树龄反演**：发布首个跨空天地多平台激光扫描树龄基准 **FOR-age（1,775 个单木点云，树龄 1–348 年）**，并证明直接微调 **ForestFormer3D 全景分割预训练骨干**即可突破传统树高/冠幅模型在 100 年处的饱和瓶颈（$R^2=0.74$、$\text{RMSE}=21\text{ 年}$），精度超越人类野外非侵入式目测估算。

## 2. 核心方法 / 数据集规格与关键指标
- **FOR-age 数据集规格**：
  - **样本与龄级分布**：历时 3 年整合挪威、瑞典、芬兰 6 个项目共 **199 块样地、992 株人工精分单木（1,775 个扫描点云，84% 同时具备地基 MLS/TLS 与机载高密 ALSHD 配准观测）**；涵盖挪威云杉（581 株）与欧洲赤松（411 株），树龄跨越 **1–348 年**（均龄 53 年，长尾分布：<10 年占 6%、10–50 年 50%、50–100 年 28%、100–200 年 9%、>200 年 2%）。
  - **真值获取协议**：61% 为胸高生长锥钻芯/伐倒圆盘年轮计数，36% 为 1–48 年幼树点云轮生枝节（Whorl）人工标注，2% 为确切造林年份记录。
  - **多平台点云**：地面 MLS（GeoSLAM ZEB-Horizon）、TLS（Leica RTC360）；高密机载 ALSHD 含无人机 ULS（Riegl VUX1/MiniVUX）、直升机 ALS（1200–1500 pts/m²）及固定翼高密 ALS（Riegl VQ-1560 II S，940 m 航高，700 pts/m²）。按样地级空间隔离分层划分 70% / 15% / 15%。
- **核心建模与增强策略**：
  1. **Scratch-LR（基线）**：基于树高与冠投影面积的线性回归。
  2. **Scratch-PT3（PointTransformerV3 从头训练）**：仅输入 3D 坐标 $(X,Y,Z)$，5 阶段编码-解码（Z-order/Hilbert 曲线序列化，1 cm 体素采样），加权 MSE 损失对抗龄级不平衡，训练 300 epochs。
  3. **FineTune-FF3D（ForestFormer3D 迁移微调，最佳）**：保留森林 3D 全景分割基础模型 **ForestFormer3D** 的预训练 **3D 稀疏 U-Net 骨干**，移除分割解码器并挂接单木树龄回归头（0.05 m 体素、样本频率平方根倒数加权 MSE 损失、1200 epochs，单张 A100 训练约 31 小时），复用其已学得的枝叶语义与树木 3D 形态表征。
  4. **物理真实的 GPS-time 航线稀疏增强**：摒弃无物理意义的随机丢点，利用激光脉冲发射时间戳（GPS-time）切分不同扫描航带/步行回程（模拟单航带、隔一抽一、隔二抽一），以极低成本增强模型向稀疏低成本航飞数据的迁移能力。
- **关键定量指标（独立测试集）**：
  - **整体回归精度**：
    - **FineTune-FF3D**：**RMSE = 21 年、MD = 2 年、$R^2 = 0.74$**（离散龄级分类 OA = **76–77%**，且是唯一能识别出 **>200 年古树**的模型）；
    - **Scratch-PT3**：**RMSE = 23 年、MD = -4 年、$R^2 = 0.68$**；
    - **Scratch-LR**：**RMSE = 34 年**，且在 ~100 年处完全饱和，丧失古树识别力。
  - **跨平台一致性（119 株地空同测测试木）**：机载高密 **ALSHD RMSE = 16 年（MD = 2 年）**，甚至略优于地基 TLS/MLS（**RMSE = 22 年，MD = 3 年**），证明顶视高密点云捕获的冠层老化特征（枝条下垂、顶端生长衰减、枯枝格局）极具判别力。
  - **多树种联合建模增益**：云杉+赤松联合模型比单树种分建模型 **RMSE 最多降低 6 年**（隐式共享跨树种老化形态规律且扩增样本量）。
  - **GPS-time 增强效果**：在全密度数据上精度基本无损，但在单航带稀疏测试数据上迁移精度大幅跃升。

## 3. 对上游“树冠提取”的倒逼需求与协同价值
- **最重磅的范式验证：上游“3D 全景分割骨干”可直接充当下游全能森林 3D 基础模型！**
  - 本文核心结论证明：在 **ForAINet / SegmentAnyTree / ForestFormer3D** 等上游 3D 单木分割任务上预训练的稀疏 U-Net 骨干，已经隐式编码了枝叶分离、轮生枝间距、枝条粗度与冠层衰老等深层结构先验。**直接在该骨干上并联或微调属性回归头**，不仅省去从头训练，还将系统偏差（MD）减半、全面击败从头训练的 PTv3——这为**“单木 3D 实例分割 + 树种 + 树龄 + 生物量”一网多任务协同架构**提供了最强实证。
- **对上游 3D 点云形态完整性的要求**：
  - 树龄信号高度藏匿于细粒度分枝架构（如幼树轮生枝、老树宽扁垂冠与枝条枯损），因此上游单木提取需保留完整的**立体冠层分枝点云**（0.05 m 级体素细节），不能像传统 CHM 那样只留表层轮廓。
  - 值得注意的是，机载高密 ALSHD（700–1500 pts/m²）反演树龄比地面扫描更准，说明未来通过无人机/固定翼高密 LiDAR 即可大规模同步完成“单木提取 + 龄级结构制图”，无需逐株进林钻芯。

## 4. 局限性与可复用资产
- **局限性**：
  - 树种仅限于北欧 2 种针叶树（云杉、赤松），尚未验证冠形高度可塑的阔叶林以及极端复层林中“长期受压矮小古树”的反演表现；
  - >100 年尤其是 >200 年古树样本极度稀缺，高龄段残差离散度明显增大，且未提供预测置信区间（不确定度量化）；
  - 黑盒 3D 深度特征缺乏生态学可解释性，且尚未融入地形、气候与邻木竞争遮荫指数等立地条件。
- **可复用资产**：
  - **预训练迁移范式**：复用 **ForestFormer3D 3D 稀疏 U-Net 骨干**作为单木下游属性（树龄、木材质量、微生境等）的统一预训练特征提取器；
  - **数据增强技巧**：**GPS-time 航线/行程切片稀疏增强**——比随机丢点更逼真地模拟低重叠度、单航带、扫描边缘点云，可直接复用于任何 LiDAR 单木分割与分类模型的跨密度泛化训练；
  - **关联技术专题**：[[策略_多任务协同分割与属性反演]]、[[范式_3D点云端到端实例分割]]、[[痛点_跨区域跨传感器泛化与少样本]]。
