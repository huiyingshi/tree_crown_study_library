---
title: "Bringing SAM to new heights: Leveraging elevation data for tree crown segmentation from drone imagery"
authors:
  - "Teng, Mélisande"
  - "Ouaknine, Arthur"
  - "Laliberté, Etienne"
  - "Bengio, Yoshua"
  - "Rolnick, David"
  - "Larochelle, Hugo"
year: 2025
journal: "NeurIPS 2025 (39th Conference on Neural Information Processing Systems)"
domain: "树冠提取"
sensor: "多源融合"
platform: "UAV (RGB + SfM 摄影测量衍生 DSM)"
method_family: "视觉基础模型参数高效提示学习 + 高程特征融合 (BalSAM / RSPrompter + 可训练DSM编码器)"
scene_type: "跨生态区三大森林类型（北方人工林 Quebec Plantations、温带密闭林 SBL、热带雨林 BCI）"
dataset_scale: "3大公开基准(1024x1024切片, 50%重叠, 地理分块防空间泄露): Quebec Plantations(15站点, 5 mm/px, 9类); SBL(温带林, 1.9 cm/px, 22933株, 18类); BCI(50 ha热带林, 4 cm/px, 1 m垂直分辨率8-bit DSM, 2280株, 31科)"
key_metrics: "Quebec Plantations: BalSAM wmAP=64.84/mAP=54.40/mIoU=83.24 (RSPrompter 62.37, Mask R-CNN+DSM 60.32, Mask R-CNN 58.30, SAM 8.05-11.17); SBL: RSPrompter wmAP=29.44, BalSAM 29.12(mIoU 66.02最优); BCI: Mask R-CNN+DSM encoder wmAP=11.86, RSPrompter 11.53, BalSAM 10.42(多类mAP 8.48最优)"
code_url: "https://github.com/melisandeteng/BalSAM"
zotero_item: "zotero://select/library/items/ZFYDK228"
zotero_pdf: "zotero://open-pdf/library/items/6UZ3I3I2"
concepts:
  - "范式_SAM与视觉基础模型微调"
  - "策略_多源跨模态融合机制"
  - "痛点_跨区域跨传感器泛化与少样本"
  - "痛点_树冠粘连与下层木遮挡"
status: "已精读梳理"
rating: 5
---

# BalSAM：零额外成本融合 SfM-DSM 高程的 SAM 提示微调树冠实例分割基准 (2025)

> **原文**：Bringing SAM to new heights: Leveraging elevation data for tree crown segmentation from drone imagery | [在 Zotero 中查看](zotero://select/library/items/ZFYDK228) | [打开 PDF](zotero://open-pdf/library/items/6UZ3I3I2)

## 1. 一句话研发定位（TL;DR）

Yoshua Bengio 与 Hugo Larochelle 等团队发表于 **NeurIPS 2025** 的标杆级实证与方法论文：首次在北方人工林、温带密闭林、热带雨林三大公开高分辨率无人机基准上，系统评估 **SAM 各类用法** 与 **零额外采集成本的 SfM-DSM 高程融合** 对单木实例分割与树种分类的真实效果；提出 **BalSAM**（在冻结 SAM ViT-H 图像编码器与掩码解码器的 RSPrompter-anchor 框架中引入可训练 3 层 CNN DSM 编码器，将 DSM 嵌入与图像嵌入逐元素相加送入解码器），证明**开箱即用 SAM（含规则/检测框提示）远不如 Mask R-CNN，唯有端到端提示微调（RSPrompter/BalSAM）+ 视林分结构而定的 DSM 融合才能稳定刷新 SOTA。**

## 2. 核心痛点与动机

- **单木级标注稀缺与 SAM 实际效能迷思**：单木树冠实例分割与树种识别是精准碳储量（异速生长方程依赖树种、冠面积与树高）和生物多样性评估的基石，但高质量单木标注极度稀缺。尽管 SAM 拥有强大零样本能力，其在航空俯视密集林冠上的自动模式表现不佳，全参数微调 ViT-Huge（632M 参数）对普通林业从业者而言算力门槛又过高。
- **免费且天然配准的 3D 信息被长期闲置**：LiDAR CHM 虽能提供三维冠层结构，但硬件昂贵且存在跨传感器配准误差；而无人机 RGB 正射影像在 SfM 摄影测量拼接过程中**天然副产高密度三维点云与数字表面模型（DSM）**，无需额外传感器成本、与 RGB 像素级天然对齐，且冠层表面三维表征精度可媲美 LiDAR，但在单木实例分割与 SAM 体系中尚未被系统利用。
- **缺乏跨生态区横向基准**：既有方法大多在单一林型验证，无法回答“DSM 高程到底在哪些林型有用、在哪些林型失效”这一核心工程问题。

## 3. 算法架构与核心机制（工程拆解）

### 3.1 跨模态配准与标准化
- **天然同源配准**：RGB 正射影像与 DSM 均由同一套无人机 RGB SfM 摄影测量流程生成，实现零硬件增量成本的像素级对齐。
- **高程归一化**：对每张 $1024\times 1024$ 样本切片，将 DSM 按样本内最大值归一化（消除绝对海拔偏移）。

### 3.2 四类跨模态融合层级系统拆解
本文横向打通了 **Prompt 级、输入级、特征编码级、密集提示/解码器嵌入级** 四种 RGB+DSM 融合路线：
1. **Prompt 级融合（零样本：`SAM + DSM prompts`）**：
   - 借鉴传统分水岭思想，从 DSM 中提取局部极大值（疑似树顶点）作为点提示喂给零样本 SAM（ViT-H），再做 NMS 去重。
   - 同时测试了把原始 DSM 直接当 SAM Dense Prompt（密集掩码提示），因 SAM Dense Prompt 设计预期为二值掩码，效果极差。
2. **输入级融合（4 通道堆叠：`Mask R-CNN+DSM`、`Faster/Mask R-CNN+SAM+DSM`、`Mask2Former+DSM`）**：
   - 将 DSM 作为第 4 通道直接拼接到 RGB 之后；修改 ResNet-50 / Swin 首层卷积为 4 通道随机初始化，并将原 ImageNet 预训练权重回填至前 3 个 RGB 通道。
   - 额外消融测试了叠加 DSM 水平与垂直梯度图作为第 5、6 通道。
3. **特征编码器级融合（`Mask R-CNN + DSM encoder`）**：
   - 在与 RGB 拼接送入 Mask R-CNN 前，先用独立 CNN 模块对 DSM 编码提特征，增强模型对高程表征的处理容量（在 BCI 热带林上取得最优 wmAP）。
4. **BalSAM（基于 RSPrompter 的解码器嵌入级参数高效融合）**：
   - 冻结 SAM ViT-Huge 图像编码器（632M 参数）与掩码解码器，沿用 **RSPrompter-anchor**（基于 Faster R-CNN 结构的轻量化 Prompter 从 SAM 图像特征学习任务专属稀疏提示与树种分类）。
   - **核心创新（可训练 DSM 编码器）**：仿照 SAM 原生 Dense Prompt Encoder 结构，设计一个 **3 层 CNN（含 LayerNorm + GeLU）** 作为可训练 DSM 编码器；将编码后的 DSM 嵌入与 SAM 图像编码器输出的特征嵌入做**逐元素相加（Element-wise Sum）**，再将融合后的全局嵌入送入 SAM 掩码解码器（类比密集提示注入），端到端引导冠层边界分割与树种分类。
   - **变体消融**：亦测试了（a）把 DSM 嵌入加到图像嵌入后送入 Prompt Encoder；（b）Mask Decoder 仅经 Prompt Encoder 间接接收 DSM 信息——在 BCI 上均未优于原始 BalSAM 解码器直加方案。

## 4. 数据集、实验设计与关键定量结论

- **三大跨生态区基准（统一 `geodataset v0.2.2` 切为 $1024\times 1024$ 切片，50% 重叠，严格按地理区块划分训练/验证/测试防空间自相关泄露）**：
  1. **Quebec Plantations（北方人工林）**：15 个样地，分辨率 **5 mm/px**，9 类（主要树种+Other），幼龄人工林、行距整齐、林下地表可见。
  2. **SBL / Quebec Trees（温带密闭林）**：2021-09-02 单期影像，分辨率 **1.9 cm/px**，**22,933 株**手工标注单木，18 类（11 种+4 属+2 科+枯立木+Other），高郁闭度紧密重叠冠层。
  3. **BCI（巴拿马热带雨林）**：50 ha 样地，分辨率 **4 cm/px**，2,280 株人工+SAM精修树冠（原 112 种按科合并为 **31 类**），DSM 为 8-bit 编码（**垂直分辨率仅 1 m**），林冠致密但垂直分层与巨树高差极大。
- **实验配置**：单卡训练（48 GB 显存），所有监督模型均跑 **3 个随机种子**报均值±标准误；采用单类“树” mAP / mIoU 及多类 mAP / 类别加权 **wmAP**（应对长尾分布）评估。
- **核心定量结果对比表（数值已乘 100，3 种子均值）**：

| 模型 | DSM | Quebec Plantations (单类mAP / mIoU / 多类mAP / **wmAP**) | SBL 温带林 (单类mAP / mIoU / 多类mAP / **wmAP**) | BCI 热带林 (单类mAP / mIoU / 多类mAP / **wmAP**) |
| :--- | :---: | :--- | :--- | :--- |
| SAM 自动模式 (100/10 pps) | ✗ | 8.05–10.11 / 34.01–35.06 / – / – | 5.63–6.56 / 21.19–35.70 / – / – | 7.01–8.19 / 28.51–43.13 / – / – |
| SAM + DSM 树顶提示 | ✓ | 11.17 / 50.91 / – / – | 8.24 / 41.90 / – / – | 11.86 / 59.76 / – / – |
| Mask R-CNN (ImageNet预训练) | ✗ | 63.65 / 81.82 / 46.51 / 58.30 | 32.44 / 65.08 / 21.38 / 27.27 | 30.39 / 61.74 / 5.52 / 10.33 |
| Mask R-CNN + DSM (4通道) | ✓ | 64.64 / 81.89 / 48.96 / 60.32 | 32.37 / 64.08 / 20.87 / 26.82 | 31.93 / 63.38 / 6.34 / 10.50 |
| Mask R-CNN + DSM encoder | ✓ | – | – | 32.62 / 63.20 / 8.30 / **11.86** |
| Mask R-CNN + SAM (框提示) | ✓ | 57.83 / 77.65 / 41.13 / 51.33 | 25.94 / 61.19 / 17.73 / 21.36 | – |
| Mask2Former (Swin-L) | ✗ / ✓ | 61.77 / 73.41 / 44.33 / 52.92（+DSM反降至51.72） | – | – |
| **RSPrompter** | ✗ | **66.37** / 82.58 / 52.77 / 62.37 | **33.59** / 64.25 / **24.94** / **29.44** | **35.55** / 60.72 / 8.44 / 11.53 |
| **BalSAM (Ours)** | ✓ | 65.03 / **83.24** / **54.40** / **64.84** | 33.55 / **66.02** / 24.88 / 29.12 | 34.66 / 61.60 / **8.48** / 10.42 |

- **六大颠覆性消融与实证结论**：
  1. **开箱即用 SAM 全面溃败**：即使输入 DSM 树顶点提示，SAM 单类 mAP 仅 8.24–11.86（因灌木与单树多峰产生大量误报）；更令人意外的是，**用训练好的 Mask R-CNN 预测框/掩码去提示零样本 SAM，反而导致性能大幅倒退**（Plantations wmAP 从 60.32 暴跌至 51.33），因 SAM 过度关注冠层细碎阴影与伪影。
  2. **Mask2Former 在林业单木任务不敌 Mask R-CNN**：即便使用 Swin-L 骨干，在 Plantations 上仍明显弱于 Mask R-CNN（wmAP 52.92 vs. 60.32），呼应了既往森林遥感研究结论。
  3. **端到端提示微调（RSPrompter / BalSAM）稳居第一梯队**：在所有 3 个数据集的多类 mAP 上全面超越 Mask R-CNN，且对**长尾稀有树种**优势尤为突出。
  4. **DSM 融合增益强依赖冠层垂直结构**：
     - **北方人工林（树冠独立、可见地面）**：DSM 增益最大最稳（BalSAM wmAP +2.47，Mask R-CNN +2.02）；
     - **温带闭郁林 SBL（冠层顶面平坦密闭）**：单株在 DSM 中几乎无起伏轮廓（仅用 DSM 训练 Mask R-CNN 精度断崖下跌），因此融合 DSM 增益微弱（仅 BalSAM 单类 mIoU 提升至 66.02）；
     - **热带雨林 BCI（林冠密闭但树高悬殊）**：即使 DSM 垂直分辨率粗糙到 1 m，仍能带来明显提升（Mask R-CNN+DSM encoder wmAP 10.33 → 11.86，多类 mAP 5.52 → 8.30）。
  5. **常见长尾与后处理技巧在 SBL/BCI 上无效（极高避坑价值）**：在极度不平衡的 SBL 上，**反频率加权交叉熵、Focal Loss（$\gamma=2$）、物种-属-科层级分类损失**均未能超越标准交叉熵；**类无关 NMS（Class-agnostic NMS）**亦未提升 mAP。
  6. **相似物种生态瓶颈**：黑云杉（*Picea mariana*）与白云杉（*Picea glauca*）在航拍视角极易混淆（野外需看球果形态区分），单纯靠 RGB+DSM 难以攻克。

## 5. 局限性、可借鉴点与研发启发

- **局限性**：
  1. **训练方差较大**：RSPrompter 与 BalSAM 虽然平均分高，但 3 种子标准误高于 Mask R-CNN，训练稳定性有待通过更强数据增强与正则化提升。
  2. **长尾多物种热带林仍远未解决**：BCI 31 科的 wmAP 仅 10–12%，作者坦承热带林全物种单木碳制图现阶段可行性受限，建议工程上先聚焦占碳储量主体的优势大树。
  3. **单数据集独立训练**：尚未探索跨分辨率、多森林类型联合预训练的通用森林基础模型，也未评估极少样本（Few-shot）场景与将 DSM 作为辅助预测任务（而非输入）的效果。
- **工程可借鉴点与研发启发**：
  1. **立即可用的开源基线**：提供完整可复现代码（`https://github.com/melisandeteng/BalSAM`）与 3 大生态区标准评测协议，直接可作为本团队多模态树冠分割研发的强 Baseline。
  2. **免费 SfM-DSM 是无人机 RGB 业务线的“最低垂果实”**：无需加购 LiDAR，在人工林或树高异质性强的混交林中，直接利用 SfM 同源 DSM + 独立轻量 CNN 编码器（不要只做 4 通道硬拼，BCI 表明加 DSM Encoder 增益显著），即可稳定抬升分割与分类精度。
  3. **SAM 落地黄金法则**：严禁直接部署“检测器 + 冻结零样本 SAM 精修掩码”的级联方案（会反向掉点！）；务必采用 **RSPrompter / BalSAM 式的端到端可学习提示 + 解码器特征注入** 范式。

## 6. 关联技术专题卡

- [[范式_SAM与视觉基础模型微调]]
- [[策略_多源跨模态融合机制]]
- [[痛点_跨区域跨传感器泛化与少样本]]
- [[痛点_树冠粘连与下层木遮挡]]
