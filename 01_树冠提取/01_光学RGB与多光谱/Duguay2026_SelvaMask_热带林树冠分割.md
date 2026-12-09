---
title: "SelvaMask: Segmenting Trees in Tropical Forests and Beyond"
authors:
  - "Duguay, Simon-Olivier"
  - "Baudchon, Hugo"
  - "Laliberté, Etienne"
  - "Muller-Landau, Helene"
  - "Rivas-Torres, Gonzalo"
  - "Ouaknine, Arthur"
year: 2026
journal: "arXiv (Preprint, arXiv:2602.02426)"
domain: "树冠提取"
sensor: "光学RGB与多光谱"
platform: "无人机 UAV RGB (DJI Mavic 3 Enterprise 20MP, 1.3–3.5 cm/px)"
method_family: "检测提示 + 视觉基础模型端到端微调 (SelvaBox → SAM2/SAM3 模块化管线)"
scene_type: "密集热带自然林 (巴拿马/巴西/厄瓜多尔3站点) + 跨生物群系验证 (温带林/城市)"
dataset_scale: "8,861 个人工全冠标注 (约 27 ha 标注区 / 229.8 ha 正射影像; 划分 Train 4,925 / Val 1,767 / Test 2,395 冠)"
key_metrics: "SelvaMask: mAP 24.4 / AP50 46.9 / mRF1 36.3 / RF1_50 63.9 (超 Mask2Former-Swin-L +4.7 mAP, +5.5 mRF1); 外部 Detectree2 mAP 21.6 (+4.3), OAM-TCD mAP 18.5 (+6.2)"
code_url: "https://github.com/hugobaudchon/CanopyRS"
zotero_item: "zotero://select/library/items/87VSSFF2"
zotero_pdf: "zotero://open-pdf/library/items/ZRDN5G68"
concepts:
  - "[[痛点_树冠粘连与下层木遮挡]]"
  - "[[痛点_跨区域跨传感器泛化与少样本]]"
  - "[[范式_SAM与视觉基础模型微调]]"
status: "已精读梳理"
rating: 5
---

# SelvaMask：密集热带林树冠数据集与 VFM 模块化微调基准 (2026)

> **原文**：SelvaMask: Segmenting Trees in Tropical Forests and Beyond | [在 Zotero 中查看](zotero://select/library/items/87VSSFF2) | [打开 PDF](zotero://open-pdf/library/items/ZRDN5G68)

## 1. 一句话研发定位（TL;DR）
针对 **1.3–3.5 cm UAV RGB 密集热带雨林**中冠层严重交错、既往数据集偏重大树且缺乏统一整图评测标准的问题，构建 **8,861 冠全可见冠层标注数据集 SelvaMask**（含多人标注一致性人类上限分析）并提出整图实例指标 **mRF1**；在此基础上验证 **“领域检测提示器（SelvaBox）→ 全参数微调 SAM2/SAM3”** 两阶段模块化管线显著超越 Mask2Former-Swin-L 与 RSPrompter（**24.4 mAP / 36.3 mRF1**），且在多生物群系 OOD 数据上表现最优。

## 2. 核心痛点与动机
- **现有热带林数据集规模小且严重偏向大树**：Detectree2（3.8k 冠, 10 cm）和 BCI50ha（4.7k 冠, 4.5 cm）仅标注部分可见优势大树，忽略林冠中大量密集小树冠，无法反映真实雨林冠层结构。
- **瓦片级指标与业务整图脱节**：传统 tile-level mAP 受切片边缘截断伪影影响；既有整图指标 $\text{RF1}_{75}$ 仅看单一 IoU 阈值，关键点召回又忽略误检与掩膜贴合度。
- **零样本基础模型与固定组件管线天花板低**：原生 SAM 或“DeepForest/冻结检测器 → 冻结 SAM”在密闭交错雨林中表现极差（DeepForest→SAM3 仅 5.3 mAP），但同时微调领域检测器与 SAM 全组件的研究此前为空白。
- **缺乏对任务固有歧义的定量标定**：密集热带林连人类专家都存在显著分歧，若不测算标注者间一致性（IAA），无法区分究竟是“模型失效”还是“真值定义歧义”。

## 3. 算法架构与核心机制（工程拆解）
- **数据采集与防泄漏划分协议**：
  - DJI Mavic 3 Enterprise 在阴天（减少强阴影对比）采集巴拿马 BCI、巴西 ZF2、厄瓜多尔 Tiputini 共 229.8 ha 正射影像（1.3–3.5 cm GSD）。
  - ArcGIS Pro Freehand Autocomplete 沿全部可见树冠外轮廓拓扑无重叠勾绘，经初审+独立复核。按地面真实面积划分为 5 个生态尺度级：**Tiny (0–9 $\text{m}^2$, 52.3%)、Small (9–25 $\text{m}^2$, 24.1%)、Medium (25–49 $\text{m}^2$, 12.1%)、Large (49–100 $\text{m}^2$, 7.3%)、Giant ($>100\text{ m}^2$, 4.2%)**。
  - **严格空间隔离**：先按地理区块划为不重叠的 Train / Val / Test 区，并将区外像素置透明防自相关泄漏；再滑窗切块（Train `3555×3555` 重叠 50%，Val/Test `1777×1777` 重叠 75%）。
- **核心架构：`Detection-Prompter → SAM` 模块化两阶段管线**：
  1. **阶段一（领域检测提示器）**：对比 DeepForest、COCO 预训练 DINO-Swin-L 与热带预训练 **SelvaBox（DINO-Swin-L）**。先将 SelvaMask 实例掩膜转为外接框微调检测器，使每个瓦片输出最多 300 个高质量框提示。
  2. **阶段二（全参数端到端微调 SAM2 / SAM3）**：
     - **推理一致的训练提示策略**：微调 SAM 时**直接喂入检测器预测框**（而非 GT 框），消除训练-推理框分布失配；每个框强制输出 1 个冠层掩膜，实例得分取检测与分割联合置信度。
     - **全组件联合更新**：同步微调 Image Encoder、Prompt Encoder 与 Mask Decoder（消融证明局部冻结均次于全微调）。
     - **损失函数**：$L = L_{\text{dice}} + L_{\text{iou}}$，**刻意关闭标准 Focal Loss（$\lambda_{\text{focal}} = 0$）**，验证集表明 Focal Loss 在密集冠层上反而损害性能。
- **评估协议创新（整图 mRF1 + 尺度分层）**：
  - 在 Val 集上先寻优 NMS 与置信度阈值，再将瓦片预测拼接去重至整幅正射影像，在 10 个 IoU 阈值 $T=\{0.50, 0.55, \dots, 0.95\}$ 上平均 F1 得到 **mRF1**，并按 Tiny→Giant 五级面积分别评估。

## 4. 数据集、实验设计与关键定量结论
- **SelvaMask 内部核心基准对比（NVIDIA H100，表 3）**：

| 范式 | 模型（❄️冻结 / 🔥SelvaMask微调） | OOD | mAP | AP50 | AP75 | mAR | mRF1 | RF1_50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 端到端 | Detectree2 (flexi) ❄️ | ✓ | 7.8 | 18.9 | 5.2 | 12.3 | 15.7 | 33.8 |
| 端到端 | Mask R-CNN (ResNet-50) 🔥 | ✗ | 11.1 | 28.7 | 6.6 | 21.6 | 17.8 | 38.0 |
| 端到端 | RSPrompter (SAM-huge) 🔥 | ✗ | 16.3 | 35.1 | 13.9 | 21.3 | 26.5 | 50.0 |
| 端到端 | Mask2Former (Swin-L) 🔥 | ✗ | 19.7 | 42.4 | 16.2 | 26.5 | 30.8 | 57.3 |
| 模块化 | DeepForest ❄️ → SAM3 ❄️ | ✓ | 5.3 | 12.6 | 3.7 | 7.3 | 12.6 | 28.5 |
| 模块化 | SelvaBox ❄️ → SAM3 ❄️ | ✓ | 17.2 | 34.4 | 15.4 | 31.7 | 30.2 | 57.3 |
| 模块化 | SelvaBox 🔥 → SAM3 ❄️ | ✗ | 22.0 | 45.9 | 18.5 | 36.5 | 32.8 | 62.0 |
| 模块化 | SelvaBox 🔥 → SAM2 🔥 | ✗ | 23.6 | **48.3** | 21.1 | 37.1 | 35.3 | 63.5 |
| 模块化 | **SelvaBox 🔥 → SAM3 🔥** | ✗ | **24.4** | 46.9 | **22.5** | **38.7** | **36.3** | **63.9** |

- **关键消融与泛化结论**：
  1. **提示器质量决定下限，SAM 全微调突破上限**：固定 SAM3 时，换用高质量领域检测器（DeepForest→SelvaBox）让 mAP 暴涨 3 倍（5.3→17.2）；微调检测器再提至 22.0；进一步全微调 SAM3 达 **24.4 mAP / 36.3 mRF1**。
  2. **跨生物群系外部评测（5 大公开数据集）**：双微调 SelvaBox→SAM3 在热带 **Detectree2** 达 **21.6 mAP / 26.0 mRF1**（反超域内 Detectree2 的 17.3 / 21.9），在城市 **OAM-TCD** 达 **18.5 mAP**（vs Detectree2 12.3），在温带 **QuebecTrees** 达 **27.6 mAP / 39.8 mRF1**；但在温带 **BAMForest** 上冻结版（23.0 mAP）略优于热带微调版（22.8 mAP），表明热带密冠特化微调对温带冠型存在轻微负迁移。
  3. **尺度分层剖析不完整真值陷阱**：在仅标大树的 BCI50ha 上，全冠模型预测出的小树被误算为 FP 导致全局 mRF1 偏低（31.7 vs Detectree2 36.6），但按尺寸分层后在大/巨树上大胜（Giant mRF1 **61.1** vs 41.5；全局 mAP **37.5** vs 29.3）。
  4. **留一站点空间交叉验证（Mask2Former-Swin-L）**：零样本泛化至巴拿马保持 94% 全监督水平（17.4 vs 18.6 mAP），而厄瓜多尔站点林分结构最独特，留出后跌至 16.8（vs 22.8 mAP）。
  5. **多人标注一致性（IAA，~500 冠子集）**：3 位专家（A/B/C）在 Giant 冠 mRF1 仅 **58.1–72.8**，Tiny 冠低至 **12.7–20.1**；SelvaBox🔥→SAM3🔥 已达到甚至超过部分专家间一致率（以 A 为参考时 Tiny 19.1 / Medium 55.2 / Large 58.1 / Giant 72.0），触及“人类共识天花板”。

## 5. 局限性、可借鉴点与研发启发
- **局限性与失效场景**：
  1. **两阶段级联召回瓶颈**：检测器漏检的小树/林下树无法被 SAM 挽回，且检测与分割无法端到端联合回传梯度协同优化。
  2. **地理覆盖仍偏新热带**：仅涵盖美洲 3 个新热带站点，尚未覆盖非洲、东南亚与澳大拉西亚热带林；同时算力需求较高（H100 训练 6 小时至 3 天）。
  3. **极小冠视觉歧义触及人类上限**：仅靠 RGB 难以继续突破 Tiny/Small 冠的人类判读瓶颈，需借助多专家共识标注或引入 CHM/高光谱等辅助模态破局。
- **可直接复用的工程启发**：
  - **立刻引入“强领域检测器 + 预测框微调 SAM”两阶段路线**：如果当前研发仅停留在端到端模型（Mask R-CNN / Mask2Former / YOLO-Seg），强烈建议增设“微调检测器（DINO/YOLO）→ 用预测框全微调 SAM2/SAM3（关掉 Focal Loss，用 Dice+IoU）”对照实验。
  - **直接复用其评测与划分规范**：采用 **区域地理隔离 + 区外像素掩膜 + 整图拼接 NMS 后的 mRF1 + 真实地面面积五分桶（Tiny→Giant）**，避免被不完整标注数据集或瓦片边界伪影误导。
  - **多源融合延伸方向**：在 SelvaBox→SAM 输出的候选实例基础上，叠加高光谱光谱纯度或 CHM 高度起伏做粘连冠二次劈分/后处理，有望突破纯 RGB 的人类判读上限。
- **开源资源**：代码集成于 CanopyRS（[GitHub](https://github.com/hugobaudchon/CanopyRS)），数据集发布于 [Hugging Face](https://huggingface.co/datasets/CanopyRS/SelvaMask)。
- **关联技术专题卡**：
  - [[痛点_树冠粘连与下层木遮挡]]
  - [[痛点_跨区域跨传感器泛化与少样本]]
  - [[范式_SAM与视觉基础模型微调]]

## 📝 个人原有阅读笔记（完整保留）
参考性非常强的一篇文章。
（1）对于树冠的精度给出两种不同的模式，raster会给出更高的精度，树冠尺度分类需要核查，需要按照地面尺度分类，这一点我们的数据也需要测试一下。
（2）树冠标注过程的质量检测更严格，图块划分更加标准，需要参考。
（3）分割模型用了微调的SelvaBox+SAM3，方法倒是没什么新奇的，测试非常丰富，测试了end2end和两阶段，参考一下测试两阶段，现在我们的方法只有end2end的方法测试
（4）用了留一验证，和跨数据验证，参考
（5）或许在现有结果基础上，能否再结合高光谱信息进行后处理？


一、贡献

论文围绕密集热带森林中树冠交错、小树漏检和边界模糊的问题，提出SelvaMask数据集与统一评估基准。其贡献包括：在三个新热带森林站点人工描绘可见树冠，补充以往偏重大树或标注稀疏的数据；构建“领域检测器提供框提示、SAM生成树冠掩膜”的模块化流程，并验证检测器与分割模型分别微调的作用；将整图RF1扩展到实例分割，在十个IoU阈值下求平均形成mRF1，同时按树冠尺寸评价性能，减少仅依赖小图指标的局限；通过跨站点和外部数据集测试分析泛化，并以多标注者一致性衡量人工边界的不确定性。创新重点在数据、模型适配和评估体系。实验表明，可靠提示与领域微调能够改善密集树冠分割，但小树冠和模糊边界仍是难点。

二、数据

SelvaMask使用巴拿马BCI、巴西ZF2和厄瓜多尔Tiputini三个站点的无人机RGB正射影像，原始地面分辨率约为1.3—3.5厘米。正文报告8861个人工树冠轮廓，实际参与训练、验证、测试的标注区域约27公顷。标注采用ArcGIS Pro，沿可见树冠边界描绘，通过复核控制遗漏和多边形重叠；阴影、深层林下及模糊难判区域不纳入标注。面积小于25平方米的Tiny和Small树冠合计占76.4%，体现密集小实例的挑战。数据先按地理区域划分，再分别切块：训练窗口3555×3555、重叠50%，验证和测试窗口1777×1777、重叠75%，不同划分之间不共享树冠。与提供矩形框的SelvaBox相比，该数据提供精细轮廓，可用于监督与评价实例分割。

三、方法

论文比较直接实例分割与检测—分割组合两条路线。前者包括Mask R-CNN、Mask2Former、RSPrompter，并以预训练Detectree2作为迁移基线；后者使用DeepForest、DINO或SelvaBox检测器预测树冠框，再将每个框输入SAM2或SAM3，输出一个树冠掩膜。训练时，先把人工轮廓转换为外接矩形微调检测器，再使用检测器预测框微调SAM，同时更新图像编码器、提示编码器和掩膜解码器，使训练提示接近实际推理条件。损失由Dice与IoU质量预测回归构成，Focal项被关闭。评估同时采用小图COCO指标和整图mRF1，后者在汇总并去重预测后，平均IoU阈值0.50至0.95下的F1；另按五种树冠面积等级分析，并进行整站点留出测试。

四、实验分析

完整微调的SelvaBox→SAM3取得24.4 mAP、36.3 mRF1，比最强端到端基线Mask2Former-Swin-L分别提高4.7和5.5个百分点。固定SAM3时，微调检测器使mAP由17.2升至22.0，再微调SAM3升至24.4，说明提示质量与分割适配均有贡献。外部Detectree2数据上的成绩提高至21.6 mAP、26.0 mRF1，但热带微调未进一步改善BAMForest，跨域收益并不一致。BCI50ha中部分小树未标注，正确预测也可能被计为误检，需结合尺寸分组解释分数。留站点测试中，厄瓜多尔下降较大，体现地域差异；专家对小树冠的一致性也明显较低。模型虽接近部分样本的人工一致性水平，仍受检测漏检、边界歧义和仅覆盖三个站点的限制。

> [!note]- Zotero 原始笔记与批注
> **笔记**：已读
> - (p.2) `OAM-TCD (Veitch-Michaelis et al., 2024)`
> - (p.3) `detection prompter from RGB imagery and VFM components`
> - (p.4) `1.3-3.5 cm per pixel, covering a total of 229.8 hectares`
> - (p.4) `we group crowns into five size classes: Tiny (0–9m2), Small (9–25m2), Medium (25–49m2), Large (49–100m2), and Giant (> 100m2).`
> - (p.4) `52.3% Tiny, 24.1% Small, 12.1% Medium, 7.3% Large, and 4.2% Giant (Fig. 2). By contrast, current tropical datasets (Tab. 1) are biased toward large trees, with smaller trees ignored or overlooked during labelling (Appendix A.3, Fig. 4).`
> - (p.4) `ensuring strict spatial isolation between splits following the SelvaBox protocol (Baudchon et al., 2026)`
> - (p.4) `validation and test use 1777 × 1777 pixels with 75% overlap`
> - (p.4) `Inter-annotator agreement`
