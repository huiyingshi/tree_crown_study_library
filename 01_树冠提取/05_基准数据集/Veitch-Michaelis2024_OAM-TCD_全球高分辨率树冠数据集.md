---
title: "OAM-TCD: A globally diverse dataset of high-resolution tree cover maps"
authors:
  - "Veitch-Michaelis, Josh"
  - "Cottam, Andrew"
  - "Schweizer, Daniella"
  - "Broadbent, Eben N."
  - "Dao, David"
  - "Zhang, Ce"
  - "Zambrano, Angelica Almeyda"
  - "Max, Simeon"
year: 2024
journal: "NeurIPS 2024 (Track on Datasets and Benchmarks)"
domain: "树冠提取"
sensor: "基准数据集"
platform: "众包全球航拍/无人机 UAV RGB (OpenAerialMap, 统一重采样 10 cm/px, 8-bit GeoTIFF EPSG:3395)"
method_family: "全球多边形实例与语义树冠覆盖基准数据集 + SegFormer/U-Net 语义基线 + Mask R-CNN 实例基线"
scene_type: "全球多生物群系 (城市、农林、恢复地与自然林；覆盖全球 1° 网格抽样，含苏黎世/汤加独立外部评测)"
dataset_scale: "5,072 张 2048×2048 px (约 20,000+ ha, 3.9 GB), 含 >280,000 个人工单树多边形 (tree) + >56,000 个密林树群多边形 (canopy)"
key_metrics: "Holdout 语义分割 SegFormer-MiT-B5 IoU 0.876 / F1 0.902 (5折 IoU 0.887 / F1 0.914); Mask R-CNN-R50 实例 segm mAP50 43.22 (5折 41.79±1.38); 苏黎世 90 km² OOD 对比 LiDAR CHM IoU 0.791 / F1 0.883; 汤加关键点召回 0.64 (含树群 0.94)"
code_url: "https://github.com/Restor-Foundation/tcd"
zotero_item: "zotero://select/library/items/H56NFJPA"
zotero_pdf: "zotero://open-pdf/library/items/XKUR42CK"
concepts:
  - "[[痛点_跨区域跨传感器泛化与少样本]]"
  - "[[痛点_树冠粘连与下层木遮挡]]"
status: "已精读梳理"
rating: 5
---

# OAM-TCD：全球高分辨率（10 cm）树冠多边形与语义覆盖基准数据集 (2024)

> **原文**：OAM-TCD: A globally diverse dataset of high-resolution tree cover maps | [在 Zotero 中查看](zotero://select/library/items/H56NFJPA) | [打开 PDF](zotero://open-pdf/library/items/XKUR42CK)

## 1. 一句话研发定位（TL;DR）
针对全球亚米级树冠提取缺乏 **大范围、地理多样、开放许可且提供多边形实例掩膜** 基准数据集的空白，基于 OpenAerialMap 构建 **OAM-TCD（NeurIPS 2024 Datasets & Benchmarks）**：包含 **5,072 张 `2048×2048`（10 cm/px）** 全球分布 RGB 图块及 **>28 万单树 + >5.6 万树群** 人工复核多边形标签，支持语义/实例双任务训练与任意大图滑动拼接推理；发布 SegFormer-B5（Holdout IoU **0.876** / F1 **0.902**）与 Mask R-CNN-R50（**mAP50 43.22**）开源权重，并在苏黎世（90 $\text{km}^2$）与汤加（325 ha）验证了强跨区泛化能力。

## 2. 核心痛点与动机
- **现有公开数据集高度局限于单一国家/生态区**：绝大多数树冠数据不公开，公开者（如 NeonTreeEvaluation、Detectree2）也主要覆盖美国或局部样地，模型极易受地理分布偏移（distribution shift）影响。
- **1–10 m 卫星分辨率会系统性低估林外散生木（TOF）**：农田、城市与生态恢复区存在大量小尺寸离散单木，必须依赖亚米级（理想为 10 cm）航拍/无人机影像与多边形标签才能精准刻画冠幅与覆盖率。
- **纯 RGB 下强行逐棵拆分极端密闭林冠并不可靠**：在无 LiDAR/高光谱辅助的密集同种林中，人工逐株拆分会产生极大噪声与分歧；如何在保留完整树冠覆盖面积的同时诚实表达密林不可分边界，是全球尺度标注设计的关键难题。

## 3. 采集规格、标注协议、划分方式与基线评测设计
- **采样与数据规格**：
  - 从 OpenAerialMap (OAM) 按 **全球 1° 经纬度网格** 分层抽样以最大化地理与 WWF 14 类生物群系多样性；
  - 统一重采样为 **10 cm/px**、`2048 × 2048 px` GeoTIFF（`EPSG:3395` World Mercator，8-bit JPEG 压缩 RGB），总覆盖超 20,000 ha、压缩体积仅 3.9 GB；大瓦片可方便降采样至 0.8 m (`256 px`) 模拟卫星尺度。
  - **许可隔离**：绝大多数为 CC BY 4.0（约 10% 为 CC BY-NC / CC BY-SA，其中 CC BY-SA 仅保留用于测试集），代码 Apache 2.0 开源。
- **双类别（`tree` + `canopy`）实用主义标注协议与人机协同流程**：
  - 区分两类多边形：① **`tree`**（清晰可辨的独立单木；若相连树群少于 5 棵尽量逐棵标出）；② **`canopy`**（密集交错无法可靠拆分的闭合林冠群组）。两类合并即得高度自洽的二值树冠覆盖语义掩膜。
  - **模型预标注 + 专家复核闭环**：先用少量手标数据训 Mask R-CNN 生成弱标签（对棕榈等形态鲜明树种提速明显），再由专业标注员精修并由生态学背景人员二审反馈；每图成本 \$5–\$10，全库总成本约 **\$25,000**。
- **严格防泄漏划分**：
  - 按 WWF 生物群系分层切出 **10% 独立 Holdout 测试集**，剩余 90% 做 **5 折生物群系分层交叉验证**；**同一原始母正射影像（parent orthomosaic）的所有切片绝不跨划分**，杜绝同图泄漏。
- **基线模型与训练/推理配置**：
  - 全部从 ImageNet/COCO 权重微调，在 `2048×2048` 上随机裁剪 **`1024×1024`（保留 ~102.4 m 地面尺度，不缩放改 GSD）**，施加翻转/旋转/模糊/色彩扰动，单张 RTX 3090 (24GB) 训练（最长约 1 天）：
    - **语义分割**：U-Net (ResNet-34/50) 与 **SegFormer (MiT-B0 至 B5)**；
    - **实例分割**：Detectron2 **Mask R-CNN (ResNet-50)**（100k iters, bs=8, LR=`1e-3`，因单图密集目标多将每图最大预测数调高至 **512**）。作者亦测试了 DETR 系列与 Mask2Former，但在高密度目标下出现收敛差、显存爆炸且未稳定超越 Mask R-CNN。
    - **大图拼接与后处理提示**：外部大图采用滑窗预测与启发式重叠实例合并，并发现**用语义分割图过滤实例预测可有效剔除高置信度树影误检**。

## 4. 数据集、实验设计与关键定量结论
- **内部 5 折交叉验证与 Holdout 测试集结果（表 1 & 正文）**：

| 任务 | 模型 | 5-Fold CV (IoU / Acc / F1 或 mAP50) | Holdout 测试集 |
| :--- | :--- | :---: | :---: |
| 语义分割 | U-Net (ResNet-34) | 0.842 / 0.882 / 0.874 | 0.838 / 0.883 / 0.871 |
| 语义分割 | U-Net (ResNet-50) | 0.856 / 0.872 / 0.885 | 0.849 / 0.881 / 0.880 |
| 语义分割 | SegFormer (MiT-B0) | 0.858 / 0.870 / 0.887 | 0.865 / 0.892 / 0.882 |
| 语义分割 | **SegFormer (MiT-B5)** | **0.887 / 0.905 / 0.914** | **0.876 / 0.890 / 0.902** |
| 实例分割 | **Mask R-CNN (ResNet-50)** | **segm mAP50 41.79 ± 1.38** | **segm mAP50 43.22** |

- **两大独立第三方 OOD 基准评测**：
  1. **瑞士苏黎世市（90 $\text{km}^2$ Swisstopo 2022 年 10 cm 航拍）**：
     - 对比市级 LiDAR CHM，SegFormer-B5 取得 **IoU 0.791 / Accuracy 0.922 / F1 0.883**（甚至在部分路灯误分处比低分 LiDAR 更干净）；
     - 对比约 7.1 万市政单木点清单，Mask R-CNN 仅 `tree` 类召回 **0.36**，计入 `canopy` 树群后升至 **0.73**（全城共检出 19.3 万单木）。
  2. **汤加王国（325 ha WeRobotics Open AI Challenge, 13,402 人工关键点）**：
     - Mask R-CNN 仅 `tree` 类关键点召回 **0.64**，计入 `canopy` 树群后达 **0.94**（漏检主要集中在矮小香蕉植株）。

## 5. 局限性、可借鉴点与研发启发
- **局限性与使用注意**：
  1. **密集林区未做完整单木拆分**：因将粘连密林统一归为 `canopy` 群组类，直接用 OAM-TCD 训练的实例模型在连续闭冠自然林中倾向于输出大块 `canopy` 而非单株轮廓（苏黎世单木类召回仅 0.36，在 [[Duguay2026_SelvaMask_热带林树冠分割]] 中也被定位为“偏城市/稀疏林”基准）。
  2. **地理与生物群系代表性仍有盲区**：受 OAM 众包上传偏好制约，北方针叶林/泰加林、洪泛草原与苔原样本极少；无采集时间控制（混含落叶/常绿），无 DSM/CHM 与实地实测验证，且标注员对 `tree` vs `canopy` 划分存在主观不一致。
  3. **SegFormer 商许可受限**：作者提醒 SegFormer 采用较严格的 NVIDIA 研究许可，商用落地建议替换为架构相近的 **PVT v2** 或 U-Net。
- **可直接复用的工程启发**：
  - **强通用预训练基座数据源**：OAM-TCD 是目前公开规模最大、地理多样性最强的 10 cm 树冠多边形库（>28 万单木），非常适合作为**跨区域单木检测/分割模型（如 SelvaBox、Mask2Former、SAM 微调）的一阶段通用预训练语料**，再微调到具体林区。
  - **保持物理 GSD 的随机大窗裁剪（`1024×1024 @ 10 cm/px`）**：切勿把整幅 `2048` 切片直接 resize 压缩改变物理像素尺度；固定物理 GSD 随机裁剪既保 100 m 级空间上下文又确保跨图尺度一致性。
  - **“语义掩膜过滤实例假阳性”后处理**：用轻量高精度的语义分割头（SegFormer-B0/B2 即可达近天花板精度）反向过滤实例分割输出，可廉价剔除城市/林缘阴影导致的大量高置信误检；同时密集树冠推理务必把检测器 `max_detections_per_image` 从 COCO 默认的 100 调大至 300–512！
- **开源资源**：训练/推理管线 [Restor-Foundation/tcd (GitHub)](https://github.com/Restor-Foundation/tcd) | 数据与权重 [Hugging Face (restor/tcd)](https://huggingface.co/restor/tcd)。
- **关联技术专题卡**：
  - [[痛点_跨区域跨传感器泛化与少样本]]
  - [[痛点_树冠粘连与下层木遮挡]]

## 📝 个人原有阅读笔记（完整保留）
![[Pasted image 20261027111502.png]]- **数据来源与规模**  
    影像来自 OpenAerialMap，包含5,072张2048×2048像素的RGB图块，统一重采样至0.1米/像素，标注超过28万个单树和5.6万个树群。影像保留地理参考，提供多边形、实例及语义分割标签。
    
- **全球采样与数据划分**  
    作者先将全球影像按1度网格分组，再抽取来源影像和图块，以增加地理多样性。数据按生物群系分层，设置独立测试集及五折交叉验证；同一来源正射影像的图块不跨划分，避免信息泄漏。不过，寒带森林、苔原等环境仍代表不足。
    
- **单树与树群两类标注**  
    能明确区分的树标为“tree”；密集相连、难以可靠区分的区域整体标为“canopy”。少于5棵的小树群建议尽量逐棵描绘。因此，数据保留了树冠覆盖信息，但没有完整拆分所有密集森林中的单树。
    
- **模型辅助与人工复核**  
    首先用少量人工数据训练Mask R-CNN生成初始标注，再由专业标注人员修改，多数标注经过具有生态背景的人员复核。总标注成本约2.5万美元。作者承认，不同人员对单树、树群的判断仍存在不一致。
    
- **开放格式与使用范围**  
    数据通过Hugging Face和Zenodo发布，提供COCO格式及相关元数据，并按影像许可分别组织。多边形标签既可用于实例分割，也可合并成二值树冠掩膜，用于覆盖率分析。其突出特点是地理范围广、标签形式灵活，同时保留了树群内部边界不确定的限制。
    一、训练

所有模型从ImageNet或COCO预训练权重微调，使用1024×1024输入和0.1米/像素的固定尺度。先进行五折交叉验证，再用全部训练数据训练发布模型，在保留测试集上评价。语义模型采用AdamW，批量32，交叉验证训练75轮、最终训练50轮；Mask R-CNN训练10万步，批量8，初始学习率0.001，在8万和9万步分别降低十倍。随机种子固定为42，训练使用单张24GB显存RTX3090。

二、数据增强

训练时从2048×2048原图随机裁剪1024×1024区域，使模型反复接触同一影像的不同位置，并保留约102.4米见方的上下文。增强包括水平与垂直翻转、旋转、模糊，以及亮度、色相、饱和度调整，以增加方向、清晰度和光照变化，减少模型对特定场景外观的依赖。输入使用ImageNet统计量归一化，保持0.1米/像素的空间尺度。随机裁剪保留局部像素尺度，不等同于将整张影像缩小；这使不同来源影像在统一地面尺度下参与训练。

三、对比基线

论文分别建立二值语义分割和实例分割基线。语义模型包括采用ResNet-34、ResNet-50骨干的U-Net，以及MiT-B0至B5六种SegFormer，用于预测树冠覆盖区域；实例模型为ResNet-50骨干的Mask R-CNN，通过Detectron2预测单树和树群掩膜。作者也尝试DETR系列、Mask2Former，但未稳定超过Mask R-CNN，并遇到收敛和内存问题。不同模型承担的任务不同，语义分数与实例分数不能直接比较。

四、独立数据集测试

外部实验将训练好的模型用于苏黎世和汤加影像，检验跨地区预测及大图制图能力。苏黎世采用2022年、0.1米分辨率航空影像，以约90平方公里的LiDAR冠层高度数据评价覆盖预测，并用剔除当年新种树后的约7.1万个市政树木位置点评价召回。汤加采用325公顷正射影像，包含四类植物的13402个人工位置点。两地均未标注所有树。大图通过切块预测、结果拼接和重叠实例合并处理，主要展示较优模型的结果。

五、评估指标

语义分割报告像素层面的Accuracy、F1与IoU，用于衡量树冠和背景的分类及覆盖重合程度。实例分割使用COCO API的segm任务，以掩膜IoU进行匹配，重点报告AP50，即IoU阈值为0.50时的平均精度；它不同于AP50:95，也不是正确树木比例。交叉验证报告各折均值及标准差。外部实例评价主要检查已标注位置点是否落入预测单树或树群多边形，统计召回率；由于清单不完整，无法可靠评价全部误检。

六、实验结果分析

SegFormer-B5在保留测试集上取得IoU 0.876、F1 0.902，总体优于U-Net，但继续增大模型收益有限。Mask R-CNN测试AP50为43.22。苏黎世语义预测与LiDAR参考图的IoU为0.791、F1为0.883；单树位置召回为0.36，加入树群后升至0.73。汤加对应召回由0.64升至0.94。结果支持跨地区树冠覆盖与位置识别能力，但高召回部分来自树群覆盖，不能据此认定全部单树边界准确，完整误检率也尚未验证。
    ![[Pasted image 20261027115627.png]]

> [!note]- Zotero 原始笔记与批注
> **笔记**：已读
> - (p.2) `For example in [80] and [11], to label trees in images of dense forest, annotators were provided with additional metadata like Canopy Height Models (CHMs) derived from Airborne Laser Scanning (ALS/LIDAR), hyperspectral imagery and contrast-adjusted RGB imagery.`
> - (p.3) `country- and even continental-scale mapping is feasible at the meter and sub-meter scale [18, 50, 58, 66, 74].`
> - (p.3) `Digital Surface Models (DSMs) are a by-product of photogrammetric processing (orthomosaic generation) and have been explored as a low-cost alternative to LIDAR for forest structure estimation [19, 33, 63],`
> - (p.3) `MillionTrees`
> - (p.4) `we find that (1) a large variety of ML models have been employed for tree detection; (2) most works do not share their data and most only evaluate on a small geographic region. We designed our dataset to address these issues, in particular the absence of a global instance-level tree detection dataset`
> - (p.5) `use a post-processing step to split detections`
> - (p.5) `do label individual instances in dense rainforest`
> - (p.5) `and head using a weighted loss function which penalises contact between segmented regions.`
