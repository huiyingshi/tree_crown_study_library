---
title: "FM-SAM: individual tree crown delineation and classification based on Segmentation Anything Model (SAM) and YOLOv10 in UAV imagery for forest monitoring"
authors:
  - "Que, Haohua"
  - "Gao, Haojia"
  - "Shan, Weihao"
  - "Liu, Mingkai"
  - "An, Jianshuo"
  - "Deng, Fei"
  - "Feng, Shuo"
  - "Yang, Xinghua"
  - "Mu, Lei"
year: 2026
journal: "Computers and Electronics in Agriculture"
domain: "树冠提取"
sensor: "光学RGB与多光谱"
platform: "无人机 UAV RGB (DJI Phantom 4 RTK 20MP, 航高 80 m)"
method_family: "SAM半监督标注数据引擎 + YOLOv10-X 检测提示 SAM 联合分割与树种分类"
scene_type: "平坦人工混交林 (北京昌平南口镇 1.37 km², 油松/银杏/国槐/黑杨 4 树种)"
dataset_scale: "MixedForestDataset: 264 张 3601×2134 切片，共 18,030 个人工精修树冠标签 (80% 训练 / 20% 验证)"
key_metrics: "4 树种像素分割 F1 90.60%–94.19%, UA 89.38%–95.54%, PA 89.90%–95.83%; 单木计数相对误差 0.9%–12.8%; RTX 4090 端到端推理 ~165 ms/图"
code_url: "未提及"
zotero_item: "zotero://select/library/items/5XBNHY7C"
zotero_pdf: "zotero://open-pdf/library/items/USUWNZ5Q"
concepts:
  - "[[范式_SAM与视觉基础模型微调]]"
  - "[[策略_多任务协同分割与属性反演]]"
status: "已精读梳理"
rating: 2
---

# FM-SAM：YOLOv10 提示 SAM 的 UAV 树冠分割与树种分类 (2026)

> **原文**：FM-SAM: individual tree crown delineation and classification based on Segmentation Anything Model (SAM) and YOLOv10 in UAV imagery for forest monitoring | [在 Zotero 中查看](zotero://select/library/items/5XBNHY7C) | [打开 PDF](zotero://open-pdf/library/items/USUWNZ5Q)

## 1. 一句话研发定位（TL;DR）
面向 **低成本 UAV RGB 平原人工混交林**的树冠精细分割、树种识别与计数需求，提出 **FM-SAM 框架**：前端以 **SAM 半监督数据引擎** 辅助人工低成本构建 1.8 万冠标注数据集，推理端以 **YOLOv10-X 实时检测输出带树种标签的框提示驱动微调 SAM（ViT-H）**，辅以形态学闭运算与轮廓矩提取质心；在自建北京昌平 4 树种数据集上取得 **90.6%–94.2% F1** 与 **~165 ms/图** 推理速度。

## 2. 核心痛点与动机
- **LiDAR/高光谱成本高**：大范围林分监测在低预算条件下难以普及 LiDAR 或高光谱载荷，需要充分发挥普通 RGB 无人机潜力。
- **全监督单木标注成本极高**：传统 Mask R-CNN、YOLO-Seg 等全监督模型需要手工逐棵勾画大量像素级多边形掩膜，人工耗时大。
- **原生 SAM 无语义与自主定位能力**：SAM 具备强大的边界分割泛化力，但无法自动识别“哪里是树冠”以及“属于何种树种”，需要高效目标检测器提供精准 ROI 提示。

## 3. 算法架构与核心机制（工程拆解）
- **组件一：SAM 半监督标注数据引擎（离线造数）**
  - 先用原始预训练 SAM（结合点提示或 Everything 模式）对未标注 UAV 正射切片生成粗掩膜；标注员通过增删点击快速修补掩膜，无需从零手绘多边形。
  - 利用精修掩膜计算最小外接矩形并归一化为 YOLO 格式 `(x_center, y_center, w, h, class_id)` 供检测器训练，同时用 IoU 损失 $L_{\text{seg}} = 1 - \frac{M \cap \hat{M}}{M \cup \hat{M}}$ 迭代微调 SAM。
- **组件二：YOLOv10-X → SAM 级联推理与后处理**
  1. **检测与分类（YOLOv10-X）**：输入 `640 × 640 × 3`，经 CSPDarknet + SCDown + C2fCIB + SPPF + PSA 提取特征，采用 **双标签分配（One-to-many + One-to-one 头）** 实现无 NMS 端到端检测，输出带树种类别 $C_i$ 的检测框 $B_i$（上限 `300 × 6`）。
  2. **掩膜分割（SAM ViT-H）**：以 YOLOv10 检测框 $B_i$ 作为自动框提示输入微调后的 SAM，直接输出精细冠层掩膜 $M_i$ 并继承检测器的树种标签。
  3. **后处理与质心计数**：对输出掩膜施加 `3 × 3` 方形核**形态学闭运算（先膨胀后腐蚀）**平滑边缘、填补小孔洞；再利用二值边界扫描与零阶/一阶图像矩 $(M_{10}/M_{00}, M_{01}/M_{00})$ 提取每冠质心用于株数统计。

## 4. 数据集、实验设计与关键定量结论
- **MixedForestDataset 数据集**：北京昌平南口镇 1.37 $\text{km}^2$ 平原人工林（高程约 43 m，起伏 $<3\text{ m}$），DJI Phantom 4 RTK（80 m 航高，80% 重叠率，3,929 张原图经 DJI Terra 拼接）切分为 264 张 `3601 × 2134` 子图，按 80% / 20% 划分训练与验证集。实测 + 目视解译核对共标注 **18,030 株**（油松 6,225、银杏 5,587、国槐 4,040、黑杨 2,178）。
- **4 树种分割与分类结果（表 2 & 表 3，像素级统计）**：

| 树种 | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | UA (%) | PA (%) | 计数相对误差 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Pinus tabulaeformis*（油松） | 95.53 | 92.88 | 95.54 | **94.19** | 95.54 | 92.88 | 5.1% (实926/预973) |
| *Ginkgo biloba*（银杏） | 91.31 | 89.91 | 91.31 | 90.60 | 91.31 | 89.90 | **0.9%** (实584/预579) |
| *Sophora japonica*（国槐） | 89.83 | **95.83** | 91.83 | 92.73 | 89.83 | **95.83** | 12.8% (实742/预837) |
| *Populus nigra*（黑杨） | 89.38 | 92.92 | 89.38 | 91.11 | 89.38 | 92.92 | 2.7% (实527/预541) |
| Background | 93.00 | 90.69 | 93.00 | 91.83 | 93.01 | 90.69 | — |

- **计算开销**：RTX 4090 (24GB) 上端到端平均推理耗时 **~165 ms/图**；其中 YOLOv10-X 轻量高效，瓶颈主要集中在 **>630M 参数的 SAM ViT-H 编码器**。

## 5. 局限性、可借鉴点与研发启发
- **局限性与论文严谨度警示（研发审读必看）**：
  1. **场景偏简单且验证划分存在空间泄漏风险**：研究区为地形起伏 $<3\text{ m}$ 的平原人工林，冠层间隔较规则，且 264 张切片仅做常规 80/20 划分、未做跨区域或留一地块 OOD 验证，高分数难以直接外推至山地/热带密林。
  2. **评估指标为像素级而非严格实例 mAP**：Table 2/3 主要基于像素混淆矩阵（UA/PA/Pixel F1），未给出 COCO 实例级 mAP50/mAP50:95，难以衡量粘连树冠的个体分离精度（国槐计数误差已达 12.8%）。
  3. **原文存在明显植物学与公式笔误**：正文多次误将银杏（*Ginkgo biloba*）和国槐（*Sophora japonica*，阔叶豆科）归为“coniferous species（针叶树）”，且公式 (22) 的 PA 分子分母印刷完全一致、表 3 背景 UA 误印为 `9301`，阅读与引用需保持审慎。
  4. **ViT-H 部署重**：630M 参数的 SAM ViT-H 成为推理瓶颈，实际工程中应替换为 SAM2-Tiny/Small 或 MobileSAM/FastSAM。
- **可直接复用的工程启发**：
  - **“SAM 数据引擎 → 导出框训检测器 → 框提示 SAM 推理”的低成本冷启动闭环**：非常适合私有林区从零建库——先用 SAM 交互式半自动出掩膜降本提效，再批量转成检测框训练轻量检测器（如 YOLOv10/v11）。
  - **检测即分类、分割只管边界的职责解耦**：在多树种场景中，让检测器承担树种分类+框定位，让 SAM 专注单实例掩膜勾勒，相比端到端多类实例分割更易收敛。
- **关联技术专题卡**：
  - [[范式_SAM与视觉基础模型微调]]
  - [[策略_多任务协同分割与属性反演]]
