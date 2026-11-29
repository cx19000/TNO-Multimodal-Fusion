# TNO 双模态图像融合

本项目实现了可见光（VIS）与长波红外（LWIR）图像的像素级融合，并对比了单传感器输入、简单融合与可靠性加权多尺度融合在干净图像、噪声、空间错位、遮挡、模态缺失以及序列帧偏移等条件下的表现。

## 任务与方法

程序输入为配对的 VIS/LWIR 灰度图，输出为单张融合图像。仓库内实现了以下对比方案与消融变体：
- **单传感器基线**：VIS、IR
- **简单融合基线**：`Mean`（直接平均）、`Pyramid`（基于高斯金字塔的简单细节选择）
- **本文方法（`Proposed`）**：基于多尺度分解与可靠性加权的传统融合方法，无需训练参数。方法将图像拆分为基础层与细节层：基础层采用两路等权平均，细节层则根据局部能量与噪声估计动态加权。
- **消融实验**：`NoReliability`（去除可靠性加权）、`SingleScale`（单尺度版本）

可视化结果中的权重图，反映的是 `Proposed` 方法中 VIS 细节层在三个尺度上的相对权重分布。

## 环境与快速演示

以下命令均在仓库根目录的 Windows PowerShell 中执行（建议使用 Python 3.12）。快速演示仅依赖仓库自带的 `data/jeep_in_smoke/` 图像对，无需下载完整 TNO 数据集：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py --data-dir data --scene jeep_in_smoke --out demo_output
```

运行后会在 `demo_output/` 下生成对比图 `jeep_in_smoke_demo.png`（依次展示 VIS、IR、Mean、Pyramid、Proposed 的结果）以及对应的 JSON 运行信息。注意 `--out` 需指向不存在或为空的目录，请勿直接写入 `results/`。

如果仓库内自带的 6 张示例图像缺失，可运行 `python download_data.py` 重新获取（下载链接与 SHA-256 校验信息记录在 `provenance.json` 中）。

## 数据集准备

仓库自带了 3 组配对图像用于开箱演示和基础实验；若要运行扩展静态配对及 FEL/DHV 序列测试，需自行下载完整的 `TNO_Image_Fusion_Dataset.zip`。

请从 [TNO 数据集页面](https://figshare.com/articles/dataset/TNO_Image_Fusion_Dataset/1008029) 或 [DOI](https://doi.org/10.6084/m9.figshare.1008029) 下载归档并保存在仓库外部（请勿将完整压缩包提交到代码仓库）。

本实验使用的归档校验信息如下：
- **SHA-256**：`7aa2ae534a36d71698a0c88f2cce17fc4b595521959fa4bf053469d817f32190`
- **MD5**：`1ab9ce3b84dd3e5894630c13abd20953`
- **文件大小**：`122712465` 字节

在 Windows PowerShell 中可通过以下命令校验本地文件（请按实际路径修改 `$zip`）：

```powershell
$zip = 'D:\datasets\TNO_Image_Fusion_Dataset.zip'
Get-FileHash -LiteralPath $zip -Algorithm SHA256
(Get-Item -LiteralPath $zip).Length
```

如果本地压缩包的哈希值不一致，实验脚本仍可正常执行，但数值结果可能与仓库内的参考数据略有差异。

## 实验复现

以下命令均从仓库根目录执行。为避免覆盖已有结果，所有 `--out` 参数请指定新的空目录。

**1. 基础实验**（3 个场景、7 种方法、8 类条件；其中两种噪声各含 3 个随机种子，共 252 条记录）：

```powershell
$py = '.\.venv\Scripts\python.exe'
$zip = 'D:\datasets\TNO_Image_Fusion_Dataset.zip'
& $py run_experiment.py --data data --out results_reproduced
```

**2. 双方向静态高斯噪声评测**（VIS、LWIR 分别单路受损）：

```powershell
& $py experiments/robustness_symmetric.py --index data/dataset_index_pairid.csv --archive $zip --out results_reproduced/symmetric_noise
```

**3. 序列帧索引偏移测试**（分 FEL 与 DHV 两批运行）：

```powershell
& $py experiments/temporal_misalignment.py --index data/dataset_index_pairid.csv --archive $zip --sequences Duine_sequence Nato_camp_sequence Tree_sequence --out results_reproduced/temporal_fel
& $py experiments/temporal_misalignment.py --index data/dataset_index_pairid.csv --archive $zip --sequences Fire_sequence_part_1 Fire_sequence_part_2 Fire_sequence_part_3 --out results_reproduced/temporal_dhv
```

**4. CPU 效率测试与结果可视化**：

```powershell
& $py experiments/benchmark.py --index data/dataset_index_pairid.csv --archive $zip --out results_reproduced/efficiency
& $py experiments/visualize_stage5.py --index data/dataset_index_pairid.csv --archive $zip --noise-csv results/robustness_symmetric_corrected/robustness_symmetric.csv --efficiency-csv results/stage4_efficiency_v1/efficiency.csv --out results_reproduced/visualization
```

> 注：`results/` 中还附带了部分预先整理好的汇总表（如三随机种子噪声均值、场景簇对照和序列汇总）。由于部分早期汇总脚本未纳入当前仓库，这些汇总表暂无法通过单条命令从零重新生成。

## 结果概览

- **基础实验**：涵盖 3 个场景、7 种方法、252 条运行记录（56 组汇总），测试条件包括噪声、空间像素位移、遮挡和模态缺失。
- **双方向静态噪声**：包含 50 个有效图像配对、3,600 条明细与 1,200 条三随机种子汇总（由 3,168 条已有记录与 6 个 APC 多视角配对的 432 条补跑记录组成）。其中 44 个扩展图像对按场景归并为 43 个场景簇，避免重复视角被重复计数；这些扩展配对涵盖不同分辨率与灰度化方式，主要用作多分辨率压力测试。
- **序列帧偏移**：包含 6 组序列、5,544 条明细和 252 条汇总。偏移量定义为 `IR 帧号 − VIS 帧号`（按帧索引计算，其中包含场景自身的运动变化）。
- **效率测试**：基于 5 对 `640×480` 输入、4 种融合方法，共进行 2,000 次 CPU 函数级计时；等效 FPS 按 `1000 / 单图中位延迟(ms)` 估算。
- **可视化**：提供单场景权重诊断图、扩展噪声曲线以及质量—延迟散点图。

## 评估指标与结果说明

由于像素级图像融合没有标准真值（Ground Truth），本实验采用 `Ssrc`、`Eedge`、`Sstable` 和信息熵来衡量图像的结构保真度与边缘保留情况（反映融合图像本身的视觉与结构质量，而非下游目标检测准确率）。需要注意的是，`Ssrc` 以两路干净源图为参照，在指标特性上会天然偏向只保留单一源图的策略。

实验结果反映出以下特点：
- 在中等噪声条件下，`Proposed` 的表现优于 `Mean` 和 `NoReliability`；但在极强噪声下，其指标可能低于未受损的另一路单传感器图像。
- 在序列帧偏移测试中，`Proposed` 仅在部分序列上占优，且计算耗时明显高于 `Mean`。
- 基础实验中的 `shift4` / `shift8` 模拟的是同一帧内的水平像素错位（空间偏移），而序列实验测试的是帧索引错位（时间偏移），两者对应不同的退化场景。

## 目录结构

```text
README.md
requirements.txt
download_data.py
provenance.json
run_experiment.py
demo.py
data/                         3 组基础图像及配对/序列索引
experiments/                  双向噪声、帧偏移、效率与可视化脚本
results/                      基础实验与四项扩展实验的参考结果
```

`results/` 中的 PNG 文件为图像与曲线可视化结果，CSV 保存逐条件明细与汇总数据，JSON 记录运行参数、归档哈希和校验信息。

## 引用

Toet, A. *TNO Image Fusion Dataset*. figshare. [https://doi.org/10.6084/m9.figshare.1008029](https://doi.org/10.6084/m9.figshare.1008029).

数据版权及使用条款请以数据集页面说明为准。