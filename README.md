<div align="center">

# 🩺 MedSeg-CHAOS

**多模态腹部器官分割项目**  
*Multi-modal Abdominal Organ Segmentation with PyTorch*

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

</div>

---

## 📖 项目简介 / Introduction

这是一个基于 PyTorch 的 CHAOS 腹部器官分割项目。项目将官方 CHAOS 数据整理为按患者聚合的 NPZ 缓存，支持 T1-DUAL（InPhase / OutPhase）与 T2-SPIR 三模态输入，并提供数据处理、训练、测试和可视化脚本。

*This is a PyTorch project for abdominal organ segmentation on the CHAOS dataset. The dataset is organized into a per-patient NPZ cache, supporting multi-modal MRI inputs (T1-DUAL In/Out Phase + T2-SPIR) together with training, evaluation, and visualization.*

---

## 🖼️ 可视化示例 / Visualization Examples

运行 `python DataLoader.py --visualize` 会将示例图输出到 `Visualization/`，包含各模态图像、GT Mask 与叠加效果。

*Run `python DataLoader.py --visualize` to save example PNGs into `Visualization/`, showing each modality, the GT mask, and the overlay.*

| MR 多模态 / MR Multi-modal | CT 肝脏 / CT Liver |
| :---: | :---: |
| ![MR TrainSets Patient1](Visualization/TrainSets/MR/Patient1.png) | ![CT TrainSets Patient1](Visualization/TrainSets/CT/Patient1.png) |
| ![MR TestSets Patient4](Visualization/TestSets/MR/Patient4.png) | ![CT TestSets Patient3](Visualization/TestSets/CT/Patient3.png) |

> MR 面板从左到右：T1 InPhase、T1 OutPhase、T2-SPIR、GT Mask、GT Overlay。  
> *MR panels (left to right): T1 InPhase, T1 OutPhase, T2-SPIR, GT Mask, GT Overlay.*

---

## ✨ 主要特性 / Features

- 🧬 **多模态输入**：T1-InPhase、T1-OutPhase、T2-SPIR 三通道输入。  
  *Multi-modal input: T1-InPhase, T1-OutPhase and T2-SPIR.*
- ⚡ **读取加速**：先转换为按患者聚合的 NPZ，共 80 个 npz 文件（TrainSets + TestSets，CT + MR）。  
  *Fast I/O: converted into one NPZ per patient/modality (80 files total).*
- 📐 **层面匹配**：T1 与 T2 按 DICOM 物理 z 坐标匹配最近层面。  
  *Slice matching: T1 and T2 slices are paired by the nearest physical z position.*
- 🎨 **可视化**：自动生成代表性切片的多面板可视化 PNG。  
  *Visualization: generates multi-panel PNGs for representative slices.*
- 🧠 **多种网络**：内置 SwinUNet、UNet、TransUNet、DLKUNet。  
  *Multiple backbones available: SwinUNet, UNet, TransUNet, DLKUNet.*

---

## 📁 项目结构 / Project Structure

```text
MedSeg-CHAOS/
├── DataLoader.py          # 数据集读取、增强与可视化 / dataset, transforms, visualization
├── DICOM2NPZ.py           # 原始 DICOM+PNG -> NPZ 缓存 / raw DICOM+PNG to NPZ
├── Train.py               # 训练入口 / training entry
├── Test.py                # 测试入口 / evaluation entry
├── Test.sh                # 批量测试脚本 / batch test script
├── Networks/              # 网络结构 / model architectures
│   ├── SwinUNet.py
│   ├── Transunet.py
│   ├── UNet.py
│   └── DLKUNet_S.py
├── Utils/
│   └── LossFunction.py    # 损失函数 / losses
├── Visualization/         # 可视化输出 / generated visualization PNGs
├── Datasets/
│   ├── Chaos/
│   │   ├── TrainSets.zip  # Git LFS 训练集 NPZ 压缩包 / training NPZ archive
│   │   └── TestSets.zip   # Git LFS 测试集 NPZ 压缩包 / test NPZ archive
│   └── Synapse/           # 其他数据 / other data
├── Environments.yml       # Conda 环境（torch-env）/ conda environment
├── Requirements.txt       # pip 依赖 / pip dependencies
├── LICENSE
└── README.md
```

---

## 🗂️ 数据集 / Dataset

### 目录结构 / Directory layout

仓库通过 Git LFS 携带两个数据压缩包，首次运行 `DataLoader.py` 时会自动解压（各约需 5 GB 解压后空间）：

*The repository ships two archives via Git LFS; `DataLoader.py` extracts them automatically on first run (≈5 GB extracted).*

```text
Datasets/Chaos/
├── TrainSets.zip      # 自动解压为 TrainSets/ / auto-extracted to TrainSets/
└── TestSets.zip       # 自动解压为 TestSets/ / auto-extracted to TestSets/

# 解压后 / after extraction
Datasets/Chaos/
├── TrainSets/
│   ├── CT/Patient1.npz ... Patient30.npz     # 20 位患者 / 20 patients
│   └── MR/Patient1.npz ... Patient39.npz     # 20 位患者 / 20 patients
└── TestSets/                                  # 官方无 GT / no official GT
    ├── CT/Patient3.npz ... Patient40.npz     # 20 位患者 / 20 patients
    └── MR/Patient4.npz ... Patient40.npz     # 20 位患者 / 20 patients
```

### NPZ 文件内容 / NPZ contents

**CT / `PatientX.npz`**

| 键 / Key | 形状 / Shape | 说明 / Description |
| --- | --- | --- |
| `img` | `(D, 512, 512)` int16/int32 | 原始 CT HU 值 / raw CT HU values |
| `lab` | `(D, 512, 512)` uint8 | `0` 背景, `1` 肝脏；仅 TrainSets 有 / only in TrainSets |
| `slices` | `(D,)` int32 | 原始切片编号 / original slice indices |
| `z` | `(D,)` float32 | 物理 z 坐标 / physical z positions |

**MR / `PatientX.npz`**

| 键 / Key | 形状 / Shape | 说明 / Description |
| --- | --- | --- |
| `t1_inphase` | `(D1, H, W)` uint16 | T1 InPhase 图像 / T1 InPhase image |
| `t1_outphase` | `(D1, H, W)` uint16 | T1 OutPhase 图像 / T1 OutPhase image |
| `t1_label` | `(D1, H, W)` uint8 | 类别 0–4；仅 TrainSets 有 / classes 0–4, TrainSets only |
| `t1_inphase_slices` / `t1_outphase_slices` | `(D1,)` int32 | 原始切片编号 / original slice indices |
| `t1_inphase_z` / `t1_outphase_z` | `(D1,)` float32 | 物理 z 坐标 / physical z positions |
| `t2spir` | `(D2, H, W)` uint16 | T2-SPIR 图像 / T2-SPIR image |
| `t2_label` | `(D2, H, W)` uint8 | 类别 0–4；仅 TrainSets 有 / classes 0–4, TrainSets only |
| `t2_slices` | `(D2,)` int32 | 原始切片编号 / original slice indices |
| `t2_z` | `(D2,)` float32 | 物理 z 坐标 / physical z positions |

**类别定义 / Class mapping**：`0 Background, 1 Liver, 2 Right Kidney, 3 Left Kidney, 4 Spleen`。  
MR 原始 PNG 像素值 `63 / 126 / 189 / 252` 转换为类别 `1 / 2 / 3 / 4`；标签图像分辨率不同的患者统一采用最近邻缩放到 `256×256`。

*MR PNG values 63 / 126 / 189 / 252 are mapped to classes 1 / 2 / 3 / 4; slices are resized to 256×256 (nearest neighbour for labels).*

### 数据划分 / Dataset splits

| split | 来源 / Source | 患者 / Patients | 标签 / Labels |
| --- | --- | --- | --- |
| `train` | `TrainSets/MR` | 18 位训练患者 / 18 training patients | ✅ |
| `test` | `TrainSets/MR` | Patient3, Patient39 | ✅ |
| `infer`（别名 `unlabeled` / `testset`） | `TestSets/MR` | 20 位测试患者 / 20 test patients | ❌ 官方无 GT |

> 官方 `TestSets` 不提供 Ground Truth，因此本地计算 Dice / HD95 的 `test` 划分来自有标签的 `TrainSets`。  
> *The official `TestSets` has no ground truth, so the labeled local `test` split is taken from `TrainSets`.*

### 从原始数据生成 NPZ / Convert raw DICOM to NPZ

如果需要重新转换原始数据，将官方压缩包解压并整理到 `Datasets/ChaosRaw`，然后运行：

*To rebuild the cache from raw data, extract the official archives into `Datasets/ChaosRaw` and run:*

```bash
python DICOM2NPZ.py --src ./Datasets/ChaosRaw --dst ./Datasets/Chaos --workers 4 --overwrite
```

### 生成可视化 / Generate visualizations

```bash
python DataLoader.py --visualize --vis_dir ./Visualization
```

---

## 🚀 快速开始 / Quick Start

### 0. 克隆仓库并拉取数据 / Clone and fetch LFS data

```bash
git lfs install
git clone https://github.com/University-Pro/MedSeg-CHAOS.git
cd MedSeg-CHAOS
git lfs pull
```

数据压缩包通过 Git LFS 存储。首次运行 `DataLoader.py` 会自动解压到 `Datasets/Chaos/TrainSets` 和 `Datasets/Chaos/TestSets`。请使用 `git clone`，GitHub 网页的 Download ZIP 可能只得到 LFS 指针文件。  
*Dataset archives are stored with Git LFS and auto-extracted on the first run. Use `git clone` instead of the web Download ZIP, which may only contain LFS pointers.*

### 1. 配置环境 / Setup environment

```bash
conda env create -f Environments.yml
conda activate torch-env
pip install -r Requirements.txt
```

### 2. 检查数据加载 / Verify DataLoader

```bash
python DataLoader.py
```

### 3. 训练 / Training

```bash
python Train.py --base_dir ./Datasets/Chaos --epochs 300 --batch_size 12 --learning_rate 1e-4 --num_classes 5 --log_path ./Result/train.log --pth_path ./Result/Pth
```

常用参数 / Common options：`--multi_gpu` 多卡训练，`--continue_train` 从最新权重继续训练。  
*`--multi_gpu` enables multi-GPU training; `--continue_train` resumes from the latest checkpoint.*

### 4. 测试 / Evaluation

```bash
python Test.py --base_dir ./Datasets/Chaos --model_path ./Result/Pth/model_epoch_300_checkpoint.pth --num_classes 5 --log_path ./Result/test_result.log
```

或使用批量脚本 / Or batch-evaluate multiple checkpoints:

```bash
bash Test.sh
```

评估指标 / Metrics：Dice、95% Hausdorff Distance (HD95)。

---

## 🧠 模型 / Models

| 模型 / Model | 文件 / File | 说明 / Notes |
| --- | --- | --- |
| SwinUNet | `Networks/SwinUNet.py` | 当前 `Train.py` / `Test.py` 默认模型 / default in Train/Test |
| UNet | `Networks/UNet.py` | 经典 U-Net / classic U-Net |
| TransUNet | `Networks/Transunet.py` | Transformer + U-Net |
| DLKUNet | `Networks/DLKUNet_S.py` | 轻量 U-Net 变体 / lightweight variant |

切换模型只需修改 `Train.py` 和 `Test.py` 中对应的模型实例化代码（已保留其他模型的注释）。  
*Switch models by editing the model instantiation lines in `Train.py` and `Test.py` (commented alternatives are included).*

### 数据增强 / Augmentation

- 训练 / Train：Resize 256×256、水平翻转、垂直翻转、旋转 ±15°、Normalize。  
- 测试 / Test：Resize 256×256、Normalize。  
- 每张切片先做 Min-Max 归一化到 `[0,1]`，再以 `mean=0.5, std=0.5` 映射到 `[-1,1]`。  
  *Each slice is Min-Max normalized to [0,1], then normalized with mean=0.5, std=0.5 into [-1,1].*

---

## ⚙️ 环境 / Environment

当前环境为 Conda 环境 `torch-env`（完整版本见 `Environments.yml`）：

*The project uses conda environment `torch-env` (full versions in `Environments.yml`):*

| 组件 / Component | 版本 / Version |
| --- | --- |
| Python | 3.14.11 |
| PyTorch / torchvision / torchaudio | 2.16.0 / 0.29.2 / 2.11.1 |
| NumPy | 2.5.5 |
| Albumentations | 2.0.8 |
| OpenCV (headless) | 5.1.0.95 |
| SimpleITK / pydicom | 2.6.0 / 3.0.2 |
| Pillow / SciPy | 13.0.0 / 1.18.1 |
| MedPy / einops | 0.5.2 / 0.8.2 |
| torchinfo / thop / rich / tqdm | 1.8.0 / 0.1.1 / 15.0.0 / 4.70.2 |

---

## 📄 License

本项目基于 [MIT License](LICENSE) 开源。  
*This project is licensed under the [MIT License](LICENSE).*
