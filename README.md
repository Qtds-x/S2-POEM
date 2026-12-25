<div align="center">

<h1>S<sup>2</sup>-POEM: Spiking Sparse Networks with Polarity-Encoded Motion Learning for Event-Based Small Object Detection</h1>

<p>
  <a href="https://arxiv.org/abs/2612.41171"><img src="https://img.shields.io/badge/AAAI-2027-1f6feb?style=flat-square" alt="AAAI 2027"></a>
  <a href="https://arxiv.org/abs/2612.41171"><img src="https://img.shields.io/badge/arXiv-2612.41171-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv 2612.41171"></a>
</p>

</div>

---

## 🔥 News

- **`[2026.12]`** **S<sup>2</sup>-POEM** has been accepted to [**AAAI 2027**](https://arxiv.org/abs/2612.41171)! The preprint is now available on [arXiv](https://arxiv.org/abs/2612.41171).
- **`[2026.12]`** Released the official PyTorch implementation, EV-UAV configs, and pretrained checkpoints for `S²-POEM-A` and `S²-POEM-F` (`BatchNorm` and `Group1Norm`).

## 💡 Overview

Event-based small object detection (EVSOD) is challenging because small targets provide limited appearance cues and generate sparse, asynchronous event streams. Rather than treating event polarity merely as a binary input, **S<sup>2</sup>-POEM** exploits the polarity-encoded motion cues inherent in event generation through spiking sparse neural networks.

<!-- Figure 1 (Spatiotemporal Polarity Correlation) can be added here once provided -->

**Key components:**

- **POEM (Polarity-Encoded Motion Learning Module):** Decouples positive and negative polarities for intra-polarity spatiotemporal aggregation, links the two branches through shared spiking neurons to capture cross-polarity spatiotemporal correlations, and fuses the responses with a lightweight polarity router.
- **AI-LIF (Adaptive Integer Leaky Integrate-and-Fire Neuron):** Predicts voxel-wise decay factors from current event features to adapt temporal memory to heterogeneous motion patterns while preserving integer-valued training and binary spike-driven inference.
- **Compact & Energy-Efficient:** `S²-POEM-A` achieves **81.65% IoU** (`BatchNorm`) and **87.84% IoU** (`Group1Norm`) on EV-UAV using only **1.8M** parameters and **24.87×** lower theoretical energy than the ANN baseline Ev-SpSegNet, while `S²-POEM-F` runs at **28.3 ms** per sequence.

## 📦 Configs & Checkpoints

| Model | Normalization | Config | Checkpoint |
| :--- | :---: | :--- | :--- |
| **S<sup>2</sup>-POEM-A** (Accuracy) | `BatchNorm` | [s2poem_a_evuav.yaml](configs/s2poem_a_evuav.yaml) | [S2POEM_A_best.pt](weights/S2POEM_A_best.pt) |
| **S<sup>2</sup>-POEM-A** (GN) | `Group1Norm (G=1)` | [s2poem_a_group1_evuav.yaml](configs/s2poem_a_group1_evuav.yaml) | [S2POEMA_GN.pt](weights/S2POEMA_GN.pt) |
| **S<sup>2</sup>-POEM-F** (Fast) | `BatchNorm` | [s2poem_f_evuav.yaml](configs/s2poem_f_evuav.yaml) | [S2POEM_F_best.pt](weights/S2POEM_F_best.pt) |
| **S<sup>2</sup>-POEM-F** (GN) | `Group1Norm (G=1)` | [s2poem_f_group1_evuav.yaml](configs/s2poem_f_group1_evuav.yaml) | [S2POEMF_GN.pt](weights/S2POEMF_GN.pt) |

## ⚙️ Installation

<details>
<summary><strong>Reference Environment (Ubuntu 20.04 &middot; Python 3.8 &middot; CUDA 11.3 &middot; PyTorch 1.10 &middot; spconv 2.3.6)</strong></summary>

<br>

The code was verified on the following stack (see [requirements.txt](requirements.txt) for exact versions; the official EV-UAV Docker image also provides a compatible GPU environment):

- **OS:** Ubuntu 20.04 (Linux x86_64)
- **Python:** `3.8`
- **CUDA / Compiler:** CUDA `11.3` toolkit (`nvcc`) and GCC/G++
- **PyTorch:** `1.10.0+cu113`
- **Sparse Conv:** `spconv-cu113==2.3.6` (`cumm-cu113==0.4.11`)

</details>

<br>

1. **Install system build dependencies** (Ubuntu):

   ```bash
   sudo apt-get update
   sudo apt-get install -y build-essential libglib2.0-0 libgl1
   ```

2. **Install Python dependencies:**

   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

3. **Build the `HAIS_OP` CUDA voxelization extension:**

   ```bash
   cd lib/hais_ops
   python setup.py build_ext --inplace
   cd ../..
   ```

4. **Verify the environment:**

   ```bash
   python check_environment.py
   ```

## 📁 Dataset Preparation

Download the **EV-UAV** dataset from the [official EV-UAV repository](https://github.com/ChenYichen9527/EV-UAV) and extract the `train/`, `val/`, and `test/` splits into `EV-UAV-dataset/` with the `.npz` files directly inside each split (see [EV-UAV-dataset/DOWNLOAD.md](EV-UAV-dataset/DOWNLOAD.md)):

```text
EV-UAV-dataset/
├── train/
│   └── *.npz
├── val/
│   └── *.npz
└── test/
    └── *.npz
```

## 🚀 Evaluation & Training

### Evaluation

```bash
# S2-POEM-A (BatchNorm)
python test.py --config configs/s2poem_a_evuav.yaml

# S2-POEM-A (Group1Norm)
python test.py --config configs/s2poem_a_group1_evuav.yaml

# S2-POEM-F (BatchNorm)
python test.py --config configs/s2poem_f_evuav.yaml

# S2-POEM-F (Group1Norm)
python test.py --config configs/s2poem_f_group1_evuav.yaml
```

### Training

```bash
# S2-POEM-A (BatchNorm)
python train.py --config configs/s2poem_a_evuav.yaml

# S2-POEM-A (Group1Norm)
python train.py --config configs/s2poem_a_group1_evuav.yaml

# S2-POEM-F (BatchNorm)
python train.py --config configs/s2poem_f_evuav.yaml

# S2-POEM-F (Group1Norm)
python train.py --config configs/s2poem_f_group1_evuav.yaml
```

Training saves `best_train_loss_seed37.pt` and `best_iou_seed37.pt` under the configured `model_save_root`.

## 📝 Citation

If you find this work helpful, please consider citing our [paper](https://arxiv.org/abs/2612.41171):

```bibtex
@misc{xie2026s2poemspikingsparsenetworks,
  title         = {{$S^2$-POEM}: Spiking Sparse Networks with Polarity-Encoded Motion Learning for Event-Based Small Object Detection},
  author        = {Rongsheng Xie and Shiman He and Shun Zhao and Changan Li and Miao Li and Nuo Chen},
  year          = {2026},
  eprint        = {2612.41171},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.41171}
}
```

## 🙏 Acknowledgements

This codebase builds upon the [EV-UAV](https://github.com/ChenYichen9527/EV-UAV) benchmark and evaluator, and uses the sparse voxelization CUDA extension from [HAIS](https://github.com/hustvl/HAIS).
