
```markdown
# 🚀 CPU vs GPU Training Speed Comparison in PyTorch  
*A practical demonstration of how a few lines of code can accelerate ML experimentation by an order of magnitude*

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Overview

This repository contains a reproducible experiment comparing **CPU vs GPU training performance** in PyTorch.  
It accompanies my LinkedIn post:  
**“How Three Lines of Code Accelerated Our ML Pipeline — and Why This Matters for Any Data Science Team”**

The goal is to illustrate how simple device management and a properly configured `DataLoader` can dramatically **speed up model training, throughput, and experimentation cycles**, especially in real-world Data Science workflows.

---

## 🎯 Motivation

In many ML teams, training feels slow not because of the model or the data, but because **the hardware is underused**.  
In our case, a model was running entirely on CPU while the GPU sat idle — and this small oversight was stretching experimentation timelines significantly.

This project reproduces that scenario and shows how moving the model and data to GPU (plus enabling `pin_memory` and `num_workers`) unlocks **huge performance gains**.

This is the kind of system-level awareness that improves:
- iteration speed  
- hyperparameter search  
- delivery time  
- Data Science productivity  

---

## ✨ Features

- Synthetic dataset for reproducibility  
- Simple neural network written in PyTorch  
- Training loop implemented for both CPU and GPU  
- `DataLoader` optimized with:  
  - `pin_memory=True`  
  - `num_workers > 0`  
- Automatic timing and throughput measurement  
- Clear side-by-side comparison  
- No external datasets needed  

---

## 📊 Results (example output)

These numbers will vary depending on your hardware,  
but a typical run looks like:

```

[CPU]  Total time: 35.67 sec  –  1401.2 samples/sec
[CUDA] Total time: 4.21 sec   – 11876.5 samples/sec

Speedup (CPU → GPU): 8.47×

````

This shows how even a simple network produces **massive speedups** when executed on GPU.

---

## 🛠 How to Run (Quick Start)

```bash
# optional: create a virtual environment
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

# install dependencies
pip install -r requirements.txt

# run the experiment
python train_cpu_vs_gpu.py
````

If a GPU is available, the script will automatically train on both CPU and CUDA.

---

## 📦 Requirements

* Python 3.9+
* PyTorch (CPU or CUDA version)

Minimal install:

```bash
pip install torch
```

To install the correct CUDA wheel, see the official PyTorch instructions.

---

## 📁 Project Structure

```
gpu-training-speedup-demo/
│
├── train_cpu_vs_gpu.py     # Main experiment script
├── README.md               # Documentation (you are reading it)
└── requirements.txt        # Dependencies
```

---

## 🧠 How the Script Works

### 1. Generate synthetic data

Large enough to stress CPU and GPU differently.

### 2. Create a DataLoader

With `pin_memory=True` and `num_workers=4`.

### 3. Build a small neural network

3-layer feed-forward architecture.

### 4. Train on CPU

Measure:

* epoch time
* total time
* throughput (samples/sec)

### 5. Train on GPU

Do the same, then compute **speedup**.

---

## 🔮 Possible Extensions

If you want to explore further:

* compare different batch sizes
* test mixed precision (`torch.cuda.amp`)
* try larger models (CNNs, LSTMs)
* add distributed training (DDP)
* track metrics with MLflow or Weights & Biases
* deploy the model for inference speed comparison

---

## 👨‍💻 About Me

I’m a Data Scientist focused on building and scaling ML solutions, with a strong interest in performance, experimentation speed, and MLOps practices.

I’m currently open to **remote opportunities** in Data Science / ML Engineering.
Feel free to connect on LinkedIn or reach out for collaboration.
```
