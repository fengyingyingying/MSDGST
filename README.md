# Traffic Forecasting and Route Planning

This repository contains a PyTorch implementation of `HybridSTGNN`, a spatio-temporal graph neural network for multi-step traffic forecasting, with an AHP-based route planning module.

## Repository Structure

- `model.py`: Model architecture, including static and dynamic adaptive graphs, gated graph fusion, diffusion graph convolution, and gated temporal convolution.
- `train.py`: Data preprocessing, joint training, validation, testing, and route planning evaluation.
- `data/`: Traffic datasets and road network files.

## Installation

Install the required packages in a Python environment:

```bash
pip install numpy torch
```

A CUDA-enabled PyTorch installation is recommended for GPU training.

## Data Preparation

Prepare a traffic data file (`.npz`, shape `[T, N, C]`, with key `data`), an adjacency matrix (`.npy`, shape `[N, N]`), and a road distance CSV (`from,to,distance`). All files must use the same node ordering. The default prediction channels are traffic flow (0) and speed (2).

The script uses a chronological 60%/20%/20% train/validation/test split and training-set normalization. Missing values are forward-filled within each partition using training-set fallback statistics.

## Training and Evaluation

Example for PEMS04 (307 nodes; adjust file paths to your dataset):

```bash
python train.py --data data/PEMS04/PEMS04.npz \
    --adj data/PEMS04/adj_PEMS04.npy \
    --dist data/PEMS04/distance.csv \
    --model B --num_nodes 2405 \
    --in_len 12 --horizon 12 --pred_channels 0 2 \
    --batch 64 --lr 0.002 --epochs 120 \
    --save_dir runs/PEMS04
```

The script reports MAE, RMSE, MAPE, and route planning metrics. Training logs, evaluation results, model weights, and experiment configurations are saved in the specified output directory.

## Reproducibility Notes

The example uses the current script's configuration (joint v4 protocol); it does not establish reproduction of published results. Road attributes inferred from traffic statistics are proxies, not measured GIS attributes.

Before running, ensure the source-file hash entry in `train.py` refers to `model.py`, rather than the legacy filename `model_B_hybrid.py`.
