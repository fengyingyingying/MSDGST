# MSDGST

**MSDGST: Graph Attention Transformers and Temporal Convolutional Networks for Spatio-Temporal Forecasting**

## Overview

MSDGST is a PyTorch-based framework for spatio-temporal forecasting. It combines graph attention, multi-scale convolutions, temporal convolutional networks (TCNs), and a Transformer encoder–decoder.

The main components are:

- Multi-head graph attention with fixed candidate graph connectivity.
- Multi-scale feature extraction using 1×1, 3×3, and 5×5 convolutions.
- Temporal embedding-guided complementary feature decomposition and independent dual-branch TCNs.
- Temporal and spatial self-attention with globally learnable fusion weights.
- Non-autoregressive multi-step forecasting using future spatio-temporal embeddings.

## Repository Structure

| File / directory | Description |
| --- | --- |
| `new_model.py` | MSDGST model implementation (`ModifiedSTModel`). |
| `new_train.py` | Training, validation, and evaluation. |
| `utils.py` | Required graph preprocessing and evaluation utilities. |
| `conf/` | Required dataset-specific configuration files. |
| `data/` | Dataset and graph files. |

## Installation

Install PyTorch for your Python and CUDA environment, followed by the other dependencies:

```bash
pip install numpy pandas torch-geometric
```

See the [PyTorch installation guide](https://pytorch.org/get-started/locally/) for the appropriate PyTorch build. Additional dependencies may be required by `utils.py`.

## Data Preparation

The training script expects a preprocessed `.npz` file containing `train_x`, `trainTE`, `train_target`, `val_x`, `valTE`, `val_target`, `test_x`, `testTE`, and `test_target`.

The model uses single-channel input of shape `(samples, historical_steps, nodes, 1)`. Temporal attributes contain day-of-week and time-of-day indices for both historical and future steps. The graph file is used to construct spatial spectral features. Set the dataset paths, node count, sampling interval, and training settings in the corresponding `.conf` file.

## Training and Evaluation

After supplying `utils.py`, the original dataset-specific configuration files, and the required data, run:

```bash
python new_train.py --config conf/PEMS04.conf
```

Replace `conf/PEMS04.conf` with the actual configuration file for your dataset. Keep the original filenames because `new_train.py` imports `new_model.py`.

The training script uses L1 loss, AdamW, mixed-precision training, a StepLR scheduler, and early stopping. Evaluation reports MAE, RMSE, and MAPE, including metrics for individual prediction steps and their averages.

## Results

The script saves the best model checkpoint, `training_history.csv`, `training_summary.csv`, and dataset-specific prediction `.npz` files. Before running on another machine, update the output directory (`save_dir`) in `new_train.py` to a writable local path.

## Reproducibility

Use the original dataset preprocessing, graph utilities, configuration files, and experimental environment to reproduce the reported experiments. The two model and training scripts alone are not a complete runnable package.
