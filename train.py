import pandas as pd
import numpy as np
import os
import argparse
import configparser
import warnings
import torch
from copy import deepcopy
import time
import torch.utils.data
import torch.optim as optim
from datetime import datetime
# 修改导入语句，使用新的模型
from model import ModifiedSTModel, make_model
import math
import torch.nn as nn
from utils import mae_rmse_mape, count_parameters, get_normalized_adj, cal_lape, get_adj_from_csv, \
    calculate_normalized_laplacian, get_adj_from_npy, add_data
# from graph_utils import loadGraph
from torch.optim.lr_scheduler import LambdaLR, OneCycleLR, CosineAnnealingLR, SequentialLR
from torch.cuda.amp import autocast, GradScaler
import os

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
torch.backends.cudnn.benchmark = True



def check_model_weights(model, epoch):
    """检查模型权重是否正常"""
    total_params = 0
    nan_params = 0
    inf_params = 0

    for name, param in model.named_parameters():
        if param.requires_grad:
            total_params += param.numel()
            nan_params += torch.isnan(param).sum().item()
            inf_params += torch.isinf(param).sum().item()

    if nan_params > 0 or inf_params > 0:
        print(f"⚠️ WARNING at epoch {epoch}: Found {nan_params} NaN and {inf_params} Inf in modell weights!")
        return False
    return True

warnings.filterwarnings('ignore')

device = torch.device("cuda:{}".format(0) if torch.cuda.is_available() else "cpu")
parser = argparse.ArgumentParser()
parser.add_argument("--config", default='conf/PRSA.conf', type=str,
                    help="configuration file path")
args = parser.parse_args()
config = configparser.ConfigParser()
print('Read configuration file: %s' % (args.config))
print('>>>>>>>  configuration   <<<<<<<')
with open(args.config, 'r') as f:
    print(f.read())
print('\n')

config.read(args.config)
data_config = config['Data']
training_config = config['Training']

data_path = data_config['graph_signal_matrix_filename']
distance_csv_path = data_config['distance_csv_path']
dataset_name = data_config['dataset_name']
print("dataset_name: ", dataset_name)
num_of_vertices = int(data_config['num_of_vertices'])
time_slice_size = int(data_config['time_slice_size'])

mode = training_config['mode']
ctx = int(training_config['ctx'])
L = int(training_config['L'])
K = int(training_config['K'])
d = int(training_config['d'])
self_weight_dis = float(training_config['self_weight_dis'])
reference = int(training_config['reference'])
learning_rate = float(training_config['learning_rate'])
max_epoch = int(training_config['epochs'])
decay_epoch = int(training_config['decay_epoch'])
batch_size = int(training_config['batch_size'])
num_his = training_config['num_his']
num_pred = int(training_config['num_pred'])
patience = int(training_config['patience'])
in_channels = int(training_config['in_channels'])

# load dataset
data = np.load(data_path)
trainX, trainTE, trainY, valX, valTE, valY, testX, testTE, testY = data['train_x'], data['trainTE'], data[
    'train_target'], data['val_x'], data['valTE'], data['val_target'], data['test_x'], data['testTE'], data[
    'test_target']
print("train: ", trainX.shape, trainY.shape)
print("val: ", valX.shape, valY.shape)
print("test: ", testX.shape, testY.shape)
print("trainTE: ", trainTE.shape)
print("valTE: ", valTE.shape)
print("testTE: ", testTE.shape)

trainX = torch.from_numpy(np.array(trainX, dtype='float64')).type(torch.FloatTensor)
trainY = torch.from_numpy(np.array(trainY, dtype='float64')).type(torch.FloatTensor)
valX = torch.from_numpy(np.array(valX, dtype='float64')).type(torch.FloatTensor)
valY = torch.from_numpy(np.array(valY, dtype='float64')).type(torch.FloatTensor)
testX = torch.from_numpy(np.array(testX, dtype='float64')).type(torch.FloatTensor)
testY = torch.from_numpy(np.array(testY, dtype='float64')).type(torch.FloatTensor)
trainTE = torch.from_numpy(np.array(trainTE, dtype='int32'))
valTE = torch.from_numpy(np.array(valTE, dtype='int32'))
testTE = torch.from_numpy(np.array(testTE, dtype='int32'))
mean_, std_ = torch.mean(trainX.reshape(-1, in_channels), axis=0), torch.std(trainX.reshape(-1, in_channels), axis=0)
print("mean and std in every feature", mean_.shape, mean_, std_)
trainX = (trainX - mean_) / std_
valX = (valX - mean_) / std_
testX = (testX - mean_) / std_

print("train: ", trainX.shape, trainY.shape)
print("val: ", valX.shape, valY.shape)
print("test: ", testX.shape, testY.shape)
print("trainTE: ", trainTE.shape)
print("valTE: ", valTE.shape)
print("testTE: ", testTE.shape)

# set modell - 使用新的模型架构
print("Initializing Modified ST Model with GAT, TCN, and Transformer...")
model = make_model(config, bn_decay=0.1)
model = model.to(device)

mean_ = mean_.to(device)
std_ = std_.to(device)

if 'PEMS' in dataset_name or 'JiNan' in dataset_name:
    import os, pickle

    pkl_path = os.path.join(os.path.dirname(distance_csv_path), 'adj_mx.pkl')
    if os.path.exists(pkl_path):
        with open(pkl_path, 'rb') as f:
            A = pickle.load(f)
        distanceA = A
    else:
        A, distanceA = get_adj_from_csv(distance_csv_path, num_of_vertices)
else:
    A = get_adj_from_npy(distance_csv_path)

lpls = cal_lape(A.copy())
lpls = torch.from_numpy(np.array(lpls, dtype='float32')).type(torch.FloatTensor)
lpls = lpls.to(device)

parameters = count_parameters(model)
print('trainable parameters: {:,}'.format(parameters))

# 🔥 创建保存目录
timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
save_dir = f"/root/autodl-fs/STDNN_model_outputs/results/{dataset_name}_{timestamp}"
os.makedirs(save_dir, exist_ok=True)  # 创建目录

exp_datadir = "experiments/ModifiedSTModel/"
if not os.path.exists(exp_datadir):
    os.makedirs(exp_datadir)
params_filename = os.path.join(exp_datadir,
                               f"{dataset_name}_{num_of_vertices}_{num_his}_{num_pred}_{time_slice_size}_{K}_{L}_{d}_best_params.pth")

# train
print('Start training ...')

val_loss_min = float('inf')
wait = 0
best_model_wts = None
best_model = deepcopy(model.state_dict())
best_epoch = -1
best_loss = np.inf

num_train = trainX.shape[0]
num_val = valX.shape[0]
num_test = testX.shape[0]
train_num_batch = math.ceil(num_train / batch_size)
val_num_batch = math.ceil(num_val / batch_size)
test_num_batch = math.ceil(num_test / batch_size)

loss_criterion = nn.L1Loss()

# 使用AdamW优化器，对Transformer效果更好
optimizer = optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    betas=(0.9, 0.95),
    eps=1e-08,
    weight_decay=1e-4,
    amsgrad=True)
scheduler = optim.lr_scheduler.StepLR(optimizer,
                                      step_size=decay_epoch,
                                      gamma=0.9)


# 🔥 初始化记录列表
train_time_epochs = []
val_time_epochs = []
train_losses = []
val_losses = []
learning_rates = []
gradient_norms_history = []
is_best_epoch = []
patience_count = []
epoch_numbers = []
# 🆕 记录融合权重轨迹
path_alpha_history = []
path_beta_history = []
w1_history = []
w2_history = []

total_start_time = time.time()
use_amp = True
scaler = GradScaler(use_amp)

# 梯度裁剪值（对于Transformer很重要）
max_grad_norm = 2.50
# 🆕 打印初始的可学习融合权重
print(f"\n[Init] path_alpha = {model.path_alpha.item():.4f}, "
      f"path_beta = {model.path_beta.item():.4f}")
w1_init = abs(model.path_alpha.item()) / (abs(model.path_alpha.item()) + abs(model.path_beta.item()))
w2_init = abs(model.path_beta.item()) / (abs(model.path_alpha.item()) + abs(model.path_beta.item()))
print(f"[Init] w1 (path1) = {w1_init:.4f}, w2 (path2) = {w2_init:.4f}\n")

for epoch_num in range(0, max_epoch):
    if wait >= patience:
        print(f'early stop at epoch: {epoch_num}, the val loss is {val_loss_min:.4f}')
        break

    if not check_model_weights(model, epoch_num):
        print("Model weights corrupted! Stopping training.")
        break

    permutation = torch.randperm(num_train)
    trainX = trainX[permutation]
    trainTE = trainTE[permutation]
    trainY = trainY[permutation]

    start_train = time.time()
    model.train()
    train_loss = 0

    # 🔥 记录当前epoch的梯度范数
    epoch_gradient_norms = []

    print(f"Epoch {epoch_num}/{max_epoch} start!")

    for batch_idx in range(train_num_batch):
        start_idx = batch_idx * batch_size
        end_idx = min(num_train, (batch_idx + 1) * batch_size)
        X = trainX[start_idx: end_idx].to(device)
        TE = trainTE[start_idx: end_idx].to(device)
        label = trainY[start_idx: end_idx].to(device)

        optimizer.zero_grad()

        try:
            if use_amp:
                with autocast():
                    # 前向传播
                    pred = model(X, TE, lpls, mode)
                    pred = pred * std_[0] + mean_[0]

                    loss_batch = loss_criterion(pred, label)
            else:
                pred = model(X, TE, lpls, mode)
                pred = pred * std_[0] + mean_[0]
                loss_batch = loss_criterion(pred, label)

            if torch.isnan(loss_batch) or torch.isinf(loss_batch):
                print(f"⚠️ Warning: Invalid loss {loss_batch.item()} at batch {batch_idx}, skipping...")
                optimizer.zero_grad()
                continue

            train_loss += float(loss_batch) * (end_idx - start_idx)

            if use_amp:
                scaler.scale(loss_batch).backward()
                scaler.unscale_(optimizer)
            else:
                loss_batch.backward()
            total_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=max_grad_norm,
                norm_type=2)
            if torch.isnan(total_norm) or torch.isinf(total_norm):
                print(f"⚠️ Warning: Invalid gradient norm at batch {batch_idx}, skipping...")
                optimizer.zero_grad()
                if use_amp:
                    scaler.update()
                continue

            epoch_gradient_norms.append(total_norm.item())

            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            if isinstance(scheduler,OneCycleLR):
                scheduler.step()


            if (batch_idx + 1) % 100 == 0:
                print(
                    f'Training batch: {batch_idx + 1}/{train_num_batch} in epoch:{epoch_num}, training batch loss:{loss_batch:.4f}, grad_norm:{total_norm:.4f}')
        except RuntimeError as e:
            print(f"❌ Runtime error at batch {batch_idx}: {str(e)}")
            optimizer.zero_grad()
            if use_amp:
                scaler.update()
            continue

        finally:
            variables_to_delete = ['X', 'TE', 'label', 'pred', 'loss_batch']
            for var in variables_to_delete:
                try:
                    exec(f"del {var}")
                except NameError:
                    pass

    train_loss /= num_train
    train_losses.append(float(train_loss.cpu() if torch.is_tensor(train_loss) else train_loss))
    end_train = time.time()

    print("Evaluating on validation set...")
    val_loss = 0
    start_val = time.time()
    model.eval()

    with torch.no_grad():
        for batch_idx in range(val_num_batch):
            start_idx = batch_idx * batch_size
            end_idx = min(num_val, (batch_idx + 1) * batch_size)
            X = valX[start_idx: end_idx].to(device)
            TE = valTE[start_idx: end_idx].to(device)
            label = valY[start_idx: end_idx].to(device)

            try:
                if use_amp:
                    with autocast():
                        pred = model(X, TE, lpls, mode, 'test')
                        pred = pred * std_[0] + mean_[0]
                        loss_batch = loss_criterion(pred, label)
                else:
                    pred = model(X, TE, lpls, mode, 'test')
                    pred = pred * std_[0] + mean_[0]
                    loss_batch = loss_criterion(pred, label)

                val_loss += loss_batch * (end_idx - start_idx)

            except RuntimeError as e:
                print(f"Validation error at batch {batch_idx}: {str(e)}")
                continue

            finally:
                del X, TE, label, pred, loss_batch

    val_loss /= num_val
    val_losses.append(float(val_loss.cpu() if torch.is_tensor(val_loss) else val_loss))
    end_val = time.time()

    # 🔥 记录各种训练指标
    train_time_epochs.append(end_train - start_train)
    val_time_epochs.append(end_val - start_val)
    learning_rates.append(optimizer.param_groups[0]['lr'])

    valid_grad_norms = [g for g in epoch_gradient_norms if g<100]
    avg_grad_norm = np.mean(valid_grad_norms) if valid_grad_norms else 0
    gradient_norms_history.append(avg_grad_norm)
    patience_count.append(wait)
    epoch_numbers.append(epoch_num)
    # 🆕 记录融合权重
    alpha_val = model.path_alpha.item()
    beta_val = model.path_beta.item()
    path_alpha_history.append(alpha_val)
    path_beta_history.append(beta_val)
    w1_history.append(abs(alpha_val) / (abs(alpha_val) + abs(beta_val)))
    w2_history.append(abs(beta_val) / (abs(alpha_val) + abs(beta_val)))

    print('%s | epoch: %04d/%d, training time: %.1fs, validation time: %.1fs, lr: %.6f, avg_grad_norm: %.4f' %
          (datetime.now().strftime('%Y-%m-%d %H:%M:%S'), epoch_num,
           max_epoch, end_train - start_train, end_val - start_val,
           optimizer.param_groups[0]['lr'], np.mean(epoch_gradient_norms)))

    # 记录是否是最佳epoch
    is_best = False
    if val_loss <= val_loss_min:
        wait = 0
        val_loss_min = val_loss
        best_model = deepcopy(model.state_dict())
        best_epoch = epoch_num
        is_best = True
        # 保存最佳模型
        torch.save({
            'epoch': epoch_num,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'train_loss': train_loss,
        }, params_filename)
        print(f"New best modell saved at epoch {epoch_num}")
    else:
        wait += 1

    print(f'train loss: {train_loss:.4f}, val_loss: {val_loss:.4f}, patience: {wait}/{patience}')
    # 🆕 打印当前的可学习融合权重
    print(f'[Fusion] alpha={path_alpha_history[-1]:.4f}, beta={path_beta_history[-1]:.4f} '
          f'| w1={w1_history[-1]:.4f}, w2={w2_history[-1]:.4f}')

    is_best_epoch.append(is_best)

    # 在训练循环中，验证之后
    if not isinstance(scheduler, OneCycleLR):
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        else:
            scheduler.step()

print(f"Best MAE is {val_loss_min:.4f} at epoch {best_epoch}")
print("Average train time per epoch: ", np.array(train_time_epochs).mean())
print("Average validation time per epoch: ", np.array(val_time_epochs).mean())
print("Total training time: ", time.time() - total_start_time, "s")

# 🔥 保存训练历史到CSV - 修正版本
print("\nSaving training history...")

# 确保所有列表长度一致
min_length = min(len(train_losses), len(val_losses), len(learning_rates),
                 len(gradient_norms_history), len(is_best_epoch),
                 len(patience_count), len(train_time_epochs), len(val_time_epochs),
                 len(path_alpha_history),len(path_beta_history),len(w1_history),len(w2_history))

results_df = pd.DataFrame({
    'epoch': epoch_numbers[:min_length],
    'train_loss': train_losses[:min_length],
    'val_loss': val_losses[:min_length],
    'learning_rate': learning_rates[:min_length],
    'gradient_norm': gradient_norms_history[:min_length],
    'train_time': train_time_epochs[:min_length],
    'val_time': val_time_epochs[:min_length],
    'is_best_epoch': is_best_epoch[:min_length],
    'patience_count': patience_count[:min_length],
# 🆕 新增
    'path_alpha': path_alpha_history[:min_length],
    'path_beta': path_beta_history[:min_length],
    'w1': w1_history[:min_length],
    'w2': w2_history[:min_length],
})

# 添加一些计算字段
if len(val_losses) > 0:
    results_df['improvement_over_baseline'] = (np.array(val_losses[:min_length]) / val_losses[0] - 1) * 100
    results_df['cumulative_train_time'] = results_df['train_time'].cumsum()
    results_df['cumulative_val_time'] = results_df['val_time'].cumsum()
    results_df['total_time_per_epoch'] = results_df['train_time'] + results_df['val_time']
    results_df['cumulative_total_time'] = results_df['total_time_per_epoch'].cumsum()

# 保存到CSV
history_csv_path = os.path.join(save_dir, 'training_history.csv')
results_df.to_csv(history_csv_path, index=False, float_format='%.6f')
print(f"Training history saved to: {history_csv_path}")

# 🔥 保存训练摘要
summary_dict = {
    'dataset_name': dataset_name,
    'total_epochs': len(train_losses),
    'best_epoch': int(best_epoch),
    'best_val_loss': float(val_loss_min),
    'final_train_loss': float(train_losses[-1]) if train_losses else 0,
    'final_val_loss': float(val_losses[-1]) if val_losses else 0,
    'final_learning_rate': float(learning_rates[-1]) if learning_rates else 0,
    'avg_gradient_norm': float(np.mean(gradient_norms_history)) if gradient_norms_history else 0,
    'max_gradient_norm': float(np.max(gradient_norms_history)) if gradient_norms_history else 0,
    'total_training_time': float(results_df['cumulative_total_time'].iloc[-1]) if len(results_df) > 0 else 0,
    'avg_time_per_epoch': float(results_df['total_time_per_epoch'].mean()) if len(results_df) > 0 else 0,
    'model_parameters': parameters,
    'early_stopped': len(train_losses) < max_epoch,
# 🆕 新增:最佳模型的融合权重
    'best_path_alpha': float(path_alpha_history[best_epoch]) if best_epoch >= 0 else 0,
    'best_path_beta': float(path_beta_history[best_epoch]) if best_epoch >= 0 else 0,
    'best_w1': float(w1_history[best_epoch]) if best_epoch >= 0 else 0,
    'best_w2': float(w2_history[best_epoch]) if best_epoch >= 0 else 0,
}

summary_df = pd.DataFrame([summary_dict])
summary_csv_path = os.path.join(save_dir, 'training_summary.csv')
summary_df.to_csv(summary_csv_path, index=False, float_format='%.6f')
print(f"Training summary saved to: {summary_csv_path}")

# 加载最佳模型前打印一次(此时是最后 epoch 的权重)
print(f"[Before load] alpha={model.path_alpha.item():.6f}, beta={model.path_beta.item():.6f}")

# 加载最佳模型
model.load_state_dict(best_model)
model.eval()

# 加载最佳模型后打印(应该变成 best epoch 的权重)
print(f"[After load]  alpha={model.path_alpha.item():.6f}, beta={model.path_beta.item():.6f}")
print(f"[Best epoch] = {best_epoch}")

# 🆕 打印最佳模型的最终融合权重(用于论文可解释性分析)
alpha_final = model.path_alpha.item()
beta_final = model.path_beta.item()
w1_final = abs(alpha_final) / (abs(alpha_final) + abs(beta_final))
w2_final = abs(beta_final) / (abs(alpha_final) + abs(beta_final))
print('\n=============== Adaptive Fusion Weights (Best Model) ===============')
print(f'Dataset: {dataset_name}')
print(f'path_alpha = {alpha_final:.6f}')
print(f'path_beta  = {beta_final:.6f}')
print(f'w1 (path1: Trend-Seasonal + TCN)     = {w1_final:.4f}')
print(f'w2 (path2: Spatio-Temporal Attention) = {w2_final:.4f}')
print('====================================================================\n')

print("\n========== Model Architecture ==========")
print(model)
print("========================================\n")

# 转换为CPU进行评估
trainY = trainY.cpu()
valY = valY.cpu()
testY = testY.cpu()
mean_ = mean_.cpu().numpy()
std_ = std_.cpu().numpy()

# 评估
print("Evaluating on all datasets...")

with torch.no_grad():
    # Train set evaluation
    trainPred = []
    for batch_idx in range(train_num_batch):
        start_idx = batch_idx * batch_size
        end_idx = min(num_train, (batch_idx + 1) * batch_size)
        X = trainX[start_idx: end_idx].to(device)
        TE = trainTE[start_idx: end_idx].to(device)
        pred = model(X, TE, lpls, mode, 'test')
        trainPred.append(pred.detach().cpu().numpy())
        del X, TE, pred
    trainPred = torch.from_numpy(np.concatenate(trainPred, axis=0))
    trainPred = trainPred * std_[0] + mean_[0]

    # Validation set evaluation
    valPred = []
    for batch_idx in range(val_num_batch):
        start_idx = batch_idx * batch_size
        end_idx = min(num_val, (batch_idx + 1) * batch_size)
        X = valX[start_idx: end_idx].to(device)
        TE = valTE[start_idx: end_idx].to(device)
        pred_batch = model(X, TE, lpls, mode, 'test')
        valPred.append(pred_batch.detach().cpu().numpy())
        del X, TE, pred_batch
    valPred = torch.from_numpy(np.concatenate(valPred, axis=0))
    valPred = valPred * std_[0] + mean_[0]

    # Test set evaluation
    testPred = []
    start_test = time.time()
    for batch_idx in range(test_num_batch):
        start_idx = batch_idx * batch_size
        end_idx = min(num_test, (batch_idx + 1) * batch_size)
        X = testX[start_idx: end_idx].to(device)
        TE = testTE[start_idx: end_idx].to(device)
        pred_batch = model(X, TE, lpls, mode, 'test')
        testPred.append(pred_batch.detach().cpu().numpy())
        del X, TE, pred_batch
    testPred = torch.from_numpy(np.concatenate(testPred, axis=0))
    testPred = testPred * std_[0] + mean_[0]

end_test = time.time()

# 计算指标
train_mae, train_rmse, train_mape = mae_rmse_mape(trainPred, trainY)
val_mae, val_rmse, val_mape = mae_rmse_mape(valPred, valY)
test_mae, test_rmse, test_mape = mae_rmse_mape(testPred, testY)

print('Testing time: %.1fs' % (end_test - start_test))

print('\n=============== FINAL RESULTS ===============')
print('             LOSS\tMAE\tRMSE\tMAPE')
print('train      %.2f\t%.2f\t%.2f\t%.2f%%' %
      (train_mae, train_mae, train_rmse, train_mape))
print('val        %.2f\t%.2f\t%.2f\t%.2f%%' %
      (val_mae, val_mae, val_rmse, val_mape))
print('test       %.2f\t%.2f\t%.2f\t%.2f%%' %
      (test_mae, test_mae, test_rmse, test_mape))
print('============================================\n')

print('Performance in each prediction step:')
print('Step\t\tMAE\tRMSE\tMAPE')

MAE, RMSE, MAPE = [], [], []
values = []
for step in range(num_pred):
    mae, rmse, mape = mae_rmse_mape(testPred[:, step], testY[:, step])
    MAE.append(mae)
    RMSE.append(rmse)
    MAPE.append(mape)
    values.append([mae, rmse, mape])
    print('step: %02d\t%.2f\t%.2f\t%.2f%%' %
          (step + 1, mae, rmse, mape))

average_mae = np.mean(MAE)
average_rmse = np.mean(RMSE)
average_mape = np.mean(MAPE)
print('----------------------------------------------')
print('Average:\t%.2f\t%.2f\t%.2f%%' %
      (average_mae, average_rmse, average_mape))

# 保存预测结果到同一个目录
results_dir = os.path.join(save_dir, "predictions")
os.makedirs(results_dir, exist_ok=True)

np.savez_compressed(
    os.path.join(results_dir, f"{dataset_name}_predictions.npz"),
    train_pred=trainPred.numpy(),
    val_pred=valPred.numpy(),
    test_pred=testPred.numpy(),
    train_true=trainY.numpy(),
    val_true=valY.numpy(),
    test_true=testY.numpy(),
    metrics={
        'train': {'mae.csv': train_mae, 'rmse': train_rmse, 'mape': train_mape},
        'val': {'mae.csv': val_mae, 'rmse': val_rmse, 'mape': val_mape},
        'test': {'mae.csv': test_mae, 'rmse': test_rmse, 'mape': test_mape}
    }
)
print(f"\nPredictions saved to {results_dir}")

print(f"\n🎉 All results saved to: {save_dir}")
print(f"   - Training history: {save_dir}/training_history.csv")
print(f"   - Training summary: {save_dir}/training_summary.csv")
print(f"   - Predictions: {save_dir}/predictions/{dataset_name}_predictions.npz")
