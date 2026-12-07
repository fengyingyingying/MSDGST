"""
train.py
    * 多通道预测 (flow + speed): 路径规划的动态边代价需要预测车速,
      故 load_pems 改为读多通道, out_dim 自动等于预测通道数。
    * 从 adj.npy 构造路网 (RoadNetwork): 邻接的每条边 => 路网边,
      边静态特征 C11~C14 用可复现占位 (无真实路网元数据时的兜底)。
    * 可学习 AHP 代价 (LearnableAHPCost): 以 AHP 特征值法权重为初值,
      预测端与参考端均屏蔽 C13, 七个有效指标统一归一化, 避免距离重复计费。
    * joint 损失: loss = alpha * 预测masked_huber + beta * 规划planning_loss。
    * 正式 v4 协议: 训练集固定 Min-Max 边代价归一化、固定评测种子、输入指纹、
      正确图方向与残差初始化, 保存完整实验元数据/模型 ckpt。
    * 注意: v4 的结果不能与 v3 结果直接混在同一论文实验表内。

用法:
    python train.py --data ./data/PEMS04/PEMS04.npz --adj ./data/PEMS04/adj_pems04.npy \
                    --model B --num_nodes 307 --save_dir ./runs/pems04_joint
"""

import argparse
import json
import csv
import math
import heapq
import hashlib
import random
import platform
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from model import HybridSTGNN

PROTOCOL_ID = "joint_v4.0_fixed_train_norm_c13_aligned_eval_seed"
AHP_DISABLED_INDICES = (2,)  # C13 长度不在综合指标内，A* 后续使用物理距离相乘


# ======================================================================
# P0-2: 数据集 token 识别 (用于 save_dir vs --data 一致性守卫)
# ======================================================================
DS_TOKENS = ["PEMS03", "PEMS04", "PEMS07", "PEMS08", "METR-LA", "PEMS-BAY"]


def _dataset_token(path_str):
    """从路径里抽出数据集 token; 认不出返回 None。"""
    s = str(path_str).upper().replace("\\", "/")
    for t in DS_TOKENS:
        if t in s:
            return t
    return None


# ======================================================================
# 归一化 (分通道)
# ======================================================================
class ZScoreScaler:
    """分通道 Z-score。mean/std 形状 (C,), 只对被预测的通道做归一化。"""
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse(self, x):
        return x * self.std + self.mean


# ======================================================================
# masked 指标 (在反归一化真实尺度上计算, 支持多通道)
# ======================================================================
def _make_mask(true, null_val):
    if null_val is None:
        mask = torch.ones_like(true)
    else:
        mask = (true != null_val).float()
    mask = mask / mask.mean().clamp(min=1e-6)
    return torch.nan_to_num(mask)

def masked_mae(pred, true, null_val=0.0):
    mask = _make_mask(true, null_val)
    loss = torch.abs(pred - true) * mask
    return torch.nan_to_num(loss).mean()

def masked_huber(pred, true, delta=1.0, null_val=0.0):
    mask = _make_mask(true, null_val)
    err = pred - true
    abs_e = err.abs()
    quad = torch.minimum(abs_e, torch.tensor(delta, device=pred.device))
    lin = abs_e - quad
    loss = (0.5 * quad ** 2 + delta * lin) * mask
    return torch.nan_to_num(loss).mean()

def masked_rmse(pred, true, null_val=0.0):
    mask = _make_mask(true, null_val)
    loss = (pred - true) ** 2 * mask
    return torch.sqrt(torch.nan_to_num(loss).mean())

def masked_mape(pred, true, null_val=0.0, min_true=1.0):
    """
    null_val : 真实值等于此值时不参与计算（通常为 0）
    min_true : 真实值绝对值小于此阈值时也不参与计算，防止 MAPE 爆炸
               flow 建议 1.0（辆），speed 建议 1.0（mph/kph）
    """
    # mask1: 排除 null_val（通常是填充的 0）
    if null_val is None:
        mask1 = torch.ones_like(true)
    else:
        mask1 = (true != null_val).float()

    # mask2: 排除真实值过小的点（防止 MAPE 分母爆炸）
    mask2 = (true.abs() >= min_true).float()

    mask = mask1 * mask2
    denom = mask.mean().clamp(min=1e-6)
    mask = mask / denom
    mask = torch.nan_to_num(mask)

    loss = (torch.abs(pred - true) / true.abs().clamp(min=min_true)) * mask
    return torch.nan_to_num(loss).mean()


# ======================================================================
# 数据集构造 (多通道)
# ======================================================================
def add_time_of_day(data, steps_per_day=288):
    """data: (T, N, C) -> (T, N, C+1): 追加 time-of-day 特征。"""
    T, N, _ = data.shape
    tod = (np.arange(T) % steps_per_day) / steps_per_day
    tod = np.tile(tod.reshape(T, 1, 1), (1, N, 1))
    return np.concatenate([data, tod], axis=-1)

def build_samples(data, pred_channels, in_len=12, out_len=12):
    """
    滑窗切样本。
    data:  (T, N, C_all)   含被预测通道 + time-of-day
    pred_channels: 被预测通道在 C_all 里的下标 (归一化后为前 C_pred 个)
    X: (num, in_len, N, C_all)
    Y: (num, out_len, N, len(pred_channels))
    """
    T = data.shape[0]
    X, Y = [], []
    for i in range(T - in_len - out_len + 1):
        X.append(data[i:i + in_len])
        Y.append(data[i + in_len:i + in_len + out_len][:, :, pred_channels])
    return np.stack(X), np.stack(Y)

def _causal_fill_partition(part, fallback):
    """分区内、按节点逐时间前向填充；分区开头使用训练集常数，不使用未来观测。"""
    T, N, C = part.shape
    part = part.copy()
    for c in range(C):
        for j in range(N):
            series = part[:, j, c]
            previous = float(fallback[c])
            for t in range(T):
                if np.isfinite(series[t]):
                    previous = float(series[t])
                else:
                    series[t] = previous
    return part


def load_pems(npz_path, pred_channels, in_len=12, out_len=12,
              steps_per_day=288, speed_min_valid=1.0):
    """严格按时间 6:2:2 分区，使用因果填补，并仅由训练集拟合统计量。"""
    with np.load(npz_path) as npz:
        key = 'data' if 'data' in npz else list(npz.keys())[0]
        raw_full = npz[key].astype(np.float32)
    if raw_full.ndim == 2:
        raw_full = raw_full[..., None]
    if raw_full.ndim != 3:
        raise ValueError(f"数据须为 (T,N,C)，实际 {raw_full.shape}")
    T, N, C_raw = raw_full.shape
    if len(pred_channels) == 0 or len(set(pred_channels)) != len(pred_channels):
        raise ValueError("--pred_channels 必须非空且不可重复")
    if any(c < 0 or c >= C_raw for c in pred_channels):
        raise ValueError(f"预测通道 {pred_channels} 越界，原数据有 {C_raw} 个通道")
    tr_e, va_e = int(T * 0.6), int(T * 0.8)
    if min(tr_e, va_e - tr_e, T - va_e) < in_len + out_len:
        raise ValueError("数据分区太短，无法构建指定的历史与预测窗口")
    raw = raw_full[..., list(pred_channels)].copy()
    C_pred = len(pred_channels)
    speed_local_idx = pred_channels.index(2) if 2 in pred_channels else None
    flow_local_idx = pred_channels.index(0) if 0 in pred_channels else None
    # 阈值清理在划分前只标记缺失，不做任何跨分区时间插值。
    if speed_local_idx is not None:
        speed = raw[..., speed_local_idx]
        speed[~np.isfinite(speed) | (speed < speed_min_valid)] = np.nan
    raw[~np.isfinite(raw)] = np.nan
    # 仅从训练区间有效观测估计缺失填补常数，避免读取未来分区。
    fallback = []
    for ci in range(C_pred):
        values = raw[:tr_e, :, ci]
        finite = values[np.isfinite(values)]
        fallback.append(float(np.median(finite)) if len(finite) else
                        float(speed_min_valid if ci == speed_local_idx else 0.0))
    for a, b in [(0, tr_e), (tr_e, va_e), (va_e, T)]:
        raw[a:b] = _causal_fill_partition(raw[a:b], fallback)

    train_raw = raw[:tr_e]
    node_stats = None
    if flow_local_idx is not None and speed_local_idx is not None:
        ffs = np.percentile(train_raw[..., speed_local_idx], 95, axis=0)
        cap = np.percentile(train_raw[..., flow_local_idx], 95, axis=0)
        node_stats = {'ff_speed': ffs.astype(np.float32),
                      'cap_flow': cap.astype(np.float32)}
    # 边的端点均值一定落在训练节点值的总体范围内：以训练节点取值
    # 固定 Min-Max 分母，训练/验证/测试/预测/真值都用同一组常数。
    def _bounds(ci):
        if ci is None:
            return None
        v = train_raw[..., ci]
        return [float(v.min()), float(v.max())]
    cost_norm_stats = {'flow': _bounds(flow_local_idx),
                       'speed': _bounds(speed_local_idx),
                       'source': 'training_nodes_cleaned_causal_v4',
                       'clip': True}
    mean = train_raw.reshape(-1, C_pred).mean(axis=0).astype(np.float32)
    std = train_raw.reshape(-1, C_pred).std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std)
    scaler = ZScoreScaler(mean, std)
    raw = add_time_of_day(raw, steps_per_day)
    norm = raw.copy()
    norm[..., :C_pred] = (raw[..., :C_pred] - mean) / std
    norm = np.nan_to_num(norm, nan=0.0, posinf=0.0, neginf=0.0)

    def split(a, b):
        return build_samples(norm[a:b], list(range(C_pred)), in_len, out_len)
    Xtr, Ytr = split(0, tr_e)
    Xva, Yva = split(tr_e, va_e)
    Xte, Yte = split(va_e, T)
    print(f"  数据 (T,N,Craw)={raw_full.shape}; 分区={tr_e}/{va_e-tr_e}/{T-va_e}")
    print(f"  训练集 Z-score mean={mean.tolist()} std={std.tolist()}")
    print(f"  固定代价归一化参数={cost_norm_stats}")
    return (Xtr,Ytr),(Xva,Yva),(Xte,Yte),scaler,raw.shape[-1],C_pred,node_stats,cost_norm_stats


# ======================================================================
# 邻接支撑矩阵 (双向随机游走) + 路网构造
# ======================================================================
def _validate_adjacency(adj, num_nodes):
    if adj.shape != (num_nodes, num_nodes):
        raise ValueError(f"邻接矩阵 shape={adj.shape}, 但 --num_nodes={num_nodes}")
    if not np.isfinite(adj).all() or (adj < 0).any():
        raise ValueError("邻接矩阵含负值/非有限值，不能构造概率传播支持")
    if not np.any(adj > 0):
        raise ValueError("邻接矩阵没有非零连接，不可用虚构链式道路替代")


def build_supports(adj_path, num_nodes, device):
    if adj_path is None:
        return []
    A = np.load(adj_path).astype(np.float32)
    _validate_adjacency(A, num_nodes)
    A = A + np.eye(num_nodes, dtype=np.float32)

    def rw_norm(m):
        d = m.sum(1)
        d_inv = np.where(d > 0, 1.0 / d, 0.0)
        return (np.diag(d_inv) @ m).astype(np.float32)

    fwd = torch.tensor(rw_norm(A), device=device)
    bwd = torch.tensor(rw_norm(A.T), device=device)
    return [fwd, bwd]


class RoadNetwork:
    """从邻接矩阵构造路网: 每条 (u,v) 边成为一条路网边。"""
    def __init__(self, edge_index, edge_static, num_nodes, edge_length=None):
        self.num_nodes = num_nodes
        self.edge_index = edge_index                 # (2, E) long
        self.edge_static_features = edge_static      # (E, 4) float
        # edge_length: (E,) float, 边的物理长度 (米). 来自 distance.csv;
        # 若无则为 None (A* 退化为纯 AHP 代价 + 跳数启发式)
        self.edge_length = edge_length


def load_distance_csv(dist_path, num_nodes):
    """
    读取 PEMS 的 distance.csv (列: from, to, cost/distance)。
    返回 dict: {(min(u,v), max(u,v)): 距离}  —— 无向, 键规范化为小编号在前。
    容错: 自动识别有无表头; 列名兼容 from/to/cost 或 from/to/distance。
    """
    import csv as _csv
    dmap = {}
    with open(dist_path, 'r', encoding='utf-8') as f:
        reader = _csv.reader(f)
        rows = list(reader)
    if not rows:
        return dmap
    # 判断首行是否表头 (含非数字)
    start = 0
    try:
        float(rows[0][0]); float(rows[0][1]); float(rows[0][2])
    except (ValueError, IndexError):
        start = 1                                    # 首行是表头, 跳过
    for r in rows[start:]:
        if len(r) < 3:
            continue
        try:
            u, v, d = int(float(r[0])), int(float(r[1])), float(r[2])
        except ValueError:
            continue
        if u < 0 or v < 0 or u >= num_nodes or v >= num_nodes or u == v or not np.isfinite(d) or d <= 0:
            continue
        key = (min(u, v), max(u, v))
        # 若同一对出现多次 (双向各一行), 取较小距离 (通常相同)
        if key not in dmap or d < dmap[key]:
            dmap[key] = d
    return dmap


def build_road_network(adj_path, num_nodes, device, seed=42, dist_path=None,
                      node_stats=None, strict_protocol=True, min_distance_coverage=0.90):
    """
    从 adj 上三角提取无向边; 边静态特征 C11~C14 用可复现占位。
    若提供 dist_path (distance.csv), 则边长 (C13/A*用) 取真实距离,
    并同步写入静态特征的长度列 (index 2)。
    真实项目应替换为完整路网 GIS 元数据。
    """
    if adj_path is None:
        if strict_protocol:
            raise ValueError("正式协议要求提供 --adj；不能以链式拓扑作为实际路网")
        us = list(range(num_nodes - 1))
        vs = list(range(1, num_nodes))
    else:
        A = np.load(adj_path).astype(np.float32)
        _validate_adjacency(A, num_nodes)
        iu, iv = np.where(np.triu(A, k=1) > 0)
        if len(iu) == 0:
            if strict_protocol:
                raise ValueError("上三角没有可用于无向路网的边：请核对邻接矩阵方向")
            iu = np.arange(num_nodes - 1)
            iv = np.arange(1, num_nodes)
        us, vs = iu.tolist(), iv.tolist()

    edge_index = torch.tensor([us, vs], dtype=torch.long, device=device)
    E = edge_index.size(1)

    rng = np.random.default_rng(seed)
    if node_stats is not None:
        # -- P0-1: 静态指标数据派生 (训练集 95 分位, 无泄漏), 不再随机占位 --
        ffs = np.nan_to_num(node_stats['ff_speed']).astype(np.float64)   # (N,) km/h
        cap = np.nan_to_num(node_stats['cap_flow']).astype(np.float64)   # (N,) veh
        e_ffs = (ffs[us] + ffs[vs]) / 2.0                                 # (E,)
        e_cap = (cap[us] + cap[vs]) / 2.0                                 # (E,)
        # C11 道路等级 1..4 (越大越好): 自由流车速分箱
        grade = np.clip(np.digitize(e_ffs, [30.0, 50.0, 70.0]) + 1, 1, 4).astype(np.float32)
        # C12 车道/通行能力 2/4/6 (越多越好): 通行能力三分位
        _q33 = float(np.nanpercentile(e_cap, 33)) if e_cap.size else 0.0
        _q66 = float(np.nanpercentile(e_cap, 66)) if e_cap.size else 0.0
        lanes = np.where(e_cap < _q33, 2.0, np.where(e_cap < _q66, 4.0, 6.0)).astype(np.float32)
        # C14 限速 (越大越好): 自由流车速连续值
        limit = e_ffs.astype(np.float32)
        length = rng.uniform(0.5, 5.0, size=E).astype(np.float32)        # 无 distance.csv 时兜底
        _static_src = "数据派生(训练集95分位)"
    else:
        grade = rng.choice([1, 2, 3, 4], size=E).astype(np.float32)
        lanes = rng.choice([2, 4, 6], size=E).astype(np.float32)
        length = rng.uniform(0.5, 5.0, size=E).astype(np.float32)
        limit = rng.choice([40, 60, 80, 100], size=E).astype(np.float32)
        _static_src = "随机占位"

    # ── 若有 distance.csv: 用真实边长覆盖占位长度 ──
    edge_length = None
    if strict_protocol and dist_path is None:
        raise ValueError("正式协议须提供 --dist 的真实道路长度；调试可传 --strict_protocol 0")
    if dist_path is not None:
        dmap = load_distance_csv(dist_path, num_nodes)
        real_len = np.zeros(E, dtype=np.float32)
        n_hit = 0
        # 该边在 distance.csv 里缺失时的兜底: 用命中边的中位数
        hits = [dmap[(min(int(us[e]), int(vs[e])), max(int(us[e]), int(vs[e])))]
                for e in range(E)
                if (min(int(us[e]), int(vs[e])), max(int(us[e]), int(vs[e]))) in dmap]
        if strict_protocol and len(hits) / max(E, 1) < min_distance_coverage:
            raise ValueError(f"distance.csv 与 adj.npy 距离覆盖率 {len(hits)}/{E}={len(hits)/max(E,1):.1%}，"
                             f"低于 --min_distance_coverage={min_distance_coverage:.1%}；"
                             "请确认两个文件的节点索引使用同一套0..N-1编号")
        fill = float(np.median(hits)) if hits else 1.0
        for e in range(E):
            key = (min(int(us[e]), int(vs[e])), max(int(us[e]), int(vs[e])))
            if key in dmap:
                real_len[e] = dmap[key]; n_hit += 1
            else:
                real_len[e] = fill
        length = real_len                            # 覆盖占位长度
        edge_length = torch.tensor(real_len, dtype=torch.float32, device=device)
        print(f"  [距离匹配] {n_hit}/{E} = {n_hit/max(E,1):.1%}; 缺失边用有效距离中位数填充")
        print(f"  distance.csv: {len(dmap)} 条距离记录, "
              f"匹配到 {n_hit}/{E} 条边 (缺失用中位数 {fill:.1f} 填充)")

    edge_static = torch.tensor(
        np.stack([grade, lanes, length, limit], axis=1),
        dtype=torch.float32, device=device)

    note = "边长来自 distance.csv" if edge_length is not None else "边长为占位值"
    print(f"  RoadNetwork: {num_nodes} nodes, {E} edges "
          f"(等级/车道/限速: {_static_src}, {note})")
    road = RoadNetwork(edge_index, edge_static, num_nodes, edge_length)
    road.distance_coverage = n_hit / E if dist_path is not None and E else 0.0
    road.static_source = _static_src
    return road


# ======================================================================
# AHP: 判断矩阵 + 特征值法 (内联自 ahp_path_planning.py)
# ======================================================================
A_L1 = np.array([[1.0, 1/3], [3.0, 1.0]])
A_B1 = np.array([
    [1.0, 3.0, 2.0, 3.0],
    [1/3, 1.0, 1/2, 2.0],
    [1/2, 2.0, 1.0, 2.0],
    [1/3, 1/2, 1/2, 1.0],
])
A_B2 = np.array([
    [1.0, 1/3, 1/4, 1/3],
    [3.0, 1.0, 1/2, 1.0],
    [4.0, 2.0, 1.0, 2.0],
    [3.0, 1.0, 1/2, 1.0],
])
RI_TABLE = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12,
            6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}
AHP_NAMES = ["C11", "C12", "C13", "C14", "C21", "C22", "C23", "C24"]


def ahp_solve(A):
    n = A.shape[0]
    eigvals, eigvecs = np.linalg.eig(A)
    idx = int(np.argmax(eigvals.real))
    lam = float(eigvals[idx].real)
    w = eigvecs[:, idx].real
    w = w / w.sum()
    CI = (lam - n) / (n - 1) if n > 1 else 0.0
    RI = RI_TABLE.get(n, 1.49)
    CR = CI / RI if RI > 0 else 0.0
    return {"weights": w, "lambda_max": lam, "CI": CI, "RI": RI, "CR": CR}


def get_initial_ahp_weights():
    r1, rb1, rb2 = ahp_solve(A_L1), ahp_solve(A_B1), ahp_solve(A_B2)
    w = np.concatenate([r1['weights'][0] * rb1['weights'],
                        r1['weights'][1] * rb2['weights']])
    consistency = {"CR_L1": r1['CR'], "CR_B1": rb1['CR'], "CR_B2": rb2['CR']}
    return w, consistency


# ======================================================================
# 可学习 AHP 代价
# ======================================================================
def make_effective_ahp_weights(initial_weights, disabled_indices=AHP_DISABLED_INDICES):
    """预测/监督一致的七项权重：C13归零，其余按原AHP比例重新归一化。"""
    w = np.asarray(initial_weights, dtype=np.float64).copy()
    for idx in disabled_indices:
        w[idx] = 0.0
    if not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError("AHP有效权重异常")
    return (w / w.sum()).astype(np.float32)


class LearnableAHPCost(nn.Module):
    def __init__(self, init_weights, disabled_indices=None):
        super().__init__()
        w = torch.tensor(init_weights, dtype=torch.float32)
        self.logits = nn.Parameter(torch.log(torch.clamp(w, min=1e-6)))
        mask = torch.ones_like(w)
        if disabled_indices:
            for i in disabled_indices:
                mask[i] = 0.0
        self.register_buffer("mask", mask)
        ref = (w * mask) / (w * mask).sum().clamp(min=1e-9)
        self.register_buffer("reference_weights", ref)

    def get_weights(self):
        masked = torch.where(self.mask > 0, self.logits,
                             torch.full_like(self.logits, float("-inf")))
        return F.softmax(masked, dim=-1)

    def forward(self, edge_indicator_costs):
        return (edge_indicator_costs * self.get_weights()).sum(dim=-1)


# ======================================================================
# 从预测派生边代价 (静态 + 动态)
# ======================================================================
def edge_static_costs(edge_static, batch_size, device):
    es = edge_static.to(device).float()
    e_min = es.amin(dim=0, keepdim=True)
    e_max = es.amax(dim=0, keepdim=True)
    n = (es - e_min) / (e_max - e_min).clamp(min=1e-6)
    cost = n.clone()
    cost[:, 0] = 1.0 - n[:, 0]   # C11 道路等级: 越高越好
    cost[:, 1] = 1.0 - n[:, 1]   # C12 车道数: 越多越好
    # C13 路段长度: 越短越好 -> 直接 n
    cost[:, 3] = 1.0 - n[:, 3]   # C14 限速: 越高越好
    return cost.unsqueeze(0).expand(batch_size, -1, -1)


def edge_dynamic_costs(y_pred, edge_index, flow_idx, speed_idx,
                       free_flow_speed=80.0, incident_mask=None,
                       norm_stats=None):
    """固定训练区间Min-Max: 同一批输入/真实值/推理使用同一上下界。"""
    if norm_stats is None:
        raise ValueError("joint_v4 正式协议必须显式传入训练集 norm_stats")
    yt = y_pred.mean(dim=1)
    flow = yt[..., flow_idx] if flow_idx is not None else torch.zeros_like(yt[..., 0])
    speed = (yt[..., speed_idx] if speed_idx is not None else
             torch.full_like(flow, free_flow_speed))
    u, v = edge_index[0], edge_index[1]
    edge_flow = (flow[:, u] + flow[:, v]) / 2.0
    edge_speed = (speed[:, u] + speed[:, v]) / 2.0
    congestion = (1.0 - edge_speed / free_flow_speed).clamp(0.0, 1.0)
    if incident_mask is not None:
        incident = incident_mask.to(y_pred.device).float()
    else:
        incident = torch.zeros_like(congestion)

    def fixed_cost(x, bounds, smaller_better=True):
        if bounds is None:
            raise ValueError("缺少对应预测通道的训练边界；请同时预测Flow与Speed")
        low, high = map(float, bounds)
        if high - low < 1e-8:
            return torch.zeros_like(x)
        z = ((x - low) / (high - low)).clamp(0.0, 1.0)
        return z if smaller_better else 1.0 - z

    c21 = fixed_cost(edge_flow, norm_stats['flow'])
    c22 = fixed_cost(edge_speed, norm_stats['speed'], smaller_better=False)
    return torch.stack([c21, c22, congestion, incident], dim=-1)


def planning_loss(pred_cost, true_cost):
    """MSE + (1 - 排序相关): 边代价既数值接近又排序一致。"""
    mse = F.mse_loss(pred_cost, true_cost)
    p = pred_cost - pred_cost.mean(dim=-1, keepdim=True)
    t = true_cost - true_cost.mean(dim=-1, keepdim=True)
    corr = (p * t).sum(dim=-1) / (p.norm(dim=-1) * t.norm(dim=-1) + 1e-6)
    return mse + 0.5 * (1.0 - corr).mean()


def make_true_cost(y_true_unnorm, road, ahp_reference_w, flow_idx, speed_idx,
                   free_flow_speed, incident_mask=None, norm_stats=None):
    """真值端使用与预测端一致的七项启用掩码/归一化权重。"""
    B = y_true_unnorm.size(0)
    device = y_true_unnorm.device
    c_static = edge_static_costs(road.edge_static_features, B, device)
    c_dyn = edge_dynamic_costs(y_true_unnorm, road.edge_index,
                               flow_idx, speed_idx, free_flow_speed,
                               incident_mask, norm_stats=norm_stats)
    feats = torch.cat([c_static, c_dyn], dim=-1)
    w = torch.as_tensor(ahp_reference_w, dtype=torch.float32, device=device)
    return (feats * w).sum(dim=-1)


# ======================================================================
# 评测 (预测指标; 逐通道 + 逐 horizon)
# ======================================================================
def evaluate(model, loader, scaler, device, horizon, channel_names):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.float().to(device)
            y = y.float().to(device)
            out = model(x)                            # (B,H,N,C_pred) 归一化
            preds.append(out.cpu()); trues.append(y.cpu())
    mean = torch.as_tensor(scaler.mean).float()
    std = torch.as_tensor(scaler.std).float()
    pred = torch.cat(preds) * std + mean
    true = torch.cat(trues) * std + mean

    overall = (masked_mae(pred, true).item(),
               masked_rmse(pred, true).item(),
               masked_mape(pred, true, min_true=1.0).item() * 100)

    per_ch = {}
    for c, name in enumerate(channel_names):
        p, t = pred[..., c], true[..., c]
        per_ch[name] = (masked_mae(p, t).item(),
                        masked_rmse(p, t).item(),
                        masked_mape(p, t, min_true=1.0).item() * 100)

    per_h = {}
    for h in range(horizon):
        p, t = pred[:, h, :, 0], true[:, h, :, 0]
        per_h[h] = (masked_mae(p, t).item(),
                    masked_rmse(p, t).item(),
                    masked_mape(p, t, min_true=1.0).item() * 100)
    return overall, per_ch, per_h


# ======================================================================
# 路径规划评测: 边代价拟合 + A* regret
# ======================================================================
def _hops_to_target(graph, dst, num_nodes):
    """
    反向 BFS: 预计算每个节点到 dst 的 "最少跳数" (无向图, 按边数).
    O(V+E), 每个 dst 只需算一次, 供该 dst 下所有起点的 A* 复用.
    不可达节点跳数为 inf.
    """
    hops = [float('inf')] * num_nodes
    hops[dst] = 0
    q = [dst]
    head = 0
    while head < len(q):
        u = q[head]; head += 1
        for v, _ in graph[u]:            # 无向图, graph 双向, 直接沿边反向展开
            if hops[v] == float('inf'):
                hops[v] = hops[u] + 1
                q.append(v)
    return hops


def _astar(graph, src, dst, num_nodes, hops, min_step_cost):
    """
    A* 最短路 (混合边权 = AHP代价 x 边长 意义下).
    返回 (cost, path): 最小累计成本 与 节点路径 [src,...,dst]。
    不可达时返回 (inf, None)。

    启发式 h(n) = hops[n] * min_step_cost, 其中
        min_step_cost = 全图最小边成本 = min_e (ahp_cost_e * length_e)
        - 到 dst 至少还要走 hops[n] 跳, 每跳成本 >= 全图最小边成本;
        - 故 h(n) 不高估真实剩余成本 => admissible => 保证最优 (与 Dijkstra 同解).
        - 边权是 "AHP归一化代价 x 物理边长(米)" 的混合量; 节点若无坐标,
          用 "剩余跳数 x 最小边成本" 作为可得的 admissible 下界.
          (若有传感器坐标, 可替换为 ahp_min x 大圆直线距离, 下界更紧.)
        - min_step_cost 若为 0 (某边成本为 0), h 恒 0, A* 退化回 Dijkstra, 仍正确.
    """
    INF = float('inf')
    g_cost = [INF] * num_nodes           # 起点到 n 的已知最小成本
    parent = [-1] * num_nodes            # 回溯路径用
    g_cost[src] = 0.0
    h0 = (hops[src] * min_step_cost) if hops[src] != INF else INF
    pq = [(h0, 0.0, src)]                # (f = g + h, g, node)
    while pq:
        f, gc, u = heapq.heappop(pq)
        if u == dst:
            # 回溯路径
            path = [dst]
            while path[-1] != src:
                path.append(parent[path[-1]])
            return gc, list(reversed(path))
        if gc > g_cost[u]:
            continue
        for v, w in graph[u]:
            ng = gc + w
            if ng < g_cost[v]:
                g_cost[v] = ng
                parent[v] = u
                hv = hops[v]
                if hv == INF:            # 到不了 dst 的节点不必入队
                    continue
                heapq.heappush(pq, (ng + hv * min_step_cost, ng, v))
    return INF, None


def _path_cost_on(edge_weight_lookup, path):
    """
    把一条给定路径 [n0, n1, ..., nk] 放到指定边权字典上累加真实成本。
    edge_weight_lookup: {(u,v): w} 双向都要有键。
    返回该路径的总成本; 若某段边缺失 (理论不该发生) 返回 inf。
    """
    total = 0.0
    for a, b in zip(path[:-1], path[1:]):
        w = edge_weight_lookup.get((a, b))
        if w is None:
            return float('inf')
        total += w
    return total



def evaluate_planning(model, loader, planner, road, scaler, device,
                      flow_idx, speed_idx, free_flow_speed, ahp_reference_w,
                      num_od_pairs=20, num_eval_samples=128, seed=2026,
                      norm_stats=None, incident_ratio=0.0):
    """v4 规划评测：固定 eval_seed 采样OD与样本，固定训练集代价归一化；
    同一数据集可在不同训练种子、batch size 下使用相同路径评测集。
    n_pairs 是过滤后的有效数，不承诺等于配置乘积；两者均输出。
    """
    model.eval(); planner.eval()
    edge_index = road.edge_index
    u_np = edge_index[0].cpu().numpy()
    v_np = edge_index[1].cpu().numpy()
    N = road.num_nodes
    E = len(u_np)
    mean_t = torch.as_tensor(scaler.mean).float().to(device)
    std_t = torch.as_tensor(scaler.std).float().to(device)

    # 边长 (米): 有 distance.csv 时为真实值, 否则退化为全 1 (纯 AHP 代价)
    if road.edge_length is not None:
        edge_len_np = road.edge_length.cpu().numpy().astype(np.float64)
    else:
        edge_len_np = np.ones(E, dtype=np.float64)
    min_len = float(edge_len_np.min()) if edge_len_np.size else 1.0

    def build_graph(costs):
        """边权 = AHP综合代价 x 物理边长 (混合成本)。"""
        g = [[] for _ in range(N)]
        for e in range(E):
            a, b = int(u_np[e]), int(v_np[e])
            w = float(costs[e]) * edge_len_np[e]     # ← 混合边权
            g[a].append((b, w)); g[b].append((a, w))
        return g

    if norm_stats is None:
        raise ValueError("评测缺少训练集固定归一化参数")
    # ---- 1) 固定 OD 对 (独立 eval_seed；同一数据集跨模型使用相同OD) ----
    g_topo = build_graph(np.ones(E, dtype=np.float64))   # 单位权 => 纯拓扑
    rng_od = np.random.default_rng(seed)
    od_pairs = []
    od_seen = set()
    hops_cache = {}                                      # dst -> 拓扑跳数 (与样本/边权无关)
    attempts = 0
    while len(od_pairs) < num_od_pairs and attempts < num_od_pairs * 200:
        s, d = int(rng_od.integers(N)), int(rng_od.integers(N))
        attempts += 1
        if s == d or (s, d) in od_seen:
            continue
        if d not in hops_cache:
            hops_cache[d] = _hops_to_target(g_topo, d, N)
        if np.isfinite(hops_cache[d][s]):                # s 可达 d
            od_pairs.append((s, d))
            od_seen.add((s, d))

    # ---- 2) 单遍前向: 收集全部样本反归一化预测/真值 (按样本顺序, 与 batch 无关) ----
    # 边动态代价 edge_dynamic_costs 的归一化是按 batch 取 min/max; 若逐 batch 算代价,
    # 不同 batch_size => 不同归一化 => plan_mse/regret 仍随 batch 漂移. 故先收集全部
    # 样本, 再一次性在全测试集上算代价 (归一化用全集 min/max), 使所有规划指标与
    # batch size 完全解耦. 代价计算放 CPU (省显存), 仅 planner 前向 (学习权重) 上 GPU.
    edge_index_cpu = edge_index.cpu()
    es_cpu = road.edge_static_features.cpu()
    pr_all, tr_all = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.float().to(device); y = y.float().to(device)
            out = model(x)                                # (B,H,N,C_pred) 归一化
            pr_all.append((out * std_t + mean_t).cpu())   # 反归一化, 留 CPU
            tr_all.append((y * std_t + mean_t).cpu())
        pred_real = torch.cat(pr_all, dim=0) if pr_all else torch.empty(0)
        true_real = torch.cat(tr_all, dim=0) if tr_all else torch.empty(0)
        M = pred_real.size(0)
        if M == 0:                                        # 空测试集兜底
            return {'plan_mse': float('nan'), 'plan_corr': float('nan'),
                    'mean_relative_regret': 0.0, 'median_relative_regret': 0.0,
                    'max_relative_regret': 0.0, 'optimal_hit_rate': 0.0,
                    'n_pairs': 0, 'neg_regret_rate': 0.0}

        # ---- 2b) 固定训练集边界，不再根据测试集极值重新计算归一化 ----
        eval_incident = None
        if incident_ratio > 0:
            rng_inc = np.random.default_rng(seed + 2)
            eval_incident = torch.from_numpy(
                (rng_inc.random((M, E)) < incident_ratio).astype(np.float32))
        c_static = edge_static_costs(es_cpu, M, 'cpu')               # (M,E,4)
        c_dyn_p = edge_dynamic_costs(pred_real, edge_index_cpu,
                                     flow_idx, speed_idx, free_flow_speed,
                                     eval_incident, norm_stats=norm_stats)  # (M,E,4)
        feats_p = torch.cat([c_static, c_dyn_p], dim=-1)             # (M,E,8)
        pred_cost = planner(feats_p.to(device)).cpu()               # (M,E) 学习权重
        c_dyn_t = edge_dynamic_costs(true_real, edge_index_cpu,
                                     flow_idx, speed_idx, free_flow_speed,
                                     eval_incident, norm_stats=norm_stats)
        feats_t = torch.cat([c_static, c_dyn_t], dim=-1)
        w_cpu = torch.as_tensor(ahp_reference_w, dtype=torch.float32)
        true_cost = (feats_t * w_cpu).sum(-1)                       # (M,E) 初始AHP权重

        plan_mse = F.mse_loss(pred_cost, true_cost).item()
        p = pred_cost - pred_cost.mean(dim=-1, keepdim=True)
        t = true_cost - true_cost.mean(dim=-1, keepdim=True)
        plan_corr = ((p * t).sum(-1) / (p.norm(dim=-1) * t.norm(dim=-1) + 1e-6)).mean().item()

        all_pc = pred_cost.numpy()                                  # (M, E)
        all_tc = true_cost.numpy()

    # ---- 3) 固定评测样本子集 (seeded, 与 batch size 无关) ----
    rng_s = np.random.default_rng(seed + 1)
    n_eval = min(num_eval_samples, M)
    sel_idx = np.sort(rng_s.choice(M, size=n_eval, replace=False)) if n_eval > 0 else np.array([], dtype=int)

    # ---- 4) 在固定 (样本 × OD) 集合上算 regret ----
    regrets = []
    for idx in sel_idx:
        pc = all_pc[idx]
        tc = all_tc[idx]
        g_pred, g_true = build_graph(pc), build_graph(tc)

        # 真代价边权查找字典 (双向), 用于把预测选出的路径放回真代价图重算成本
        true_w_lookup = {}
        for e in range(E):
            a, b = int(u_np[e]), int(v_np[e])
            w = float(tc[e]) * edge_len_np[e]
            true_w_lookup[(a, b)] = w
            true_w_lookup[(b, a)] = w

        # A* 启发式下界系数 = 全图最小边成本 = min(AHP代价) x min(边长)
        min_step_pred = max(float(pc.min()) if pc.size else 0.0, 0.0) * min_len
        min_step_true = max(float(tc.min()) if tc.size else 0.0, 0.0) * min_len

        for (s, d) in od_pairs:
            # 1) 真代价图上的最优成本 opt_cost (hops 拓扑, 已预计算)
            opt_cost, _ = _astar(g_true, s, d, N, hops_cache[d], min_step_true)
            if not np.isfinite(opt_cost) or opt_cost <= 1e-9:
                continue
            # 2) 用预测代价选出一条路径 path_pred
            _, path_pred = _astar(g_pred, s, d, N, hops_cache[d], min_step_pred)
            if path_pred is None:
                continue
            # 3) 把 path_pred 放回真代价图, 计算它的真实成本
            pred_path_true_cost = _path_cost_on(true_w_lookup, path_pred)
            if not np.isfinite(pred_path_true_cost):
                continue
            # 4) 严格 regret = (预测路径真实成本 - 最优成本) / 最优成本 >= 0
            reg = (pred_path_true_cost - opt_cost) / opt_cost
            regrets.append(max(reg, 0.0))    # 数值容差: 裁掉浮点级微小负值

    regrets = np.asarray(regrets, dtype=np.float64)
    # 健康检查: 严格口径下 regret 应几乎全部 >= 0 (仅浮点误差可能出现极小负值)
    neg_rate = float((regrets < -1e-9).mean()) if regrets.size else float('nan')
    return {
        'plan_mse': plan_mse,
        'plan_corr': plan_corr,
        'mean_relative_regret': float(regrets.mean()) if regrets.size else float('nan'),
        'median_relative_regret': float(np.median(regrets)) if regrets.size else float('nan'),
        'max_relative_regret': float(regrets.max()) if regrets.size else float('nan'),
        'optimal_hit_rate': float((regrets <= 1e-6).mean()) if regrets.size else float('nan'),  # 选到最优路的比例
        'n_pairs': int(len(regrets)),
        'n_pairs_requested': int(num_eval_samples * num_od_pairs),
        'n_samples_selected': int(len(sel_idx)),
        'n_od_pairs_selected': int(len(od_pairs)),
        'eval_seed': int(seed),
        'eval_incident_ratio': float(incident_ratio),
        'od_pairs': [list(pair) for pair in od_pairs],
        'sample_indices': sel_idx.tolist(),
        'neg_regret_rate': neg_rate,
    }


# ======================================================================
# 主流程
# ======================================================================
def _sha256(path):
    if path is None:
        return None
    dig = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            dig.update(block)
    return dig.hexdigest()


def _json_write(path, data):
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--adj', default=None)
    ap.add_argument('--dist', default=None,
                    help='distance.csv 路径 (列 from,to,distance). '
                         '提供后 A* 边权改为 AHP代价 x 真实边长。')
    ap.add_argument('--model', choices=['A', 'B'], default='B')
    ap.add_argument('--num_nodes', type=int, required=True, help='必须与PEMS节点维度及adj矩阵大小一致')
    ap.add_argument('--in_len', type=int, default=12)
    ap.add_argument('--horizon', type=int, default=12)
    ap.add_argument('--steps_per_day', type=int, default=288)
    ap.add_argument('--epochs', type=int, default=120)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--clip', type=float, default=5.0)
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--use_phase', type=int, default=1)
    ap.add_argument('--use_entropy_gain', type=int, default=1)
    ap.add_argument('--phase_gamma', type=float, default=0.15,
                    help='相位图 gamma 初值 (P0-4: 默认0.15, 原0.05; 调大让相位更生效)')
    ap.add_argument('--gain_range', type=float, default=0.5,
                    help='熵门控 gain 幅度 (P0-4: 默认0.5, 原0.3)')
    # 多通道 / 规划相关
    ap.add_argument('--pred_channels', type=int, nargs='+', default=[0, 2],
                    help='预测的原始通道下标 (PEMS04: 0=flow,1=occ,2=speed). '
                         '默认 [0,2] = flow+speed.')
    ap.add_argument('--free_flow_speed', type=float, default=80.0)
    ap.add_argument('--alpha', type=float, default=1.0, help='预测 loss 权重')
    ap.add_argument('--beta', type=float, default=1.0, help='规划 loss 权重')
    ap.add_argument('--lr_plan', type=float, default=5e-2, help='规划权重学习率')
    ap.add_argument('--incident_ratio', type=float, default=0.0,
                    help='随机事件 mask 比例 (0=不模拟事件)')
    ap.add_argument('--eval_od_pairs', type=int, default=20)
    ap.add_argument('--eval_samples', type=int, default=128,
                    help='规划 regret 评测的固定样本数 (与 batch size 无关, 保证跨 run 可比)')
    ap.add_argument('--train_eval_every', type=int, default=1,
                    help='每隔多少 epoch 评一次训练集指标 (<=0 关闭)')
    ap.add_argument('--eval_seed', type=int, default=2026,
                    help='独立于训练种子的评测采样种子，所有模型保持一致')
    ap.add_argument('--speed_min_valid', type=float, default=1.0,
                    help='原版本延续: 低于阈值的speed作为缺失，使用分区内因果前向填补')
    ap.add_argument('--strict_protocol', type=int, choices=[0,1], default=1,
                    help='1正式论文协议: 必须提供真实adj、dist; 0仅供非论文调试')
    ap.add_argument('--deterministic', type=int, choices=[0,1], default=1)
    ap.add_argument('--min_distance_coverage', type=float, default=0.90,
                    help='严格协议路网距离匹配率下限；不满足时终止，避免默默大量填补')
    ap.add_argument('--overwrite_run', type=int, choices=[0,1], default=0,
                    help='默认不允许覆盖已有运行目录')
    ap.add_argument('--save_dir', type=str, default='./runs/exp')
    args = ap.parse_args()

    if not 0.0 <= args.min_distance_coverage <= 1.0:
        raise SystemExit('--min_distance_coverage 必须在[0,1]')
    if not 0.0 <= args.incident_ratio <= 1.0:
        raise SystemExit('--incident_ratio 必须在[0,1]')
    if args.strict_protocol and (args.adj is None or args.dist is None):
        raise SystemExit("正式实验必须提供 --adj 和 --dist; 非论文调试可用 --strict_protocol 0")
    if args.strict_protocol and sorted(args.pred_channels) != [0, 2]:
        raise SystemExit("正式协议要求预测 Flow+Speed (--pred_channels 0 2)")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    save_dir = Path(args.save_dir)

    # -- P0-2 守卫: --data 与 --save_dir 数据集必须一致 (曾因不一致导致 results 错位) --
    _st = _dataset_token(args.save_dir)
    _dt = _dataset_token(args.data)
    if _st and _dt and _st != _dt:
        raise SystemExit(
            f"[P0-2 守卫] --data 指向 {_dt} 但 --save_dir 名含 {_st}。"
            f"曾因这种错位把结果写进错误文件夹。请让 --save_dir 与数据集一致, "
            f"或用不含数据集 token 的中性名。")

    if save_dir.exists() and any(save_dir.iterdir()) and not args.overwrite_run:
        raise SystemExit(f"拒绝覆盖非空目录 {save_dir}，请换 --save_dir；明确覆盖需 --overwrite_run 1")
    save_dir.mkdir(parents=True, exist_ok=True)
    args_config = vars(args).copy()
    args_config.update({'protocol_id': PROTOCOL_ID,
                        'data_sha256': _sha256(args.data),
                        'adj_sha256': _sha256(args.adj),
                        'dist_sha256': _sha256(args.dist),
                        'source_sha256': {
                            'train_A_12.py': _sha256(Path(__file__)),
                            'model_B_hybrid.py': _sha256(Path(__file__).with_name('model_B_hybrid.py'))},
                        'torch_version': torch.__version__,
                        'numpy_version': np.__version__,
                        'python_version': platform.python_version(),
                        'validation_selection': 'prediction_MAE',
                        'data_preprocessing': 'split_then_causal_ffill_v4',
                        'cost_normalization': 'fixed_train_nodes_minmax_clipped_v4',
                        'cost_reference': 'C13_masked_and_renormalized_matching_pred',
                        'distance_application': 'once_as_astar_edge_multiplier',
                        'publishable_protocol': bool(args.strict_protocol)})
    _json_write(save_dir / 'config.json', args_config)

    # ── 数据 ──
    (Xtr, Ytr), (Xva, Yva), (Xte, Yte), scaler, C_all, C_pred, node_stats, cost_norm_stats = load_pems(
        args.data, args.pred_channels, args.in_len, args.horizon, args.steps_per_day,
        speed_min_valid=args.speed_min_valid)
    if Xtr.shape[2] != args.num_nodes or Xva.shape[2] != args.num_nodes or Xte.shape[2] != args.num_nodes:
        raise SystemExit(f"数据节点数 {Xtr.shape[2]} 与 --num_nodes {args.num_nodes} 不一致")

    _std_names = {0: 'flow', 1: 'occupancy', 2: 'speed'}
    channel_names = [_std_names.get(c, f'ch{c}') for c in args.pred_channels]
    flow_idx = channel_names.index('flow') if 'flow' in channel_names else None
    speed_idx = channel_names.index('speed') if 'speed' in channel_names else None
    print(f"  预测通道: {channel_names}  (flow_idx={flow_idx}, speed_idx={speed_idx})")
    if speed_idx is None:
        print("  [警告] 未预测 speed 通道, 动态车速代价将退化为自由流车速。")

    def dl(X, Y, shuffle):
        ds = TensorDataset(torch.tensor(X), torch.tensor(Y))
        return DataLoader(ds, batch_size=args.batch, shuffle=shuffle, drop_last=shuffle)

    if len(Xtr) < args.batch:
        raise SystemExit(f"训练样本数 {len(Xtr)} 小于 --batch={args.batch}，drop_last会导致空训练集")
    tr_loader = dl(Xtr, Ytr, True)
    tr_eval_loader = dl(Xtr, Ytr, False)
    va_loader = dl(Xva, Yva, False)
    te_loader = dl(Xte, Yte, False)

    supports = build_supports(args.adj, args.num_nodes, device)
    road = build_road_network(args.adj, args.num_nodes, device,
                              seed=args.seed, dist_path=args.dist,
                              node_stats=node_stats, strict_protocol=bool(args.strict_protocol),
                              min_distance_coverage=args.min_distance_coverage)

    # ── 模型 ──
    in_dim = Xtr.shape[-1]
    out_dim = C_pred
    if args.model == 'A':
        try:
            from model_A_baseline import GWNetBaseline
        except ImportError as exc:
            raise SystemExit('模型 A 需要额外提供 model_A_baseline.py') from exc
        model = GWNetBaseline(num_nodes=args.num_nodes, in_dim=in_dim,
                              out_dim=out_dim, horizon=args.horizon,
                              supports=supports).to(device)
    else:
        # model = HybridSTGNN(num_nodes=args.num_nodes, in_dim=in_dim,
        #                     out_dim=out_dim, horizon=args.horizon,
        #                     supports=supports).to(device)
        model = HybridSTGNN(num_nodes=args.num_nodes, in_dim=in_dim,
                          out_dim=out_dim, horizon=args.horizon,
                          supports=supports,
                          use_phase=bool(args.use_phase),
                          use_entropy_gain=bool(args.use_entropy_gain),
                          gamma_init=args.phase_gamma,
                          gain_range=args.gain_range).to(device)

    # ── 规划模块 ──
    if args.model == 'B':
        _g = model.adj_gen.gamma.item() if getattr(model.adj_gen, 'gamma', None) is not None else None
        print(f"  [v4] 模型B 配置: 动态图={bool(args.use_phase)} 融合门={bool(args.use_entropy_gain)} "
              f"gate_init_logit(gamma)={_g} (gain_range={args.gain_range} 兼容旧参数未使用)")
        print("         (v4: 静态自适应图 + 输入驱动动态图 + 融合门; "
              "use_phase=0 关动态图, use_entropy_gain=0 关融合门)")

    init_w, ahp_consistency = get_initial_ahp_weights()
    print("  AHP 初始权重:", {n: round(float(v), 4) for n, v in zip(AHP_NAMES, init_w)})
    print("  AHP 一致性 CR:", {k: round(v, 4) for k, v in ahp_consistency.items()})
    planner = LearnableAHPCost(init_weights=init_w, disabled_indices=AHP_DISABLED_INDICES).to(device)
    ref_w = make_effective_ahp_weights(init_w)
    assert np.allclose(ref_w, planner.reference_weights.detach().cpu().numpy(), atol=1e-7)
    print("  [v4] 参考代价与预测代价共享 C13=0, 其余7项重新归一化:", ref_w.tolist())
    if args.model == 'B' and args.use_phase:
        # 零初始化下，动态图必须与静态自适应图逐元素相等。
        with torch.no_grad():
            x0 = torch.as_tensor(Xtr[:2], dtype=torch.float32, device=device)
            h0 = model.start_conv(x0.permute(0, 3, 2, 1))
            graph = model.adj_gen(h0)
            static = torch.softmax(torch.relu(model.adj_gen.node_emb1 @
                model.adj_gen.node_emb2.t()), dim=-1)
            graph_error = (graph - static.unsqueeze(0)).abs().max().item()
            if graph_error > 1e-6:
                raise RuntimeError(f"动态图初始化不等于静态图: max_diff={graph_error:.3e}")
        print(f"  [v4] 图初始化一致性 max_diff={graph_error:.3e}")
    metadata = {'protocol_id': PROTOCOL_ID,
                'node_count': int(args.num_nodes), 'edge_count': int(road.edge_index.shape[1]),
                'samples': {'train': len(Xtr), 'val': len(Xva), 'test': len(Xte)},
                'cost_norm_stats': cost_norm_stats,
                'zscore': {'mean': scaler.mean.tolist(), 'std': scaler.std.tolist()},
                'ahp_raw': {k: float(v) for k, v in zip(AHP_NAMES, init_w)},
                'ahp_reference_effective': {k: float(v) for k, v in zip(AHP_NAMES, ref_w)},
                'ahp_consistency': ahp_consistency,
                'edge_distance_coverage': road.distance_coverage,
                'static_features_provenance': road.static_source,
                'indicators_enabled': [k for i,k in enumerate(AHP_NAMES) if i not in AHP_DISABLED_INDICES]}
    _json_write(save_dir / 'run_manifest.json', metadata)

    # ── 优化器 (预测 + 规划) ──
    opt = optim.AdamW([
        {'params': model.parameters(), 'lr': args.lr, 'weight_decay': args.wd},
        {'params': planner.parameters(), 'lr': args.lr_plan, 'weight_decay': 1e-6},
    ])
    warmup, total = args.warmup, args.epochs
    def lr_lambda(ep):
        if ep < warmup:
            return (ep + 1) / warmup
        prog = (ep - warmup) / max(total - warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * prog))
    sched = optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    mean_t = torch.as_tensor(scaler.mean).float().to(device)
    std_t = torch.as_tensor(scaler.std).float().to(device)
    E = road.edge_index.size(1)

    def maybe_incident(B):
        if args.incident_ratio <= 0:
            return None
        return (torch.rand(B, E, device=device) < args.incident_ratio).float()

    # ── 训练循环 ──
    history = []
    best_mae, bad, best_state = float('inf'), 0, None

    for ep in range(args.epochs):
        model.train(); planner.train()
        last_lpred = last_lplan = 0.0
        for x, y in tr_loader:
            x = x.float().to(device)
            y = y.float().to(device)
            opt.zero_grad()

            out = model(x)
            pred_real = out * std_t + mean_t
            true_real = y * std_t + mean_t

            l_pred = masked_huber(pred_real, true_real, delta=1.0)

            inc = maybe_incident(x.size(0))
            c_static = edge_static_costs(road.edge_static_features, x.size(0), device)
            c_dyn_pred = edge_dynamic_costs(pred_real, road.edge_index,
                                            flow_idx, speed_idx,
                                            args.free_flow_speed, inc,
                                            norm_stats=cost_norm_stats)
            edge_cost_pred = planner(torch.cat([c_static, c_dyn_pred], dim=-1))
            with torch.no_grad():
                true_cost = make_true_cost(true_real, road, ref_w,
                                           flow_idx, speed_idx,
                                           args.free_flow_speed, inc,
                                           norm_stats=cost_norm_stats)
            l_plan = planning_loss(edge_cost_pred, true_cost)

            loss = args.alpha * l_pred + args.beta * l_plan
            loss.backward()
            nn.utils.clip_grad_norm_(
                [p for p in list(model.parameters()) + list(planner.parameters())
                 if p.requires_grad], args.clip)
            opt.step()
            last_lpred, last_lplan = l_pred.item(), l_plan.item()
        sched.step()

        # 验证集
        (va_mae, va_rmse, va_mape), _, _ = evaluate(
            model, va_loader, scaler, device, args.horizon, channel_names)

        row = {'epoch': ep, 'val_mae': va_mae, 'val_rmse': va_rmse,
               'val_mape': va_mape, 'lr': opt.param_groups[0]['lr'],
               'l_pred': last_lpred, 'l_plan': last_lplan}

        do_tr = args.train_eval_every > 0 and ep % args.train_eval_every == 0
        if do_tr:
            (tr_mae, tr_rmse, tr_mape), _, _ = evaluate(
                model, tr_eval_loader, scaler, device, args.horizon, channel_names)
            gap = va_mae - tr_mae
            row.update({'train_mae': tr_mae, 'train_rmse': tr_rmse,
                        'train_mape': tr_mape, 'gap_val_minus_train': gap})
            print(f"ep {ep:03d} | train MAE {tr_mae:.3f} | val MAE {va_mae:.3f} "
                  f"RMSE {va_rmse:.3f} MAPE {va_mape:.2f}% | gap {gap:+.3f} "
                  f"| l_pred {last_lpred:.3f} l_plan {last_lplan:.4f} "
                  f"| lr {opt.param_groups[0]['lr']:.2e}")
        else:
            print(f"ep {ep:03d} | val MAE {va_mae:.3f} RMSE {va_rmse:.3f} "
                  f"MAPE {va_mape:.2f}% | l_pred {last_lpred:.3f} "
                  f"l_plan {last_lplan:.4f} | lr {opt.param_groups[0]['lr']:.2e}")

        history.append(row)

        if va_mae < best_mae - 1e-4:
            best_mae, bad = va_mae, 0
            best_state = {
                'model': {k: v.cpu().clone() for k, v in model.state_dict().items()},
                'planner': {k: v.cpu().clone() for k, v in planner.state_dict().items()},
            }
        else:
            bad += 1
            if bad >= args.patience:
                print(f"早停于 ep {ep}"); break

    if best_state:
        model.load_state_dict(best_state['model'])
        planner.load_state_dict(best_state['planner'])

    # ================= 保存: 训练历史 =================
    hist_path = save_dir / 'history.csv'
    all_keys = ['epoch', 'train_mae', 'train_rmse', 'train_mape',
                'val_mae', 'val_rmse', 'val_mape', 'gap_val_minus_train',
                'l_pred', 'l_plan', 'lr']
    with open(hist_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        for r in history:
            w.writerow({k: r.get(k, '') for k in all_keys})

    # ================= 最终评测: TRAIN + TEST =================
    (tr_mae, tr_rmse, tr_mape), _, _ = evaluate(
        model, tr_eval_loader, scaler, device, args.horizon, channel_names)
    (te_mae, te_rmse, te_mape), te_per_ch, te_per_h = evaluate(
        model, te_loader, scaler, device, args.horizon, channel_names)

    print("\n===== TRAIN (best model) =====")
    print(f"Overall  MAE {tr_mae:.3f}  RMSE {tr_rmse:.3f}  MAPE {tr_mape:.2f}%")
    print("\n===== TEST =====")
    print(f"Overall  MAE {te_mae:.3f}  RMSE {te_rmse:.3f}  MAPE {te_mape:.2f}%")
    print(f"(train-test gap: MAE {te_mae - tr_mae:+.3f})")
    print("  -- per channel --")
    for name, (m, r, p) in te_per_ch.items():
        print(f"  {name:<10s} MAE {m:.3f}  RMSE {r:.3f}  MAPE {p:.2f}%")
    print("  -- per horizon (flow) --")
    for h, (m, r, p) in te_per_h.items():
        print(f"  h{h+1:02d}  MAE {m:.3f}  RMSE {r:.3f}  MAPE {p:.2f}%")

    # ================= 路径规划评测 =================
    plan_result = evaluate_planning(
        model, te_loader, planner, road, scaler, device,
        flow_idx, speed_idx, args.free_flow_speed, ref_w,
        num_od_pairs=args.eval_od_pairs, num_eval_samples=args.eval_samples,
        seed=args.eval_seed, norm_stats=cost_norm_stats,
        incident_ratio=args.incident_ratio)
    print("\n===== PLANNING =====")
    print(f"  规划边代价 MSE            : {plan_result['plan_mse']:.6f}")
    print(f"  规划边代价排序相关(corr)  : {plan_result['plan_corr']:.4f}")
    print(f"  平均相对 regret (严格≥0)  : {plan_result['mean_relative_regret']*100:.3f} %")
    print(f"  中位数相对 regret         : {plan_result['median_relative_regret']*100:.3f} %")
    print(f"  最大相对 regret           : {plan_result['max_relative_regret']*100:.3f} %")
    print(f"  选到最优路比例            : {plan_result['optimal_hit_rate']*100:.1f} %")
    print(f"  有效样本×OD对            : {plan_result['n_pairs']} / "
          f"{plan_result['n_samples_selected']}×{plan_result['n_od_pairs_selected']} "
          f"(请求 {plan_result['n_pairs_requested']})")
    if plan_result['neg_regret_rate'] > 0:
        print(f"  [警告] 负 regret 比例 {plan_result['neg_regret_rate']*100:.2f}% "
              f"(应≈0, 若偏高说明口径仍有问题)")

    final_w = planner.get_weights().detach().cpu().numpy()
    print("\n  最终 AHP 权重 (训练后):")
    for n, w0, w1 in zip(AHP_NAMES, init_w, final_w):
        print(f"    {n}  init {w0:.4f} -> final {w1:.4f}")

    # ================= 保存: 结果 JSON =================
    results = {
        'prediction': {
            'train': {'MAE': tr_mae, 'RMSE': tr_rmse, 'MAPE': tr_mape},
            'test_overall': {'MAE': te_mae, 'RMSE': te_rmse, 'MAPE': te_mape},
            'test_per_channel': {n: {'MAE': m, 'RMSE': r, 'MAPE': p}
                                 for n, (m, r, p) in te_per_ch.items()},
            'test_per_horizon': {f'h{h+1:02d}': {'MAE': m, 'RMSE': r, 'MAPE': p}
                                 for h, (m, r, p) in te_per_h.items()},
        },
        'planning': plan_result,
        'ahp': {
            'init_weights': {n: float(v) for n, v in zip(AHP_NAMES, init_w)},
            'reference_weights': {n: float(v) for n, v in zip(AHP_NAMES, ref_w)},
            'final_weights': {n: float(v) for n, v in zip(AHP_NAMES, final_w)},
            'consistency': ahp_consistency,
        },
        'manifest': {
            'dataset_token': _dt,
            'data_path': args.data,
            'num_nodes_cfg': args.num_nodes,
            'model': args.model,
            'use_phase': args.use_phase,
            'use_entropy_gain': args.use_entropy_gain,
            'alpha': args.alpha,
            'beta': args.beta,
            'eval_version': 'v4_fixed_train_minmax_c13_consistent',
            'protocol_id': PROTOCOL_ID,
            'eval_seed': args.eval_seed,
            'strict_protocol': bool(args.strict_protocol),
        },
        'channels': channel_names,
    }
    _json_write(save_dir / 'results.json', results)

    torch.save(best_state if best_state else {
        'model': model.state_dict(), 'planner': planner.state_dict()},
        save_dir / 'best_model.pt')

    print(f"\n已保存:")
    print(f"  {hist_path}          (训练历史)")
    print(f"  {save_dir / 'results.json'}   (预测+规划+AHP权重)")
    print(f"  {save_dir / 'best_model.pt'}  (模型+规划权重)")
    print(f"  {save_dir / 'config.json'}    (运行配置/源文件哈希)")
    print(f"  {save_dir / 'run_manifest.json'}    (统计量/路网/AHP真实权重)")


if __name__ == "__main__":
    main()