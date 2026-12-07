import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------
# 扩散图卷积 (支持 (N,N) 静态 或 (B,N,N) 逐样本动态邻接)
# ----------------------------------------------------------------------
class DiffusionGraphConv(nn.Module):
    def __init__(self, c_in, c_out, num_supports, K=2, use_adaptive=True):
        super().__init__()
        self.K = K
        self.use_adaptive = use_adaptive
        num_matrices = num_supports * (K + 1) + (K if use_adaptive else 0)
        self.mlp = nn.Conv2d(c_in * num_matrices, c_out, kernel_size=(1, 1))

    @staticmethod
    def _propagate(adp, x):
        # adp: (N,N) 静态 或 (B,N,N) 逐样本;  x: (B,C,N,T) -> (B,C,N,T)
        if adp.dim() == 2:
            return torch.einsum('nm,bcmt->bcnt', adp, x)
        return torch.einsum('bnm,bcmt->bcnt', adp, x)

    def forward(self, x, supports, adp=None):
        # x: (B, C, N, T)
        out = []

        # 静态邻接 (K 阶, 含 0 阶自身)
        for support in supports:
            xk = x
            out.append(xk)                       # k=0
            for _ in range(self.K):
                xk = self._propagate(support, xk)
                out.append(xk)

        # 自适应邻接 (静态或逐样本动态)
        if self.use_adaptive and adp is not None:
            xk = x
            for _ in range(self.K):
                xk = self._propagate(adp, xk)
                out.append(xk)

        h = torch.cat(out, dim=1)
        return self.mlp(h)


# ----------------------------------------------------------------------
# 亮点 1: 双自适应图 (静态 + 输入驱动动态) + 融合门
# ----------------------------------------------------------------------
class DualGraphAdj(nn.Module):
    """
    静态自适应图 (与 A 一致) + 输入驱动的动态自适应图, 由逐节点逐样本的融合门混合。

    静态:  adp_s = softmax(relu(E1 E2^T), dim=1)             —— (N,N), 稳定拓扑
    动态:  s   = tanh(mean_T(state_proj(x)))                 —— (B,N,dyn_dim), 逐节点状态
           Q   = E1 + Wq(s),  K = E2 + Wk(s)                  —— (B,N,adp_dim)
           adp_d = softmax(relu(Q K^T), dim=-1)           —— (B,N,N), 行随机
    融合:  g   = sigmoid(gamma + MLP(s))                     —— (B,N) in (0,1)
           adp = g·adp_d + (1-g)·adp_s                        —— (B,N,N)

    残差式启动: Wq/Wk 与门 MLP 末层零初始化 => 训练初始 adp_d == adp_s, g = sigmoid(gamma),
    即模型从 A 的行为起步, 再学习输入相关的修正与门控, 训练稳定、消融干净。
    """
    def __init__(self, num_nodes, in_channels, adp_dim=10, dyn_dim=10,
                 use_dynamic=True, use_gate=True, gate_init_logit=0.0):
        super().__init__()
        self.num_nodes = num_nodes
        self.use_dynamic = use_dynamic
        self.use_gate = use_gate
        self.adp_dim = adp_dim

        # --- 静态自适应图 (与 A 完全一致) ---
        self.node_emb1 = nn.Parameter(torch.randn(num_nodes, adp_dim) * 0.05)
        self.node_emb2 = nn.Parameter(torch.randn(num_nodes, adp_dim) * 0.05)

        # --- 动态图: 输入 -> 逐节点状态 -> 调制 node embedding ---
        self.state_proj = nn.Conv2d(in_channels, dyn_dim, kernel_size=(1, 1))
        self.Wq = nn.Linear(dyn_dim, adp_dim)
        self.Wk = nn.Linear(dyn_dim, adp_dim)
        # 零初始化 + 相同缩放/归一化 => 初始 adp_d == adp_s (残差式启动)
        nn.init.zeros_(self.Wq.weight); nn.init.zeros_(self.Wq.bias)
        nn.init.zeros_(self.Wk.weight); nn.init.zeros_(self.Wk.bias)

        # --- 融合门: 逐节点逐样本, 输入驱动 ---
        self.gate_mlp = nn.Sequential(
            nn.Linear(dyn_dim, dyn_dim), nn.ReLU(inplace=True),
            nn.Linear(dyn_dim, 1),
        )
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.zeros_(self.gate_mlp[-1].bias)
        # gamma: 全局可学习门偏置 (train 脚本经 gamma_init 传入; 末层零初始化 => 初始门=sigmoid(gamma))
        self.gamma = nn.Parameter(torch.tensor(float(gate_init_logit)))

    def forward(self, x):
        # x: (B, C, N, T)  —— start_conv 后的特征
        adp_static = F.softmax(F.relu(self.node_emb1 @ self.node_emb2.t()), dim=1)  # (N,N)

        if not self.use_dynamic:
            return adp_static                                  # 退化为 A 的静态自适应图

        # 逐节点状态: 沿时间维池化
        s = self.state_proj(x).mean(dim=3)                    # (B, dyn_dim, N)
        s = torch.tanh(s.permute(0, 2, 1))                    # (B, N, dyn_dim)

        Q = self.node_emb1.unsqueeze(0) + self.Wq(s)          # (B, N, adp_dim)
        K = self.node_emb2.unsqueeze(0) + self.Wk(s)          # (B, N, adp_dim)
        # 两支共享相同 logit 尺度和行归一化方向；否则零初始化不等于相同邻接图。
        logits = Q @ K.transpose(-1, -2)                    # (B, N, N)
        adp_dyn = F.softmax(F.relu(logits), dim=-1)          # 按最后节点维行归一化

        if not self.use_gate:
            # 固定 0.5/0.5 混合 (仍有动态图, 但无输入门控) —— 消融 "门" 的贡献
            return 0.5 * adp_dyn + 0.5 * adp_static.unsqueeze(0)

        g = torch.sigmoid(self.gamma + self.gate_mlp(s).squeeze(-1))   # (B, N)
        g = g[:, :, None]                                     # (B, N, 1) 广播到源节点维
        return g * adp_dyn + (1.0 - g) * adp_static.unsqueeze(0)       # (B, N, N)


# ----------------------------------------------------------------------
# 时空层 (与 A 一致: 门控膨胀因果 TCN + 扩散图卷积 + 残差/skip)
# v3 相对 v2: 移除了图卷积前的 ContextEntropyGain 乘性增益 (它位置错误、与 BN 冲突),
#            门控职责上移到 DualGraphAdj 的图融合处。
# ----------------------------------------------------------------------
class STLayer(nn.Module):
    def __init__(self, residual_channels, dilation_channels, skip_channels,
                 num_supports, kernel_size=2, dilation=1, K=2,
                 use_adaptive=True, dropout=0.3):
        super().__init__()
        self.filter_conv = nn.Conv2d(residual_channels, dilation_channels,
                                     kernel_size=(1, kernel_size), dilation=(1, dilation))
        self.gate_conv = nn.Conv2d(residual_channels, dilation_channels,
                                   kernel_size=(1, kernel_size), dilation=(1, dilation))
        self.gconv = DiffusionGraphConv(dilation_channels, residual_channels,
                                        num_supports, K=K, use_adaptive=use_adaptive)
        self.skip_conv = nn.Conv2d(dilation_channels, skip_channels, kernel_size=(1, 1))
        self.bn = nn.BatchNorm2d(residual_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, supports, adp, skip):
        residual = x
        padding = (self.filter_conv.kernel_size[1] - 1) * self.filter_conv.dilation[1]
        x_pad = F.pad(x, (padding, 0, 0, 0))                 # 因果: 只 pad 左侧

        h = torch.tanh(self.filter_conv(x_pad)) * torch.sigmoid(self.gate_conv(x_pad))
        h = self.dropout(h)

        s = self.skip_conv(h)
        if skip is not None:
            skip = skip[:, :, :, -s.size(3):] + s
        else:
            skip = s

        h = self.gconv(h, supports, adp)
        h = h + residual[:, :, :, -h.size(3):]
        h = self.bn(h)
        return h, skip


# ----------------------------------------------------------------------
# 完整模型
# ----------------------------------------------------------------------
class HybridSTGNN(nn.Module):
    """
    v3 双图 STGNN。

    兼容旧参数名 (语义重映射):
        use_phase        -> use_dynamic : 输入驱动动态图开关 (消融 --use_phase 0)
        use_entropy_gain -> use_gate    : 融合门开关 (消融 --use_entropy_gain 0)
        gamma_init       -> 融合门全局偏置初值 (旧 phase_gamma; 控制 sigmoid 起点)
        gain_range       -> (v3 不再使用, 保留入参仅为兼容)
    """
    def __init__(self,
                 num_nodes,
                 in_dim=1, out_dim=1, horizon=12,
                 residual_channels=32, dilation_channels=32,
                 skip_channels=256, end_channels=512,
                 blocks=4, layers=2, kernel_size=2, K=2, dropout=0.3,
                 adp_dim=10, dyn_dim=10,
                 use_phase=True, use_entropy_gain=True,
                 gamma_init=0.0, gain_range=0.5,
                 supports=None):
        super().__init__()
        self.horizon = horizon
        self.out_dim = out_dim
        self.use_dynamic = bool(use_phase)
        self.use_gate = bool(use_entropy_gain)
        self.supports = supports if supports is not None else []
        num_supports = len(self.supports)

        self.start_conv = nn.Conv2d(in_dim, residual_channels, kernel_size=(1, 1))
        self.adj_gen = DualGraphAdj(
            num_nodes, in_channels=residual_channels,
            adp_dim=adp_dim, dyn_dim=dyn_dim,
            use_dynamic=self.use_dynamic, use_gate=self.use_gate,
            gate_init_logit=gamma_init)

        self.st_layers = nn.ModuleList()
        for b in range(blocks):
            dilation = 1
            for l in range(layers):
                self.st_layers.append(
                    STLayer(residual_channels, dilation_channels, skip_channels,
                            num_supports, kernel_size=kernel_size,
                            dilation=dilation, K=K, use_adaptive=True, dropout=dropout))
                dilation *= 2

        self.end_conv1 = nn.Conv2d(skip_channels, end_channels, kernel_size=(1, 1))
        self.end_conv2 = nn.Conv2d(end_channels, horizon * out_dim, kernel_size=(1, 1))

    def forward(self, x, supports=None):
        x = x.float()
        x = x.permute(0, 3, 2, 1)                        # (B, C_in, N, T)

        # 兼容层: 单个 (N,N) Tensor / list / None 都能吃
        if supports is None:
            supports = self.supports
        elif torch.is_tensor(supports):
            supports = [supports]
        else:
            supports = list(supports)

        x = self.start_conv(x)
        adp = self.adj_gen(x)                             # (N,N) 或 (B,N,N)
        skip = None
        for layer in self.st_layers:
            x, skip = layer(x, supports, adp, skip)

        h = F.relu(skip)[:, :, :, -1:]
        h = F.relu(self.end_conv1(h))
        h = self.end_conv2(h)
        B, _, N, _ = h.shape
        h = h.view(B, self.horizon, self.out_dim, N).permute(0, 1, 3, 2)
        return h


if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
    torch.manual_seed(0)
    B, T, N, Cin = 8, 12, 170, 1
    supports = [torch.softmax(torch.randn(N, N), dim=1)]

    def build(use_phase=1, use_gain=1):
        return HybridSTGNN(num_nodes=N, in_dim=Cin, out_dim=1, horizon=12,
                           use_phase=use_phase, use_entropy_gain=use_gain,
                           gamma_init=0.0, supports=supports)

    # 1) 完整模型: 形状 / 参数 / 反向
    model = build()
    x = torch.randn(B, T, N, Cin)
    y = model(x)
    print("版本B v3 输出:", tuple(y.shape),
          "参数量:", f"{sum(p.numel() for p in model.parameters()):,}")
    y.pow(2).mean().backward()
    print("版本B v3 反向传播通过")

    # 2) 残差式启动: 初始 adp 应 ≈ adp_static (Wq/Wk 零初始化 => 动态图从静态起步)
    model.eval()
    with torch.no_grad():
        feat = model.start_conv(x.permute(0, 3, 2, 1))
        adp = model.adj_gen(feat)
        static = F.softmax(F.relu(model.adj_gen.node_emb1 @ model.adj_gen.node_emb2.t()), dim=1)
        err = (adp - static.unsqueeze(0)).abs().max().item() if adp.dim() == 3 else 0.0
        print(f"[残差启动] 初始 max|adp - adp_static| = {err:.2e}  (应接近 0)")
        print(f"[融合门] gamma={model.adj_gen.gamma.item():.3f} "
              f"=> 初始门 sigmoid(gamma)={torch.sigmoid(model.adj_gen.gamma).item():.3f}")

    # 3) 梯度通路: 动态图/门控参数应收到非零梯度 (输入相关路径是活的)
    #    注: state_proj 在 init 时梯度为 0 是 *预期* 的 —— Wq/Wk 零初始化 =>
    #    动态分支从 0 起步, 要等 Wq/Wk 长出后 state_proj 才开始收梯度 (见 check 4)。
    model.train()
    model.zero_grad()
    y = model(x)
    y.pow(2).mean().backward()
    for n, p in [('Wq', model.adj_gen.Wq.weight), ('Wk', model.adj_gen.Wk.weight),
                 ('state_proj', model.adj_gen.state_proj.weight),
                 ('gate_mlp', model.adj_gen.gate_mlp[-1].weight),
                 ('gamma', model.adj_gen.gamma)]:
        g = p.grad
        if g is None:
            print(f"[梯度] {n}: None"); continue
        mx = g.abs().max().item()
        tag = '非零' if mx > 0 else ('零(预期, 待Wq/Wk长出)' if n == 'state_proj' else '零(异常)')
        print(f"[梯度] {n}: {tag} max={mx:.2e}")

    # 4) 训练几步后: Wq/Wk 从 0 长出 => 动态图变为输入相关, state_proj 开始收梯度
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    target = torch.randn(B, 12, N, 1)
    for _ in range(8):
        opt.zero_grad()
        loss = ((model(x) - target) ** 2).mean()
        loss.backward(); opt.step()
    model.zero_grad()
    model(x).pow(2).mean().backward()
    sp_grad = model.adj_gen.state_proj.weight.grad
    model.eval()
    with torch.no_grad():
        a1 = model.adj_gen(model.start_conv(x.permute(0, 3, 2, 1)))
        a2 = model.adj_gen(model.start_conv((x * 3.0 + 1.0).permute(0, 3, 2, 1)))
        diff = (a1 - a2).abs().max().item()
    sp_tag = '非零(已激活)' if (sp_grad is not None and sp_grad.abs().max().item() > 0) else '仍零(异常)'
    print(f"[训练后] Wq max|w|={model.adj_gen.Wq.weight.abs().max().item():.2e}  "
          f"两输入 max|adp1-adp2|={diff:.2e}  (应 > 初始0 => 输入相关已激活)")
    print(f"[训练后] state_proj 梯度: {sp_tag}")

    # 5) 消融开关: use_phase=0 应返回 (N,N); use_entropy_gain=0 仍 (B,N,N)
    m_noDyn = build(use_phase=0, use_gain=1)
    m_noGate = build(use_phase=1, use_gain=0)
    with torch.no_grad():
        ad_noDyn = m_noDyn.adj_gen(m_noDyn.start_conv(x.permute(0, 3, 2, 1)))
        ad_noGate = m_noGate.adj_gen(m_noGate.start_conv(x.permute(0, 3, 2, 1)))
        print(f"[消融] noDynamic adp 形状 {tuple(ad_noDyn.shape)} (应 (N,N)=(170,170))")
        print(f"[消融] noGate     adp 形状 {tuple(ad_noGate.shape)} (应 (B,N,N)=(8,170,170))")
    print("\n版本B v3 自检完成")
