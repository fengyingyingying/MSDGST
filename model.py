import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
from torch_geometric.utils import dense_to_sparse

device = torch.device("cuda:{}".format(0) if torch.cuda.is_available() else "cpu")


class conv2d_(nn.Module):
    def __init__(self, input_dims, output_dims, kernel_size, stride=(1, 1),
                 padding='SAME', use_bias=True, activation=F.relu,
                 bn_decay=None):
        super(conv2d_, self).__init__()
        self.activation = activation
        if padding == 'SAME':
            self.padding_size = math.ceil(kernel_size)
        else:
            self.padding_size = [0, 0]

        self.conv = nn.Conv2d(input_dims, output_dims, kernel_size, stride=stride,
                              padding=0, bias=use_bias)
        self.batch_norm = nn.BatchNorm2d(output_dims, momentum=bn_decay)
        torch.nn.init.xavier_uniform_(self.conv.weight)

        if use_bias:
            torch.nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        x = x.permute(0, 3, 2, 1)
        x = F.pad(x, ([self.padding_size[1], self.padding_size[1],
                       self.padding_size[0], self.padding_size[0]]))
        x = self.conv(x)
        x = self.batch_norm(x)
        if self.activation is not None:
            x = self.activation(x)
        return x.permute(0, 3, 2, 1)


class FC(nn.Module):
    def __init__(self, input_dims, units, activations, bn_decay, use_bias=True):
        super(FC, self).__init__()
        if isinstance(units, int):
            units = [units]
            input_dims = [input_dims]
            activations = [activations]
        elif isinstance(units, tuple):
            units = list(units)
            input_dims = list(input_dims)
            activations = list(activations)
        assert type(units) == list
        self.convs = nn.ModuleList([conv2d_(
            input_dims=input_dim, output_dims=num_unit, kernel_size=[1, 1], stride=[1, 1],
            padding='VALID', use_bias=use_bias, activation=activation,
            bn_decay=bn_decay) for input_dim, num_unit, activation in
            zip(input_dims, units, activations)])

    def forward(self, x):
        for conv in self.convs:
            x = conv(x)
        return x


class FeedForward(nn.Module):
    def __init__(self, fea, res_ln=False):
        super(FeedForward, self).__init__()
        self.res_ln = res_ln
        self.L = len(fea) - 1
        self.linear = nn.ModuleList([nn.Linear(fea[i], fea[i + 1]) for i in range(self.L)])
        self.ln = nn.LayerNorm(fea[self.L], elementwise_affine=False)

    def forward(self, inputs):
        x = inputs
        for i in range(self.L):
            x = self.linear[i](x)
            if i != self.L - 1:
                x = F.relu(x)
        if self.res_ln:
            x += inputs
            x = self.ln(x)
        return x


# class TEmbedding(nn.Module):
#     def __init__(self, input_dim, D, num_nodes, bn_decay) -> None:
#         super(TEmbedding, self).__init__()
#         self.FC = FC(input_dims=[input_dim, D, D], units=[D, D, D],
#                      activations=[F.relu, F.relu, F.sigmoid],
#                      bn_decay=bn_decay)
#
#     def forward(self, X, SE, T, num_vertex, num_his):
#         dayofweek = torch.empty(X.shape[0], X.shape[1], 7)
#         timeofday = torch.empty(X.shape[0], X.shape[1], T)
#         for i in range(X.shape[0]):
#             dayofweek[i] = F.one_hot(X[..., 0][i].to(torch.int64) % 7, 7)
#         for j in range(X.shape[0]):
#             timeofday[j] = F.one_hot(X[..., 1][j].to(torch.int64) % T, T)
#         X = torch.cat((timeofday, dayofweek), dim=-1)
#         X = X.unsqueeze(dim=2)
#         X = X.to(device)
#         add_vertex = torch.zeros(1, 1, num_vertex, 1).to(device)
#         X = X + add_vertex
#         X = self.FC(X)
#         X = torch.sin(X)
#         His = X[:, :num_his]
#         Pred = X[:, num_his:]
#         del dayofweek, timeofday, add_vertex, X
#         return His + F.relu(SE), Pred
class TEmbedding(nn.Module):
    def __init__(self, input_dim, D, num_nodes, bn_decay) -> None:
        super(TEmbedding, self).__init__()
        self.FC = FC(input_dims=[input_dim, D, D], units=[D, D, D],
                     activations=[F.relu, F.relu, F.sigmoid],
                     bn_decay=bn_decay)

    def forward(self, X, SE, T, num_vertex, num_his):
        dayofweek = torch.empty(X.shape[0], X.shape[1], 7)
        timeofday = torch.empty(X.shape[0], X.shape[1], T)
        for i in range(X.shape[0]):
            dayofweek[i] = F.one_hot(X[..., 0][i].to(torch.int64) % 7, 7)
        for j in range(X.shape[0]):
            timeofday[j] = F.one_hot(X[..., 1][j].to(torch.int64) % T, T)
        X = torch.cat((timeofday, dayofweek), dim=-1)
        X = X.unsqueeze(dim=2)
        X = X.to(device)
        add_vertex = torch.zeros(1, 1, num_vertex, 1).to(device)
        X = X + add_vertex
        X = self.FC(X)
        X = torch.sin(X)
        His = X[:, :num_his]
        Pred = X[:, num_his:]
        del dayofweek, timeofday, add_vertex, X

        # 🆕 修复：SE 只对应预测部分，不对 His 加 SE
        # SE 形状：(batch, pred_steps, num_nodes, D)
        # Pred 形状：(batch, pred_steps, num_nodes, D)
        # 所以应该是 Pred + SE，不是 His + SE
        # 消融——无SE
        # return His, Pred
        return His, Pred + F.relu(SE)  # 改这一行

class SEmbedding(nn.Module):
    def __init__(self, D):
        super(SEmbedding, self).__init__()
        self.LaplacianPE1 = nn.Linear(32, 32)
        self.Norm1 = nn.LayerNorm(32, elementwise_affine=False)
        self.act = nn.LeakyReLU()
        self.LaplacianPE2 = nn.Linear(32, D)
        self.Norm2 = nn.LayerNorm(D, elementwise_affine=False)

    def forward(self, lpls, batch_size, pred_steps):
        lap_pos_enc = self.Norm2(self.LaplacianPE2(self.act(self.Norm1(self.LaplacianPE1(lpls)))))
        tensor_neb = lap_pos_enc.unsqueeze(0).expand(batch_size, -1, -1).unsqueeze(1).repeat(1, pred_steps, 1, 1)
        return F.sigmoid(tensor_neb)


class Trend(nn.Module):
    def __init__(self):
        super(Trend, self).__init__()

    def forward(self, X, STEmbedding):
        return torch.mul(X, STEmbedding)


class Seasonal(nn.Module):
    def __init__(self):
        super(Seasonal, self).__init__()

    def forward(self, X, Trend):
        return X - Trend


# TCN Module to replace GRU
class TCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, dropout=0.3):
        super(TCNBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size,
                               padding=(kernel_size - 1) * dilation, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                               padding=(kernel_size - 1) * dilation, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.dropout1(self.relu1(self.bn1(self.conv1(x))))
        out = self.dropout2(self.relu2(self.bn2(self.conv2(out))))

        # Causal convolution: remove future values
        out = out[:, :, :x.size(2)]

        if self.residual is not None:
            residual = self.residual(residual)

        return self.relu(out + residual)


class TCNEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=3, kernel_size=3):
        super(TCNEncoder, self).__init__()
        layers = []
        for i in range(num_layers):
            in_channels = input_dim if i == 0 else hidden_dim
            dilation = 2 ** i
            layers.append(TCNBlock(in_channels, hidden_dim, kernel_size, dilation))
        self.tcn = nn.Sequential(*layers)

    def forward(self, x):
        # x: [batch, time, nodes, features]
        batch, time, nodes, features = x.shape
        x = x.permute(0, 2, 3, 1).reshape(batch * nodes, features, time)
        x = self.tcn(x)
        x = x.reshape(batch, nodes, features, time).permute(0, 3, 1, 2)
        return x


# GAT-based Dynamic Graph Module
class DynamicGATLayer(nn.Module):
    """多头GAT层 + 层归一化 + 残差连接"""

    def __init__(self, in_channels, hidden_dim, num_nodes, heads=8, dropout=0.3):
        super(DynamicGATLayer, self).__init__()

        # 使用 hidden_dim 作为核心维度参数
        self.hidden_dim = hidden_dim
        self.num_nodes = num_nodes

        # 增加注意力头数量
        # 确保 hidden_dim 能被 heads 整除
        assert hidden_dim % heads == 0, f"hidden_dim ({hidden_dim}) must be divisible by heads ({heads})"
        self.gat = GATConv(in_channels, hidden_dim // heads, heads=heads,
                           concat=True, dropout=dropout)

        # 可学习的邻接矩阵
        self.adj_weight = nn.Parameter(torch.randn(num_nodes, num_nodes))
        nn.init.xavier_uniform_(self.adj_weight)

        # 添加层归一化 - 使用 hidden_dim
        self.layer_norm = nn.LayerNorm(hidden_dim)

        # 添加残差投影(如果输入输出维度不同)
        self.residual_proj = nn.Linear(in_channels, hidden_dim) if in_channels != hidden_dim else None

        # 添加dropout
        self.dropout = nn.Dropout(dropout)
        self.feature_dropout = nn.Dropout(0.2)

    def forward(self, x, batch_size):
        batch, time, nodes, features = x.shape
        x = self.feature_dropout(x)
        identity = x  # 保存输入用于残差连接

        # 动态邻接矩阵
        adj = torch.sigmoid(self.adj_weight)
        adj = (adj > 0.5).float()
        edge_index, _ = dense_to_sparse(adj)
        edge_index = edge_index.to(x.device)

        outputs = []
        for t in range(time):
            x_t = x[:, t, :, :].reshape(batch * nodes, features)

            # 批处理边索引
            batch_edge_index = []
            for b in range(batch):
                offset = b * nodes
                batch_edge_index.append(edge_index + offset)
            batch_edge_index = torch.cat(batch_edge_index, dim=1)

            # GAT处理 - 输出维度为 hidden_dim
            out = self.gat(x_t, batch_edge_index)
            out = self.dropout(out)
            out = out.reshape(batch, nodes, -1)
            outputs.append(out)

        outputs = torch.stack(outputs, dim=1)

        # 残差连接
        if self.residual_proj is not None:
            identity = self.residual_proj(identity.reshape(-1, features)).reshape(batch, time, nodes, -1)

        outputs = outputs + identity

        # 层归一化
        outputs = self.layer_norm(outputs)

        return outputs





class SpatioTemporalAttention(nn.Module):
    """时空联合注意力机制"""

    def __init__(self, d_model, num_heads=8, dropout=0.3):
        super(SpatioTemporalAttention, self).__init__()

        # 时间注意力
        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # 空间注意力
        self.spatial_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # 层归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Feedforward
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: [B, T, N, D]
        B, T, N, D = x.shape

        # 时间注意力：对每个节点，关注不同时间步
        x_t = x.permute(0, 2, 1, 3).reshape(B * N, T, D)
        attn_t, _ = self.temporal_attention(x_t, x_t, x_t)
        attn_t = self.norm1(x_t + attn_t)
        attn_t = attn_t.reshape(B, N, T, D).permute(0, 2, 1, 3)

        # 空间注意力：对每个时间步，关注不同节点
        x_s = attn_t.reshape(B * T, N, D)
        attn_s, _ = self.spatial_attention(x_s, x_s, x_s)
        attn_s = self.norm2(x_s + attn_s)
        attn_s = attn_s.reshape(B, T, N, D)

        # Feedforward
        out = self.ffn(attn_s)
        out = self.norm3(attn_s + out)

        return out

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.3, max_len=1000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding
        pe = torch.zeros(1, max_len, d_model)  # Shape: [1, max_len, d_model] for batch_first
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))

        # Apply sin to even indices
        pe[0, :, 0::2] = torch.sin(position * div_term)
        # Apply cos to odd indices
        if d_model % 2 == 0:
            pe[0, :, 1::2] = torch.cos(position * div_term)
        else:
            pe[0, :, 1::2] = torch.cos(position * div_term[:-1])

        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: [batch_size, seq_len, d_model]
        seq_len = x.size(1)

        # Add positional encoding only to the sequence dimension
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)

# Transformer-based Encoder-Decoder
class STTransformer(nn.Module):
    def __init__(self, d_model, nhead=8, num_encoder_layers=4, num_decoder_layers=4,
                 dim_feedforward=None, dropout=0.3, max_len=1000):
        super(STTransformer, self).__init__()

        if dim_feedforward is None:
            dim_feedforward = d_model * 4

        # 位置编码
        # 🆕 使用传入的 max_len 参数，支持动态配置
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=max_len)

        # 增强的编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',  # 使用GELU激活
            batch_first=True,
            norm_first=True  # Pre-LN架构，更稳定
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_encoder_layers,
            norm=nn.LayerNorm(d_model)  # 最后的归一化层
        )

        # 增强的解码器层
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_decoder_layers,
            norm=nn.LayerNorm(d_model)
        )

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        src = self.pos_encoder(src)
        tgt = self.pos_encoder(tgt)

        memory = self.transformer_encoder(src, mask=src_mask)
        output = self.transformer_decoder(tgt, memory, tgt_mask=tgt_mask)

        return output



class MultiScaleModule(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.conv1x1 = nn.Conv2d(D, D // 2, 1)
        self.conv3x3 = nn.Conv2d(D, D // 2, 3, padding=1)
        self.conv5x5 = nn.Conv2d(D, D // 2, 5, padding=2)
        self.fusion = nn.Conv2d(3 * D // 2, D, 1)
        self.norm = nn.BatchNorm2d(D)

    def forward(self, x):
        # x: [B, T, N, D] -> [B, D, T, N]
        x = x.permute(0, 3, 1, 2)
        f1 = self.conv1x1(x)
        f3 = self.conv3x3(x)
        f5 = self.conv5x5(x)
        out = torch.cat([f1, f3, f5], dim=1)
        out = self.fusion(out)
        out = self.norm(out)
        return out.permute(0, 2, 3, 1)

# Main Model
class ModifiedSTModel(nn.Module):
    def __init__(self, args, bn_decay=0.1):
        super(ModifiedSTModel, self).__init__()
        data_config = args['Data']
        training_config = args['Training']

        L = int(training_config['L'])
        K = int(training_config['K'])
        d = int(training_config['d'])
        self.L = L
        self.K = K
        self.d = d

        D = K * d
        self.D = D

        self.num_his = int(training_config['num_his'])
        self.num_pred = int(training_config['num_pred'])
        self.num_of_vertices = int(data_config['num_of_vertices'])

        # 🆕 计算动态的最大序列长度（支持任意num_pred）
        self.max_seq_len = self.num_his + self.num_pred + 10

        time_slice_size = int(data_config['time_slice_size'])
        self.input_dim = int(1440 / time_slice_size) + 7

        in_channels = int(training_config['in_channels'])
        out_channels = int(training_config['out_channels'])

        # Input processing
        self.FC_1 = FC(input_dims=[1, D], units=[D, D],
                       activations=[F.relu, None], bn_decay=bn_decay)

        # ===== 增强点1: 更多的GAT层=====
        self.gat_layers = nn.ModuleList([
            DynamicGATLayer(D, D, self.num_of_vertices, heads=8, dropout=0.3)
            for _ in range(2)
        ])

        # Embeddings
        self.TEmbedding = TEmbedding(self.input_dim, D, self.num_of_vertices, bn_decay)
        self.SEmbedding = SEmbedding(D)

        # 趋势前自适应融合
        self.trend_fusion = nn.Sequential(
            nn.Linear(D * 2,D),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(D,D * 2),
            nn.Sigmoid()
        )

        # Trend and Seasonal components
        self.Trend = Trend()
        self.Seasonal = Seasonal()
        self.FeedForward_for_t = FeedForward([D, D], res_ln=True)
        self.FeedForward_for_s = FeedForward([D, D], res_ln=True)

        # TCN Encoders
        self.TCN_Trend = TCNEncoder(D, D, num_layers=3, kernel_size=3)
        self.TCN_Seasonal = TCNEncoder(D, D, num_layers=3, kernel_size=3)

        # ===== 增强点2: 时空联合注意力 =====
        self.st_attention = SpatioTemporalAttention(D, num_heads=8, dropout=0.3)

        # ===== 增强点3: 增强的Transformer（更多层，支持动态序列长度）=====
        self.node_transformer = nn.ModuleList([
            STTransformer(
                d_model=D,
                nhead=4,
                num_encoder_layers=3,
                num_decoder_layers=3,
                dim_feedforward=D * 2,
                dropout=0.3,
                max_len=self.max_seq_len  # 🆕 使用动态序列长度
            ) for _ in range(1)
        ])

        # ===== 增强点4: 多尺度特征融合 =====
        self.multi_scale = MultiScaleModule(D)

        # ===== 增强点5: 自适应特征融合 =====
        # 注意：这里的输入是out_channels*3，不是D*3
        self.adaptive_fusion = nn.Sequential(
            nn.Linear(out_channels * 2, D),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(D, out_channels),
            nn.Sigmoid()
        )

        # Output processing
        self.FC_2 = FC(input_dims=[D, D], units=[D, out_channels],
                       activations=[F.relu, None], bn_decay=bn_decay)

        self.fusion_alpha = nn.Parameter(torch.tensor(0.5))  # 空间特征权重
        self.fusion_beta = nn.Parameter(torch.tensor(0.5))  # 时间特征权重

        # 可学习的权重参数
        self.path_alpha = nn.Parameter(torch.tensor(0.6))
        self.path_beta = nn.Parameter(torch.tensor(0.4))

    def forward(self, X, TE, lpls, mode, mask=None):
        batch_size = X.shape[0]

        # Input processing
        X = self.FC_1(X)

        # 保存原始输入用于残差
        X_original = X

        # ===== GAT层处理（增强版，4层深度）=====
        # 消融4——无GAT
        X_gat = X
        for i, gat_layer in enumerate(self.gat_layers):
            X_gat = gat_layer(X_gat, batch_size)
            # 每2层添加一次残差连接
            if i % 2 == 1:
                X_gat = X_gat + X_original

        # 多尺度特征提取
        X_multi = self.multi_scale(X_gat)
        # 消融5——无MultiScale
        # X_multi = X_gat

        # 生成嵌入
        SE = self.SEmbedding(lpls, batch_size, self.num_pred)
        his, pred = self.TEmbedding(TE, SE, self.input_dim - 7,
                                    self.num_of_vertices, self.num_his)
        # 消融1——无TEmbedding
        # B = batch_size
        # his = torch.zeros(
        #     B, self.num_his, self.num_of_vertices, X_multi.shape[-1],
        #     device=X.device
        # )
        # pred = torch.zeros(
        #     B, self.num_pred, self.num_of_vertices, X_multi.shape[-1],
        #     device=X.device
        # )
        # 消融2——无SE
        # SE = torch.zeros(batch_size,self.num_of_vertices, self.num_pred)
        # his, pred = self.TEmbedding(TE, SE, self.input_dim - 7,
        #                             self.num_of_vertices, self.num_his)
        # 消融3——无STE
        # B, T, N, F = X_multi.shape
        #
        # his = X_multi[:, :self.num_his]  # 直接用原特征
        # pred = X_multi[:, -self.num_pred:]  # 或者复制 his 的尾部


        # 趋势和季节性分解
        trend = self.Trend(X_multi, his)
        seasonal = self.Seasonal(X_multi, trend)

        trend = self.FeedForward_for_t(trend)
        seasonal = self.FeedForward_for_s(seasonal)

        # TCN编码
        trend_out = self.TCN_Trend(trend) + trend
        seasonal_out = self.TCN_Seasonal(seasonal) + seasonal

        # 消融7——无TCNEncoder
        # trend_out = trend
        # seasonal_out = seasonal

        # 组合趋势和季节性
        path1 = trend_out + seasonal_out
        # 消融8——无Decomposition
        # path1 = X_multi

        # ===== 时空注意力增强 =====
        path2 = self.st_attention(path1)


        # ===== 使用可学习权重融合三条路径 =====
        # 归一化权重
        weights_sum = torch.abs(self.path_alpha) + torch.abs(self.path_beta)
        w1 = torch.abs(self.path_alpha) / weights_sum
        w2 = torch.abs(self.path_beta) / weights_sum

        encoder_output = w1 * path1 + w2 * path2
        # 消融6——无AdaptiveFusion
        # encoder_output = path1

        # ===== Transformer编码-解码（增强版）=====
        B, T, N, F = encoder_output.shape
        encoder_input = encoder_output.permute(0, 2, 1, 3).reshape(B * N, T, F)
        decoder_input = pred.permute(0, 2, 1, 3).reshape(B * N, self.num_pred, F)

        transformer_output = self.node_transformer[0](
            src=encoder_input,
            tgt=decoder_input,
            src_mask=None,
            tgt_mask=None
        )

        result = transformer_output.reshape(B, N, self.num_pred, F).permute(0, 2, 1, 3)

        # ===== 自适应加权融合 =====
        # 方案1：直接FC_2输出（推荐，计算效率高）
        final_output = self.FC_2(result)

        return final_output

def make_model(config, bn_decay=0.1):
    """创建增强版模型"""
    model = ModifiedSTModel(config, bn_decay=bn_decay)
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model
