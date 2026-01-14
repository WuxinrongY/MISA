# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Block modules."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from typing import Optional, Tuple, Type
from torch import Tensor, nn
from .conv import Conv, DWConv, GhostConv, LightConv, RepConv
from .transformer import TransformerBlock
import numpy as np
import math
__all__ = ('DFL', 'HGBlock', 'HGStem', 'SPP', 'SPPF', 'C1', 'C2', 'C3', 'C2f', 'C3x', 'C3TR', 'C3Ghost', 'C3k2', 'C2PSA',
           'GhostBottleneck', 'Bottleneck', 'BottleneckCSP', 'Proto', 'RepC3', 'ConvNormLayer', 'BasicBlock', 
           'BottleNeck', 'Blocks', 'MOEAttention', 'MultiScaleMOE', 'CLSMOEAttention', "ImprovedMFConv", "ImprovedMFConvV2")

class ImprovedMFConvV2(nn.Module):
    """
    更高度可配置的 Motion+Appearance 融合模块 (V2)。

    目标：通过可选参数一次性覆盖消融表中的主要变量，便于在 YAML / 代码里直接切换。

    参数概览：
    - in_channels / out_channels / rgb_channels / temp_channels: 输入/输出与通道拆分定义。
    - gate_type: 'scalar' | 'channel'  分支级标量门控 或 逐通道门控。
    - gate_norm: 是否在门控输入上做 LayerNorm（抑制幅值主导）。
    - channel_attention: 'shared' | 'indep' | 'none'  通道注意力策略。
    - spatial_attention: bool  是否启用空间注意力 (CBAM 风格)。
    - residual_mode: 'none' | 'add' | 'gamma'  是否加残差 / 可学习 γ。
    - gamma_init: 若 residual_mode='gamma' 时 γ 的初值。
    - use_delta: 是否加入差异特征 |rgb - temp|。
    - fusion_add_concat: 是否在门控加权和后再额外 concat 投影并求和 (Gate+Concat)；
      如果只想复刻 V1 concat+1x1，可设置 gate_type=None, fusion_add_concat=True （但这里仍需要两个分支卷积输出；若 gate_type=None 则直接使用 concat 投影）。
    - temperature (tau): softmax 温度；>1 更平滑，<1 更尖锐。
    - temperature_schedule: None | 'linear' | 'cosine'  训练过程中 τ 从 init_tau -> final_tau 的调度。
    - final_temperature: 调度结束的目标 τ。
    - min_branch_weight: α，下限约束（防止某分支被压到 0），生效后重新归一化。
    - lambda_temp: 对 temp 分支特征的放大系数 λ（在门控前施加，帮助弱分支梯度）。
    - lambda_temp_schedule: None | 'linear' | 'cosine'  λ 从 init_lambda_temp -> final_lambda_temp 调度。
    - final_lambda_temp: 调度结束的 λ 目标值。
    - proj_bn: 在 concat/投影后是否接 BatchNorm。

    运行时 API：
    - forward(x)
    - step_update(step, total_steps): 若设置 schedule，会按步更新 τ 与 λ。
    """
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 rgb_channels: int = 3,
                 temp_channels: int = 1,
                 kernel_size: int = 3,
                 gate_type: str = 'scalar',          # 'scalar' | 'channel' | None(退化为纯 concat 投影)
                 gate_norm: bool = False,
                 channel_attention: str = 'shared',  # 'shared' | 'indep' | 'none'
                 spatial_attention: bool = True,
                 residual_mode: str = 'gamma',       # 'none' | 'add' | 'gamma'
                 gamma_init: float = 0.0,
                 use_delta: bool = False,
                 fusion_add_concat: bool = False,
                 temperature: float = 2.0,
                 temperature_schedule: str | None = None,
                 final_temperature: float = 1.0,
                 min_branch_weight: float = 0.0,
                 lambda_temp: float = 1.0,
                 lambda_temp_schedule: str | None = None,
                 final_lambda_temp: float = 1.0,
                 proj_bn: bool = False):
        super().__init__()
        assert in_channels is None or in_channels == rgb_channels + temp_channels, \
            f"Expected in_channels == rgb_channels + temp_channels, got {in_channels} != {rgb_channels}+{temp_channels}"
        assert gate_type in ('scalar', 'channel', None), "gate_type must be 'scalar' | 'channel' | None"
        assert residual_mode in ('none', 'add', 'gamma')
        assert channel_attention in ('shared', 'indep', 'none')

        self.rgb_channels = rgb_channels
        self.temp_channels = temp_channels
        self.gate_type = gate_type
        self.gate_norm = gate_norm
        self.channel_attention = channel_attention
        self.spatial_attention_enabled = spatial_attention
        self.residual_mode = residual_mode
        self.use_delta = use_delta
        self.fusion_add_concat = fusion_add_concat
        self.tau = temperature
        self.init_tau = temperature
        self.final_tau = final_temperature
        self.temperature_schedule = temperature_schedule
        self.min_branch_weight = float(min_branch_weight)
        self.lambda_temp = lambda_temp
        self.init_lambda_temp = lambda_temp
        self.final_lambda_temp = final_lambda_temp
        self.lambda_temp_schedule = lambda_temp_schedule
        self.out_channels = out_channels

        # 分支特征提取
        self.rgb_conv = Conv(rgb_channels, out_channels, k=kernel_size, s=2)
        self.temp_conv = nn.Sequential(
            Conv(temp_channels, out_channels // 4, k=3, s=2),
            DepthwiseSeparableConv(out_channels // 4, out_channels),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

        # 通道注意力
        if channel_attention == 'shared':
            self.ca_shared = MFChannelAttention(out_channels)
        elif channel_attention == 'indep':
            self.ca_rgb = MFChannelAttention(out_channels)
            self.ca_temp = MFChannelAttention(out_channels)

        # 空间注意力（融合后）
        if spatial_attention:
            self.spatial_att = nn.Sequential(
                nn.Conv2d(2, 1, 7, padding=3, bias=False),
                nn.Sigmoid(),
            )

        # 门控层
        if gate_type == 'scalar':
            self.gate_linear = nn.Linear(2, 2, bias=True)
            if gate_norm:
                self.gate_ln = nn.LayerNorm(2)
        elif gate_type == 'channel':
            self.gate_linear = nn.Linear(2 * out_channels, 2 * out_channels, bias=True)
            if gate_norm:
                self.gate_ln = nn.LayerNorm(2 * out_channels)

        # concat / delta 投影
        proj_in_channels = 0
        if fusion_add_concat or gate_type is None:  # 需要 concat 投影
            proj_in_channels += out_channels * 2
            if use_delta:
                proj_in_channels += out_channels
        elif use_delta:  # 仅 delta 与 gated sum 融合（通过额外 1x1)
            proj_in_channels += out_channels  # delta 将再投影并加到融合结果

        if proj_in_channels > 0:
            self.concat_proj = nn.Conv2d(proj_in_channels, out_channels, 1, bias=not proj_bn)
            self.concat_bn = nn.BatchNorm2d(out_channels) if proj_bn else nn.Identity()

        # 残差 γ
        if residual_mode == 'gamma':
            self.gamma = nn.Parameter(torch.tensor(gamma_init, dtype=torch.float32))

        self.post = nn.Conv2d(out_channels, out_channels, 1)
        self.act = nn.SiLU(inplace=True)

    @staticmethod
    def _gap_scalar(feat: torch.Tensor) -> torch.Tensor:
        return feat.mean(dim=(1, 2, 3), keepdim=True)  # Bx1x1x1

    @staticmethod
    def _gap_vector(feat: torch.Tensor) -> torch.Tensor:
        # B x C x H x W -> B x C
        return feat.mean(dim=(2, 3))

    def _apply_channel_att(self, feat: torch.Tensor, branch: str) -> torch.Tensor:
        if self.channel_attention == 'none':
            return feat
        if self.channel_attention == 'shared':
            w = self.ca_shared(feat)
        else:
            w = self.ca_rgb(feat) if branch == 'rgb' else self.ca_temp(feat)
        return w * feat

    def _apply_spatial_att(self, feat: torch.Tensor) -> torch.Tensor:
        if not self.spatial_attention_enabled:
            return feat
        avg_map = feat.mean(dim=1, keepdim=True)
        max_map, _ = feat.max(dim=1, keepdim=True)
        m = self.spatial_att(torch.cat([avg_map, max_map], dim=1))
        return m * feat

    def _schedule(self, step: int, total_steps: int, init_v: float, final_v: float, mode: str | None):
        if mode is None or total_steps <= 0:
            return init_v
        t = min(max(step / total_steps, 0.0), 1.0)
        if mode == 'linear':
            return init_v + (final_v - init_v) * t
        if mode == 'cosine':
            import math
            return final_v + (init_v - final_v) * 0.5 * (1 + math.cos(math.pi * t))
        return init_v

    @torch.no_grad()
    def step_update(self, step: int, total_steps: int):
        # 更新温度与 λ（若设置调度）
        self.tau = self._schedule(step, total_steps, self.init_tau, self.final_tau, self.temperature_schedule)
        self.lambda_temp = self._schedule(step, total_steps, self.init_lambda_temp, self.final_lambda_temp, self.lambda_temp_schedule)

    def _gate(self, rgb_feat: torch.Tensor, temp_feat: torch.Tensor):
        # 返回加权融合结果 (若 gate_type=None 则直接返回 0，后续用 concat 投影)
        if self.gate_type is None:
            return torch.zeros_like(rgb_feat)
        B, C, _, _ = rgb_feat.shape
        if self.gate_type == 'scalar':
            s_rgb = self._gap_scalar(rgb_feat).view(B, 1)
            s_temp = self._gap_scalar(temp_feat).view(B, 1)
            s = torch.cat([s_rgb, s_temp], dim=1)  # Bx2
            if self.gate_norm:
                s = self.gate_ln(s)
            logits = self.gate_linear(s) / max(self.tau, 1e-6)
            w = torch.softmax(logits, dim=1)  # Bx2
            if self.min_branch_weight > 0:
                w = torch.clamp(w, min=self.min_branch_weight)
                w = w / w.sum(dim=1, keepdim=True)
            w_rgb = w[:, 0].view(B, 1, 1, 1)
            w_temp = w[:, 1].view(B, 1, 1, 1)
        else:  # channel-wise
            v_rgb = self._gap_vector(rgb_feat)  # BxC
            v_temp = self._gap_vector(temp_feat)  # BxC
            v = torch.cat([v_rgb, v_temp], dim=1)  # B x 2C
            if self.gate_norm:
                v = self.gate_ln(v)
            logits = self.gate_linear(v).view(B, 2, C) / max(self.tau, 1e-6)
            w = torch.softmax(logits, dim=1)  # B x 2 x C
            if self.min_branch_weight > 0:
                w = torch.clamp(w, min=self.min_branch_weight)
                w = w / w.sum(dim=1, keepdim=True)
            w_rgb = w[:, 0].unsqueeze(-1).unsqueeze(-1)  # BxC x1 x1
            w_temp = w[:, 1].unsqueeze(-1).unsqueeze(-1)
        fused = w_rgb * rgb_feat + w_temp * temp_feat
        return fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb = x[:, :self.rgb_channels]
        temp = x[:, self.rgb_channels:self.rgb_channels + self.temp_channels]

        rgb_feat = self.rgb_conv(rgb)
        temp_feat = self.temp_conv(temp) * self.lambda_temp  # 可能放大 temp 以缓解塌缩

        # 通道注意力
        rgb_feat = self._apply_channel_att(rgb_feat, 'rgb')
        temp_feat = self._apply_channel_att(temp_feat, 'temp')

        # 门控融合（若指定）
        gated_sum = self._gate(rgb_feat, temp_feat)

        # 可选 delta / concat 投影
        proj_term = 0
        if hasattr(self, 'concat_proj'):
            cat_list = []
            if self.gate_type is None or self.fusion_add_concat:
                cat_list.extend([rgb_feat, temp_feat])
            if self.use_delta:
                delta = torch.abs(rgb_feat - temp_feat)
                cat_list.append(delta)
            elif self.gate_type is None and self.use_delta is False:
                # nothing extra
                pass
            if cat_list:  # 防止空
                proj = self.concat_proj(torch.cat(cat_list, dim=1))
                proj = self.concat_bn(proj)
                proj_term = proj

        fused = gated_sum
        if self.gate_type is None:
            fused = proj_term  # 纯 concat 投影模式
        else:
            fused = fused + proj_term  # Gate + (可选 concat/delta 投影)

        # 空间注意力
        fused = self._apply_spatial_att(fused)

        out = self.post(fused)

        # 残差连接
        if self.residual_mode == 'add' and out.shape == rgb_feat.shape:
            out = out + rgb_feat
        elif self.residual_mode == 'gamma' and out.shape == rgb_feat.shape:
            out = out + self.gamma * rgb_feat

        return self.act(out)

class ImprovedMFConv(nn.Module):
    def __init__(self, 
                 in_channels: int,
                 out_channels: int,
                 rgb_channels: int = 3,      # 明确RGB通道数
                 temp_channels: int = 1,     # 明确时域通道数
                 kernel_size: int = 3,
                 attention: bool = True):
        super().__init__()
        self.rgb_channels = rgb_channels
        self.temp_channels = temp_channels
        
        # RGB分支 (复用预训练模型权重)
        self.rgb_conv = Conv(rgb_channels, out_channels, k=kernel_size, s=2)
        
        # 时域分支 (增强特征提取能力)
        self.temp_conv = nn.Sequential(
            Conv(temp_channels, out_channels//4, k=3, s=2),  # 初始卷积
            DepthwiseSeparableConv(out_channels//4, out_channels),    # 轻量化设计
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # 自适应特征融合
        self.fusion = nn.Conv2d(out_channels*2, out_channels, 1)  # 1x1卷积融合
        
        # 时空注意力模块
        self.attention = attention
        if attention:
            self.spatial_att = nn.Sequential(
                nn.Conv2d(2, 1, 7, padding=3),
                nn.Sigmoid()
            )
            self.channel_att = MFChannelAttention(out_channels)

        # self.act = nn.ReLU(inplace=True)
        self.act = nn.SiLU()

    def forward(self, x):  # 拆分输入更清晰
        rgb = x[:, :self.rgb_channels, :, :]  # RGB输入
        temp = x[:, self.rgb_channels:self.rgb_channels + self.temp_channels, :, :]  # 时域输入
        # 双分支特征提取
        rgb_feat = self.rgb_conv(rgb)
        temp_feat = self.temp_conv(temp)
        
        # 注意力引导的特征融合
        if self.attention:
            # 通道注意力
            rgb_att = self.channel_att(rgb_feat) * rgb_feat
            temp_att = self.channel_att(temp_feat) * temp_feat
            
            # 空间注意力
            concat = torch.cat([rgb_att, temp_att], dim=1)
            spatial_weight = self.spatial_att(torch.cat([
                torch.mean(concat, dim=1, keepdim=True),
                torch.max(concat, dim=1, keepdim=True)[0]
            ], dim=1))
            
            fused = spatial_weight * torch.cat([rgb_att, temp_att], dim=1)
        else:
            fused = torch.cat([rgb_feat, temp_feat], dim=1)
        re = self.act(self.fusion(fused))

        # save for paper
        # save_dict = {
        #     "rgb_att":rgb_att,
        #     "temp_att":temp_att,
        #     "fused": re,
        # }
        # torch.save(save_dict, "imf_debug")

        return re

# 轻量化的深度可分离卷积
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, act=True):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel, groups=in_ch, padding=kernel//2)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1)
    def forward(self, x):
        return self.pointwise(self.depthwise(x))

# 通道注意力模块
class MFChannelAttention(nn.Module):
    def __init__(self, channel, ratio=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel//ratio),
            nn.ReLU(),
            nn.Linear(channel//ratio, channel),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return y

class Gating(nn.Module):
    def __init__(self, input_dim, topk, expert_num):
        super().__init__()
        self.input_dim = input_dim
        self.topk = topk
        self.expert_num = expert_num
        self.gate = nn.Linear(self.input_dim, self.expert_num)
        
    def forward(self, x):
        # x dim: b, s, hidden_size
        logits = self.gate(x)  # gate: b, s, expert_num
        logits_topk, indices = logits.topk(self.topk, dim=-1) # 选择概率最大的两个专家，返回两个专家对每个token的概率
        zeros = torch.full_like(logits, float("-inf")) # 创建一个全为负无穷的矩阵，用于屏蔽其他专家的概率并重新归一化概率最大的两个专家
        sparse_logits = zeros.scatter(dim=-1, index=indices, src=logits_topk)  # 将选择的两个专家的概率按指定索引填充
        sparse_logits = F.softmax(sparse_logits, dim=-1) # 得到一个稀疏矩阵，选择的两个专家对每个token的概率和为1
        gate_logit = logits.view(-1, self.expert_num)
        
        return sparse_logits, indices, gate_logit

class ScaleAwareGating(nn.Module):
    def __init__(self, input_dim, topk, expert_num):
        """
        input_dim: 输入特征的维度（例如 256）
        topk: 每次激活的专家模型数量
        expert_num: 专家模型的总数
        """
        super().__init__()
        self.input_dim = input_dim
        self.topk = topk
        self.expert_num = expert_num
        
        # 尺度嵌入：为每种尺度分配一个可学习的嵌入向量
        self.scale_embedding = nn.Embedding(3, input_dim)  # 3种尺度：small(0), medium(1), large(2)
        
        # 门控网络：输入是原始特征 + 尺度嵌入，输出是专家模型的选择概率
        self.gate = nn.Sequential(
            nn.Linear(self.input_dim * 2, self.input_dim * 2),  # 输入特征 + 尺度嵌入
            nn.ReLU(),
            nn.Linear(self.input_dim * 2, self.expert_num)  # 输出专家模型的选择概率
        )
        
    def forward(self, x, scale_id):
        """
        x: 输入特征，形状为 (batch_size, num_tokens, dim)
        scale_id: 尺度ID，0表示small，1表示medium，2表示large
        """
        scale_id_tensor = torch.tensor(scale_id, device=x.device)  # 将 scale_id 转换为张量
        # 获取尺度嵌入
        scale_embed = self.scale_embedding(scale_id_tensor).unsqueeze(0)  # (batch_size, 1, dim)
        scale_embed = scale_embed.expand(x.size(0), x.size(1), -1) 
        # scale_embed = scale_embed.expand_as(x)  # (batch_size, num_tokens, dim)
        
        # 拼接输入特征和尺度嵌入
        gate_input = torch.cat([x, scale_embed], dim=-1)  # (batch_size, num_tokens, dim * 2)
        
        # 计算专家模型的选择概率
        logits = self.gate(gate_input)  # (batch_size, num_tokens, expert_num)
        
        # Top-K稀疏门控
        logits_topk, indices = logits.topk(self.topk, dim=-1)  # 选择概率最大的K个专家
        zeros = torch.full_like(logits, float("-inf"))  # 创建一个全为负无穷的矩阵
        sparse_logits = zeros.scatter(dim=-1, index=indices, src=logits_topk)  # 将选择的K个专家的概率填充到矩阵中
        sparse_logits = F.softmax(sparse_logits, dim=-1)  # 对选择的K个专家的概率进行归一化
        
        # 返回稀疏门控结果和专家索引
        gate_logit = logits.view(-1, self.expert_num)  # 用于负载均衡损失计算
        return sparse_logits, indices, gate_logit

# class Expert(nn.Module):
#     def __init__(self, input_dim, intermediate_size, mlp_bias):
#         super().__init__()
#         self.input_dim = input_dim
#         self.intermediate_size = intermediate_size
#         self.gate_proj = nn.Linear(self.input_dim, self.intermediate_size, bias=mlp_bias)
#         self.up_proj = nn.Linear(self.input_dim, self.intermediate_size, bias=mlp_bias)
#         self.down_proj = nn.Linear(self.intermediate_size, self.input_dim, bias=mlp_bias) 
#     def forward(self, x):
#         down_proj = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
#         return down_proj
class Expert(nn.Module):
    def __init__(self, input_dim, intermediate_size, mlp_bias, output_dim = -1):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim if output_dim != -1 else input_dim
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(self.input_dim, self.intermediate_size, bias=mlp_bias)
        self.up_proj = nn.Linear(self.input_dim, self.intermediate_size, bias=mlp_bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.output_dim, bias=mlp_bias) 
    def forward(self, x):
        down_proj = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return down_proj
class MOEAttention(nn.Module):
    def __init__(self, expert_num = 4, input_dim = 16, intermediate_size = 32, mlp_bias=False, topk = 2):
        super().__init__()
        self.experts = nn.ModuleList([Expert(input_dim, intermediate_size, mlp_bias) for _ in range(expert_num)])
        self.gating = Gating(input_dim, topk, expert_num)
        
    def forward(self, x):
        sparse_logits, indices, gate_logit = self.gating(x)
        
        final_outputs = torch.zeros_like(x) 
        x_flat = x.view(-1, x.shape[-1])  # (batch_size * seq_len, dim)
        sparse_logits_flat = sparse_logits.view(-1, sparse_logits.shape[-1])  # (batch_size * seq_len, export_num))
        
        for i, expert in enumerate(self.experts):
            expert_mask = (indices == i).any(-1)  # (batch_size, seq_len)
            expert_mask_flat = expert_mask.view(-1) # (batch_size * seq_len)
            if expert_mask_flat.any():
                expert_input = x_flat[expert_mask_flat]  # (seq_true, dim)
                export_output = expert(expert_input)  # (seq_true, dim)
                
                gate_scores = sparse_logits_flat[expert_mask_flat, i].unsqueeze(1)  # (seq_true) --> (seq_true, 1)
                
                weighted_output = export_output * gate_scores  # (seq_true, dim)
                
                final_outputs[expert_mask] += weighted_output
                
        return final_outputs, gate_logit

class CLSMOEAttention(nn.Module):
    def __init__(self, num_cls = 10, input_dim = 256, intermediate_size = 256, mlp_bias=False, topk = 1):
        super().__init__()
        self.num_cls = num_cls
        self.num_expert = 4
        # self.experts = nn.ModuleList([Expert(input_dim, intermediate_size, mlp_bias, num_cls) for _ in range(num_cls)])
        self.experts = nn.ModuleList([nn.Linear(input_dim, num_cls) for _ in range(self.num_expert)])
        self.gating = Gating(input_dim, topk, self.num_expert)
        
    def forward(self, x):
        sparse_logits, indices, gate_logit = self.gating(x)
        final_outputs = torch.zeros(x.shape[0], x.shape[1], self.num_cls).to(x.device)
        x_flat = x.view(-1, x.shape[-1])  # (batch_size * seq_len, dim)
        sparse_logits_flat = sparse_logits.view(-1, sparse_logits.shape[-1])  # (batch_size * seq_len, export_num))
        
        for i, expert in enumerate(self.experts):
            expert_mask = (indices == i).any(-1)  # (batch_size, seq_len)
            expert_mask_flat = expert_mask.view(-1) # (batch_size * seq_len)
            if expert_mask_flat.any():
                expert_input = x_flat[expert_mask_flat]  # (seq_true, dim)
                export_output = expert(expert_input)  # (seq_true, dim)
                
                gate_scores = sparse_logits_flat[expert_mask_flat, i].unsqueeze(1)  # (seq_true) --> (seq_true, 1)
                
                weighted_output = export_output * gate_scores  # (seq_true, dim)
                
                final_outputs[expert_mask] += weighted_output
                
        
        return final_outputs, gate_logit

class MultiScaleMOE(nn.Module):
    def __init__(self, expert_num=4, input_dim=256, intermediate_size=512, mlp_bias=False, topk=2):
        super().__init__()
        self.experts = nn.ModuleList([Expert(input_dim, intermediate_size, mlp_bias) for _ in range(expert_num)])
        self.gating = ScaleAwareGating(input_dim, topk, expert_num)
        
    def forward(self, x):
        """
        x: 输入特征，形状为 (batch_size, 8400, 256)
        """
        batch_size, num_tokens, dim = x.shape
        
        # 将特征按尺度分组
        
        small_feats = x[:, :6400, :]  # 80x80 (small)
        medium_feats = x[:, 6400:8000, :]  # 40x40 (medium)
        large_feats = x[:, 8000:, :]  # 20x20 (large)
        gate_logits = []
        # 分别处理不同尺度的特征
        final_outputs = torch.zeros_like(x)
        for feats, scale_id in zip([small_feats, medium_feats, large_feats], [0, 1, 2]):
            sparse_logits, indices, gate_logit = self.gating(feats, scale_id)
            feats_flat = feats.reshape(-1, dim)  # (batch_size * num_tokens, dim)
            sparse_logits_flat = sparse_logits.view(-1, sparse_logits.shape[-1])  # (batch_size * num_tokens, expert_num)
            
            for i, expert in enumerate(self.experts):
                expert_mask = (indices == i).any(-1)  # (batch_size, num_tokens)
                expert_mask_flat = expert_mask.view(-1)  # (batch_size * num_tokens)
                if expert_mask_flat.any():
                    expert_input = feats_flat[expert_mask_flat]  # (seq_true, dim)
                    export_output = expert(expert_input)  # (seq_true, dim)
                    gate_scores = sparse_logits_flat[expert_mask_flat, i].unsqueeze(1)  # (seq_true) --> (seq_true, 1)
                    weighted_output = export_output * gate_scores  # (seq_true, dim)
                    feats[expert_mask] += weighted_output
            gate_logits.append(gate_logit)
        final_outputs = torch.concat([small_feats, medium_feats, large_feats], dim=1)  # (batch_size, num_tokens, dim)
        gate_logit = torch.concat(gate_logits, dim=0)  # (batch_size, num_tokens, expert_num
        return final_outputs, gate_logit

class Attention2(nn.Module):
    """
    An attention layer that allows for downscaling the size of the embedding
    after projection to queries, keys, and values.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        downsample_rate: int = 1,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.internal_dim = embedding_dim // downsample_rate
        self.num_heads = num_heads
        assert self.internal_dim % num_heads == 0, "num_heads must divide embedding_dim."

        self.q_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.k_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.v_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.out_proj = nn.Linear(self.internal_dim, embedding_dim)

    def _separate_heads(self, x: Tensor, num_heads: int) -> Tensor:
        b, n, c = x.shape
        x = x.reshape(b, n, num_heads, c // num_heads)
        return x.transpose(1, 2)  # B x N_heads x N_tokens x C_per_head

    def _recombine_heads(self, x: Tensor) -> Tensor:
        b, n_heads, n_tokens, c_per_head = x.shape
        x = x.transpose(1, 2)
        return x.reshape(b, n_tokens, n_heads * c_per_head)  # B x N_tokens x C

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        # Input projections
        q = self.q_proj(q)
        k = self.k_proj(k)
        v = self.v_proj(v)

        # Separate into heads
        q = self._separate_heads(q, self.num_heads)
        k = self._separate_heads(k, self.num_heads)
        v = self._separate_heads(v, self.num_heads)

        # Attention
        _, _, _, c_per_head = q.shape
        attn = q @ k.permute(0, 1, 3, 2)  # B x N_heads x N_tokens x N_tokens
        attn = attn / math.sqrt(c_per_head)
        attn = torch.softmax(attn, dim=-1)

        # Get output
        out = attn @ v
        out = self._recombine_heads(out)
        out = self.out_proj(out)

        return out

class MLPBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        mlp_dim: int,
        act: Type[nn.Module] = nn.GELU,
    ) -> None:
        super().__init__()
        self.lin1 = nn.Linear(embedding_dim, mlp_dim)
        self.lin2 = nn.Linear(mlp_dim, embedding_dim)
        self.act = act()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(self.act(self.lin1(x)))

class TwoWayAttentionBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        mlp_dim: int = 2048,
        activation: Type[nn.Module] = nn.ReLU,
        attention_downsample_rate: int = 2,
        skip_first_layer_pe: bool = False,
    ) -> None:
        """
        A transformer block with four layers: (1) self-attention of sparse
        inputs, (2) cross attention of sparse inputs to dense inputs, (3) mlp
        block on sparse inputs, and (4) cross attention of dense inputs to sparse
        inputs.

        Arguments:
          embedding_dim (int): the channel dimension of the embeddings
          num_heads (int): the number of heads in the attention layers
          mlp_dim (int): the hidden dimension of the mlp block
          activation (nn.Module): the activation of the mlp block
          skip_first_layer_pe (bool): skip the PE on the first layer
        """
        super().__init__()
        self.self_attn = Attention2(embedding_dim, num_heads)
        self.norm1 = nn.LayerNorm(embedding_dim)

        self.cross_attn_token_to_image = Attention2(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate
        )
        self.norm2 = nn.LayerNorm(embedding_dim)

        self.mlp = MLPBlock(embedding_dim, mlp_dim, activation)
        self.norm3 = nn.LayerNorm(embedding_dim)

        self.norm4 = nn.LayerNorm(embedding_dim)
        self.cross_attn_image_to_token = Attention2(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate
        )

        self.skip_first_layer_pe = skip_first_layer_pe

    def forward(
        self, queries: Tensor, keys: Tensor, query_pe: Tensor, key_pe: Tensor
    ) -> Tuple[Tensor, Tensor]:
        # Self attention block
        if self.skip_first_layer_pe:
            queries = self.self_attn(q=queries, k=queries, v=queries)
        else:
            q = queries + query_pe
            attn_out = self.self_attn(q=q, k=q, v=queries)
            queries = queries + attn_out
        queries = self.norm1(queries)

        # Cross attention block, tokens attending to image embedding
        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_token_to_image(q=q, k=k, v=keys)
        queries = queries + attn_out
        queries = self.norm2(queries)

        # MLP block
        mlp_out = self.mlp(queries)
        queries = queries + mlp_out
        queries = self.norm3(queries)

        # Cross attention block, image embedding attending to tokens
        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_image_to_token(q=k, k=q, v=queries)
        keys = keys + attn_out
        keys = self.norm4(keys)

        return queries, keys

class PositionEmbeddingRandom(nn.Module):
    """
    Positional encoding using random spatial frequencies.
    """
    def __init__(self, num_pos_feats: int = 128, scale: Optional[float] = None) -> None:
        super().__init__()
        if scale is None or scale <= 0.0:
            scale = 1.0
        self.register_buffer(
            "positional_encoding_gaussian_matrix",
            scale * torch.randn((2, num_pos_feats)),
        )

    def _pe_encoding(self, coords: torch.Tensor) -> torch.Tensor:
        """Positionally encode points that are normalized to [0,1]."""
        coords = 2 * coords - 1
        coords = coords @ self.positional_encoding_gaussian_matrix
        coords = 2 * np.pi * coords
        return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)

    def forward(self, size: Tuple[int, int]) -> torch.Tensor:
        """Generate positional encoding for a grid of the specified size."""
        h, w = size
        device = self.positional_encoding_gaussian_matrix.device
        dtype = self.positional_encoding_gaussian_matrix.dtype
        grid = torch.ones((h, w), device=device, dtype=dtype)
        y_embed = grid.cumsum(dim=0) - 0.5
        x_embed = grid.cumsum(dim=1) - 0.5
        y_embed = y_embed / h
        x_embed = x_embed / w
        pe = self._pe_encoding(torch.stack([x_embed, y_embed], dim=-1))
        return pe.reshape(1, h*w, -1)  # [1, 6400, 256]

class EfficientAFF(nn.Module):
    def __init__(
        self,
        depth: int,
        embedding_dim: int,
        num_heads: int,
        mlp_dim: int,
        activation: Type[nn.Module] = nn.ReLU,
        attention_downsample_rate: int = 2,
        feature_dim = [128,256,512],
    ) -> None:
        """
        A transformer decoder that attends to an input image using
        queries whose positional embedding is supplied.

        Args:
          depth (int): number of layers in the transformer
          embedding_dim (int): the channel dimension for the input embeddings
          num_heads (int): the number of heads for multihead attention. Must
            divide embedding_dim
          mlp_dim (int): the channel dimension internal to the MLP block
          activation (nn.Module): the activation to use in the MLP block
        """
        super().__init__()
        self.depth = depth
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.layer1 = nn.ModuleList()
        self.layer2 = nn.ModuleList()
        self.layer3 = nn.ModuleList()
        
        for i in range(depth):
            self.layer1.append(
                TwoWayAttentionBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    activation=activation,
                    attention_downsample_rate=attention_downsample_rate,
                    skip_first_layer_pe=(i == 0),
                )
            )
            self.layer2.append(
                TwoWayAttentionBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    activation=activation,
                    attention_downsample_rate=attention_downsample_rate,
                    skip_first_layer_pe=(i == 0),
                )
            )
            self.layer3.append(
                TwoWayAttentionBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    activation=activation,
                    attention_downsample_rate=attention_downsample_rate,
                    skip_first_layer_pe=(i == 0),
                )
            )
            self.pos_embed = PositionEmbeddingRandom(num_pos_feats=embedding_dim // 2)  # num_pos_feats 是位置编码的维度
            
            self.proj = nn.ModuleList()
            # [nn.Conv2d(i, embedding_dim, kernel_size=1, stride=1, padding=0) for i in feature_dim]
            for i in feature_dim:
                self.proj.append(nn.Conv2d(i, embedding_dim, kernel_size=1, stride=1, padding=0))

    def forward(
        self,
        image_embedding: [Tensor,Tensor,Tensor]
    ) -> Tensor:
        l = len(image_embedding)
        device = image_embedding[0].device
        # 先通过一个proj，将所有特征映射到embedding_dim维度
        hw = [x.shape[-2:] for x in image_embedding]
        image_embedding = [self.proj[i](image_embedding[i]) for i in range(l)]
        image_embedding = [image_embedding[i].flatten(2).permute(0, 2, 1) for i in range(l)]
        pe = [self.pos_embed(hw[i]).to(device) for i in range(l)]
        
        # Apply transformer blocks and final layernorm
        id1, id2 = 2, 1
        for layer in self.layer1:
            image_embedding[id1], image_embedding[id2] = layer(
                queries=image_embedding[id1],
                keys=image_embedding[id2],
                query_pe=pe[id1],
                key_pe=pe[id2],
            )
        
        id1, id2 = 1, 0
        for layer in self.layer2:
            image_embedding[id1], image_embedding[id2] = layer(
                queries=image_embedding[id1],
                keys=image_embedding[id2],
                query_pe=pe[id1],
                key_pe=pe[id2],
            )

        id1, id2 = 1, 2
        for layer in self.layer1:
            image_embedding[id1], image_embedding[id2] = layer(
                queries=image_embedding[id1],
                keys=image_embedding[id2],
                query_pe=pe[id1],
                key_pe=pe[id2],
            )

        # concat
        return torch.concat(image_embedding, dim=1), hw

class DFL(nn.Module):
    """
    Integral module of Distribution Focal Loss (DFL).

    Proposed in Generalized Focal Loss https://ieeexplore.ieee.org/document/9792391
    """

    def __init__(self, c1=16):
        """Initialize a convolutional layer with a given number of input channels."""
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        """Applies a transformer layer on input tensor 'x' and returns a tensor."""
        b, c, a = x.shape  # batch, channels, anchors
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)
        # return self.conv(x.view(b, self.c1, 4, a).softmax(1)).view(b, 4, a)


class Proto(nn.Module):
    """YOLOv8 mask Proto module for segmentation models."""

    def __init__(self, c1, c_=256, c2=32):
        """
        Initializes the YOLOv8 mask Proto module with specified number of protos and masks.

        Input arguments are ch_in, number of protos, number of masks.
        """
        super().__init__()
        self.cv1 = Conv(c1, c_, k=3)
        self.upsample = nn.ConvTranspose2d(c_, c_, 2, 2, 0, bias=True)  # nn.Upsample(scale_factor=2, mode='nearest')
        self.cv2 = Conv(c_, c_, k=3)
        self.cv3 = Conv(c_, c2)

    def forward(self, x):
        """Performs a forward pass through layers using an upsampled input image."""
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


class HGStem(nn.Module):
    """
    StemBlock of PPHGNetV2 with 5 convolutions and one maxpool2d.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1, cm, c2):
        """Initialize the SPP layer with input/output channels and specified kernel sizes for max pooling."""
        super().__init__()
        self.stem1 = Conv(c1, cm, 3, 2, act=nn.ReLU())
        self.stem2a = Conv(cm, cm // 2, 2, 1, 0, act=nn.ReLU())
        self.stem2b = Conv(cm // 2, cm, 2, 1, 0, act=nn.ReLU())
        self.stem3 = Conv(cm * 2, cm, 3, 2, act=nn.ReLU())
        self.stem4 = Conv(cm, c2, 1, 1, act=nn.ReLU())
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0, ceil_mode=True)

    def forward(self, x):
        """Forward pass of a PPHGNetV2 backbone layer."""
        x = self.stem1(x)
        x = F.pad(x, [0, 1, 0, 1])
        x2 = self.stem2a(x)
        x2 = F.pad(x2, [0, 1, 0, 1])
        x2 = self.stem2b(x2)
        x1 = self.pool(x)
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        x = self.stem4(x)
        return x


class HGBlock(nn.Module):
    """
    HG_Block of PPHGNetV2 with 2 convolutions and LightConv.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1, cm, c2, k=3, n=6, lightconv=False, shortcut=False, act=nn.ReLU()):
        """Initializes a CSP Bottleneck with 1 convolution using specified input and output channels."""
        super().__init__()
        block = LightConv if lightconv else Conv
        self.m = nn.ModuleList(block(c1 if i == 0 else cm, cm, k=k, act=act) for i in range(n))
        self.sc = Conv(c1 + n * cm, c2 // 2, 1, 1, act=act)  # squeeze conv
        self.ec = Conv(c2 // 2, c2, 1, 1, act=act)  # excitation conv
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Forward pass of a PPHGNetV2 backbone layer."""
        y = [x]
        y.extend(m(y[-1]) for m in self.m)
        y = self.ec(self.sc(torch.cat(y, 1)))
        return y + x if self.add else y


class SPP(nn.Module):
    """Spatial Pyramid Pooling (SPP) layer https://arxiv.org/abs/1406.4729."""

    def __init__(self, c1, c2, k=(5, 9, 13)):
        """Initialize the SPP layer with input/output channels and pooling kernel sizes."""
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x):
        """Forward pass of the SPP layer, performing spatial pyramid pooling."""
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    def __init__(self, c1, c2, k=5):
        """
        Initializes the SPPF layer with given input/output channels and kernel size.

        This module is equivalent to SPP(k=(5, 9, 13)).
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        """Forward pass through Ghost Convolution block."""
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))


class C1(nn.Module):
    """CSP Bottleneck with 1 convolution."""

    def __init__(self, c1, c2, n=1):
        """Initializes the CSP Bottleneck with configurations for 1 convolution with arguments ch_in, ch_out, number."""
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*(Conv(c2, c2, 3) for _ in range(n)))

    def forward(self, x):
        """Applies cross-convolutions to input in the C3 module."""
        y = self.cv1(x)
        return self.m(y) + y


class C2(nn.Module):
    """CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes the CSP Bottleneck with 2 convolutions module with arguments ch_in, ch_out, number, shortcut,
        groups, expansion.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1)  # optional act=FReLU(c2)
        # self.attention = ChannelAttention(2 * self.c)  # or SpatialAttention()
        self.m = nn.Sequential(*(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((self.m(a), b), 1))


class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initialize CSP bottleneck layer with two convolutions with arguments ch_in, ch_out, number, shortcut, groups,
        expansion.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3x(C3):
    """C3 module with cross-convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3TR instance and set default parameters."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.c_ = int(c2 * e)
        self.m = nn.Sequential(*(Bottleneck(self.c_, self.c_, shortcut, g, k=((1, 3), (3, 1)), e=1) for _ in range(n)))

class C3k2(C2f):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initializes the C3k2 module, a faster CSP Bottleneck with 2 convolutions and optional C3k blocks."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck(self.c, self.c, shortcut, g) for _ in range(n)
        )


class C3k(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        """Initializes the C3k module with specified channels, number of layers, and configurations."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        # self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))

class Attention(nn.Module):
    """
    Attention module that performs self-attention on the input tensor.

    Args:
        dim (int): The input tensor dimension.
        num_heads (int): The number of attention heads.
        attn_ratio (float): The ratio of the attention key dimension to the head dimension.

    Attributes:
        num_heads (int): The number of attention heads.
        head_dim (int): The dimension of each attention head.
        key_dim (int): The dimension of the attention key.
        scale (float): The scaling factor for the attention scores.
        qkv (Conv): Convolutional layer for computing the query, key, and value.
        proj (Conv): Convolutional layer for projecting the attended values.
        pe (Conv): Convolutional layer for positional encoding.
    """

    def __init__(self, dim, num_heads=8, attn_ratio=0.5):
        """Initializes multi-head attention module with query, key, and value convolutions and positional encoding."""
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim**-0.5
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x):
        """
        Forward pass of the Attention module.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            (torch.Tensor): The output tensor after self-attention.
        """
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )

        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        x = self.proj(x)
        return x
class PSABlock(nn.Module):
    """
    PSABlock class implementing a Position-Sensitive Attention block for neural networks.

    This class encapsulates the functionality for applying multi-head attention and feed-forward neural network layers
    with optional shortcut connections.

    Attributes:
        attn (Attention): Multi-head attention module.
        ffn (nn.Sequential): Feed-forward neural network module.
        add (bool): Flag indicating whether to add shortcut connections.

    Methods:
        forward: Performs a forward pass through the PSABlock, applying attention and feed-forward layers.

    Examples:
        Create a PSABlock and perform a forward pass
        >>> psablock = PSABlock(c=128, attn_ratio=0.5, num_heads=4, shortcut=True)
        >>> input_tensor = torch.randn(1, 128, 32, 32)
        >>> output_tensor = psablock(input_tensor)
    """

    def __init__(self, c, attn_ratio=0.5, num_heads=4, shortcut=True) -> None:
        """Initializes the PSABlock with attention and feed-forward layers for enhanced feature extraction."""
        super().__init__()

        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut

    def forward(self, x):
        """Executes a forward pass through PSABlock, applying attention and feed-forward layers to the input tensor."""
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x
class C2PSA(nn.Module):
    """
    C2PSA module with attention mechanism for enhanced feature extraction and processing.

    This module implements a convolutional block with attention mechanisms to enhance feature extraction and processing
    capabilities. It includes a series of PSABlock modules for self-attention and feed-forward operations.

    Attributes:
        c (int): Number of hidden channels.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c.
        m (nn.Sequential): Sequential container of PSABlock modules for attention and feed-forward operations.

    Methods:
        forward: Performs a forward pass through the C2PSA module, applying attention and feed-forward operations.

    Notes:
        This module essentially is the same as PSA module, but refactored to allow stacking more PSABlock modules.

    Examples:
        >>> c2psa = C2PSA(c1=256, c2=256, n=3, e=0.5)
        >>> input_tensor = torch.randn(1, 256, 64, 64)
        >>> output_tensor = c2psa(input_tensor)
    """

    def __init__(self, c1, c2, n=1, e=0.5):
        """Initializes the C2PSA module with specified input/output channels, number of layers, and expansion ratio."""
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n)))

    def forward(self, x):
        """Processes the input tensor 'x' through a series of PSA blocks and returns the transformed tensor."""
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))

class RepC3(nn.Module):
    """Rep C3."""

    def __init__(self, c1, c2, n=3, e=1.0):
        """Initialize CSP Bottleneck with a single convolution using input channels, output channels, and number."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(*[RepConv(c_, c_) for _ in range(n)])
        self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()

    def forward(self, x):
        """Forward pass of RT-DETR neck layer."""
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class C3TR(C3):
    """C3 module with TransformerBlock()."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3Ghost module with GhostBottleneck()."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = TransformerBlock(c_, c_, 4, n)


class C3Ghost(C3):
    """C3 module with GhostBottleneck()."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize 'SPP' module with various pooling sizes for spatial pyramid pooling."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(GhostBottleneck(c_, c_) for _ in range(n)))


class GhostBottleneck(nn.Module):
    """Ghost Bottleneck https://github.com/huawei-noah/ghostnet."""

    def __init__(self, c1, c2, k=3, s=1):
        """Initializes GhostBottleneck module with arguments ch_in, ch_out, kernel, stride."""
        super().__init__()
        c_ = c2 // 2
        self.conv = nn.Sequential(
            GhostConv(c1, c_, 1, 1),  # pw
            DWConv(c_, c_, k, s, act=False) if s == 2 else nn.Identity(),  # dw
            GhostConv(c_, c2, 1, 1, act=False))  # pw-linear
        self.shortcut = nn.Sequential(DWConv(c1, c1, k, s, act=False), Conv(c1, c2, 1, 1,
                                                                            act=False)) if s == 2 else nn.Identity()

    def forward(self, x):
        """Applies skip connection and concatenation to input tensor."""
        return self.conv(x) + self.shortcut(x)


class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a bottleneck module with given input/output channels, shortcut option, group, kernels, and
        expansion.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """'forward()' applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class BottleneckCSP(nn.Module):
    """CSP Bottleneck https://github.com/WongKinYiu/CrossStagePartialNetworks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes the CSP Bottleneck given arguments for ch_in, ch_out, number, shortcut, groups, expansion."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = nn.Conv2d(c1, c_, 1, 1, bias=False)
        self.cv3 = nn.Conv2d(c_, c_, 1, 1, bias=False)
        self.cv4 = Conv(2 * c_, c2, 1, 1)
        self.bn = nn.BatchNorm2d(2 * c_)  # applied to cat(cv2, cv3)
        self.act = nn.SiLU()
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x):
        """Applies a CSP bottleneck with 3 convolutions."""
        y1 = self.cv3(self.m(self.cv1(x)))
        y2 = self.cv2(x)
        return self.cv4(self.act(self.bn(torch.cat((y1, y2), 1))))

################################### RT-DETR PResnet ###################################
def get_activation(act: str, inpace: bool=True):
    '''get activation
    '''
    act = act.lower()
    
    if act == 'silu':
        m = nn.SiLU()

    elif act == 'relu':
        m = nn.ReLU()

    elif act == 'leaky_relu':
        m = nn.LeakyReLU()

    elif act == 'silu':
        m = nn.SiLU()
    
    elif act == 'gelu':
        m = nn.GELU()
        
    elif act is None:
        m = nn.Identity()
    
    elif isinstance(act, nn.Module):
        m = act

    else:
        raise RuntimeError('')  

    if hasattr(m, 'inplace'):
        m.inplace = inpace
    
    return m 

class ConvNormLayer(nn.Module):
    def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
        super().__init__()
        self.conv = nn.Conv2d(
            ch_in, 
            ch_out, 
            kernel_size, 
            stride, 
            padding=(kernel_size-1)//2 if padding is None else padding, 
            bias=bias)
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.Identity() if act is None else get_activation(act) 

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))
    
    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='d'):
        super().__init__()

        self.shortcut = shortcut

        if not shortcut:
            if variant == 'd' and stride == 2:
                self.short = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(ch_in, ch_out, 1, 1))
                ]))
            else:
                self.short = ConvNormLayer(ch_in, ch_out, 1, stride)

        self.branch2a = ConvNormLayer(ch_in, ch_out, 3, stride, act=act)
        self.branch2b = ConvNormLayer(ch_out, ch_out, 3, 1, act=None)
        self.act = nn.Identity() if act is None else get_activation(act) 


    def forward(self, x):
        out = self.branch2a(x)
        out = self.branch2b(out)
        if self.shortcut:
            short = x
        else:
            short = self.short(x)
        
        out = out + short
        out = self.act(out)

        return out


class BottleNeck(nn.Module):
    expansion = 4

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='d'):
        super().__init__()

        if variant == 'a':
            stride1, stride2 = stride, 1
        else:
            stride1, stride2 = 1, stride

        width = ch_out 

        self.branch2a = ConvNormLayer(ch_in, width, 1, stride1, act=act)
        self.branch2b = ConvNormLayer(width, width, 3, stride2, act=act)
        self.branch2c = ConvNormLayer(width, ch_out * self.expansion, 1, 1)

        self.shortcut = shortcut
        if not shortcut:
            if variant == 'd' and stride == 2:
                self.short = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(ch_in, ch_out * self.expansion, 1, 1))
                ]))
            else:
                self.short = ConvNormLayer(ch_in, ch_out * self.expansion, 1, stride)

        self.act = nn.Identity() if act is None else get_activation(act) 

    def forward(self, x):
        out = self.branch2a(x)
        out = self.branch2b(out)
        out = self.branch2c(out)

        if self.shortcut:
            short = x
        else:
            short = self.short(x)

        out = out + short
        out = self.act(out)

        return out


class Blocks(nn.Module):
    def __init__(self, ch_in, ch_out, block, count, stage_num, act='relu', variant='d'):
        super().__init__()

        self.blocks = nn.ModuleList()
        for i in range(count):
            self.blocks.append(
                block(
                    ch_in, 
                    ch_out,
                    stride=2 if i == 0 and stage_num != 2 else 1, 
                    shortcut=False if i == 0 else True,
                    variant=variant,
                    act=act)
            )
            if i == 0:
                ch_in = ch_out * block.expansion

    def forward(self, x):
        out = x
        for block in self.blocks:
            out = block(out)
        return out