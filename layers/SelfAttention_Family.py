from idlelib.query import Query

import torch
import torch.nn as nn
import numpy as np
import math
import torch.nn.functional as F
from math import sqrt

from sympy.codegen import Print

from utils.masking import TriangularCausalMask, ProbMask
from reformer_pytorch import LSHSelfAttention
from einops import rearrange, repeat
from utils.rotary import apply_rotary_emb


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=1, repeats=n_rep)"""
    bs, n_kv_heads, slen, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, None, :, :]
        .expand(bs, n_kv_heads, n_rep, slen, head_dim)
        .reshape(bs, n_kv_heads * n_rep, slen, head_dim)
    )

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine=True, memory_efficient=False):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter('weight', None)

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        if self.weight is not None:
            output = output * self.weight
        return output

    def extra_repr(self) -> str:
        return f'dim={self.dim}, eps={self.eps}, elementwise_affine={self.elementwise_affine}'


class DSAttention(nn.Module):
    '''De-stationary Attention'''

    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super(DSAttention, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)

        tau = 1.0 if tau is None else tau.unsqueeze(
            1).unsqueeze(1)  # B x 1 x 1 x 1
        delta = 0.0 if delta is None else delta.unsqueeze(
            1).unsqueeze(1)  # B x 1 x 1 x S

        # De-stationary Attention, rescaling pre-softmax score with learned de-stationary factors
        scores = torch.einsum("blhe,bshe->bhls", queries, keys) * tau + delta

        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, device=queries.device)

            scores.masked_fill_(attn_mask.mask, -np.inf)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return V.contiguous(), A
        else:
            return V.contiguous(), None


class FullAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super(FullAttention, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)

        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, device=queries.device)

            scores.masked_fill_(attn_mask.mask, -np.inf)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return V.contiguous(), A
        else:
            return V.contiguous(), None


class ProbAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super(ProbAttention, self).__init__()
        self.factor = factor
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def _prob_QK(self, Q, K, sample_k, n_top):  # n_top: c*ln(L_q)
        # Q [B, H, L, D]
        B, H, L_K, E = K.shape
        _, _, L_Q, _ = Q.shape

        # calculate the sampled Q_K
        K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, E)
        # real U = U_part(factor*ln(L_k))*L_q
        index_sample = torch.randint(L_K, (L_Q, sample_k))
        K_sample = K_expand[:, :, torch.arange(
            L_Q).unsqueeze(1), index_sample, :]
        Q_K_sample = torch.matmul(
            Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze()

        # find the Top_k query with sparisty measurement
        M = Q_K_sample.max(-1)[0] - torch.div(Q_K_sample.sum(-1), L_K)
        M_top = M.topk(n_top, sorted=False)[1]

        # use the reduced Q to calculate Q_K
        Q_reduce = Q[torch.arange(B)[:, None, None],
                   torch.arange(H)[None, :, None],
                   M_top, :]  # factor*ln(L_q)
        Q_K = torch.matmul(Q_reduce, K.transpose(-2, -1))  # factor*ln(L_q)*L_k

        return Q_K, M_top

    def _get_initial_context(self, V, L_Q):
        B, H, L_V, D = V.shape
        if not self.mask_flag:
            # V_sum = V.sum(dim=-2)
            V_sum = V.mean(dim=-2)
            contex = V_sum.unsqueeze(-2).expand(B, H,
                                                L_Q, V_sum.shape[-1]).clone()
        else:  # use mask
            # requires that L_Q == L_V, i.e. for self-attention only
            assert (L_Q == L_V)
            contex = V.cumsum(dim=-2)
        return contex

    def _update_context(self, context_in, V, scores, index, L_Q, attn_mask):
        B, H, L_V, D = V.shape

        if self.mask_flag:
            attn_mask = ProbMask(B, H, L_Q, index, scores, device=V.device)
            scores.masked_fill_(attn_mask.mask, -np.inf)

        attn = torch.softmax(scores, dim=-1)  # nn.Softmax(dim=-1)(scores)

        context_in[torch.arange(B)[:, None, None],
        torch.arange(H)[None, :, None],
        index, :] = torch.matmul(attn, V).type_as(context_in)
        if self.output_attention:
            attns = (torch.ones([B, H, L_V, L_V]) /
                     L_V).type_as(attn).to(attn.device)
            attns[torch.arange(B)[:, None, None], torch.arange(H)[
                                                  None, :, None], index, :] = attn
            return context_in, attns
        else:
            return context_in, None

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L_Q, H, D = queries.shape
        _, L_K, _, _ = keys.shape

        queries = queries.transpose(2, 1)
        keys = keys.transpose(2, 1)
        values = values.transpose(2, 1)

        U_part = self.factor * \
                 np.ceil(np.log(L_K)).astype('int').item()  # c*ln(L_k)
        u = self.factor * \
            np.ceil(np.log(L_Q)).astype('int').item()  # c*ln(L_q)

        U_part = U_part if U_part < L_K else L_K
        u = u if u < L_Q else L_Q

        scores_top, index = self._prob_QK(
            queries, keys, sample_k=U_part, n_top=u)

        # add scale factor
        scale = self.scale or 1. / sqrt(D)
        if scale is not None:
            scores_top = scores_top * scale
        # get the context
        context = self._get_initial_context(values, L_Q)
        # update the context with selected top_k queries
        context, attn = self._update_context(
            context, values, scores_top, index, L_Q, attn_mask)

        return context.contiguous(), attn


class DiffAttention(nn.Module):
    """
    Differential Attention (TSLib-compatible)
    Drop-in replacement for FullAttention
    """

    def __init__(
        self,
        mask_flag=True,
        factor=5,                  # unused, for compatibility
        scale=None,
        attention_dropout=0.1,
        output_attention=False,
        depth=0,
        norm_type="rms",           # "rms" | "group"
        num_groups=1,
    ):
        super().__init__()

        self.mask_flag = mask_flag
        self.scale = scale
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

        # ---- λ_init (paper) ----
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * depth)

        # ---- learnable λ params (shared across heads) ----
        self.lambda_q1 = nn.Parameter(torch.zeros(1).normal_(0, 0.1))
        self.lambda_k1 = nn.Parameter(torch.zeros(1).normal_(0, 0.1))
        self.lambda_q2 = nn.Parameter(torch.zeros(1).normal_(0, 0.1))
        self.lambda_k2 = nn.Parameter(torch.zeros(1).normal_(0, 0.1))

        self.norm_type = norm_type
        self.num_groups = num_groups
        self.norm = None  # lazy init

    def _build_norm(self, D, device):
        """
        Lazy norm initialization (because D is unknown at init time)
        """
        if self.norm is not None:
            return

        if self.norm_type == "rms":
            self.norm = RMSNorm(D, eps=1e-5).to(device)
        elif self.norm_type == "group":
            self.norm = nn.GroupNorm(
                num_groups=self.num_groups,
                num_channels=D,
                eps=1e-5,
                affine=True
            ).to(device)
        else:
            raise ValueError(f"Unknown norm_type: {self.norm_type}")

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        """
        queries: [B, L, H, D]
        keys:    [B, S, H, D]
        values:  [B, S, H, D]
        """

        B, L, H, D = queries.shape
        S = keys.size(1)

        assert D % 2 == 0, "DiffAttention requires even head dimension"
        d_half = D // 2

        # ---- split Q / K ----
        Q1, Q2 = queries[..., :d_half], queries[..., d_half:]
        K1, K2 = keys[..., :d_half], keys[..., d_half:]

        scale = self.scale or (1.0 / math.sqrt(d_half))

        # ---- attention logits ----
        A1 = torch.einsum("blhd,bshd->bhls", Q1, K1)
        A2 = torch.einsum("blhd,bshd->bhls", Q2, K2)

        # ---- mask ----
        if self.mask_flag and attn_mask is not None:
            neg_inf = torch.finfo(A1.dtype).min
            A1 = A1.masked_fill(attn_mask.mask, neg_inf)
            A2 = A2.masked_fill(attn_mask.mask, neg_inf)

        # ---- softmax ----
        P1 = torch.softmax(scale * A1, dim=-1)
        P2 = torch.softmax(scale * A2, dim=-1)

        # ---- λ (paper) ----
        lambda_1 = torch.exp(self.lambda_q1 * self.lambda_k1)
        lambda_2 = torch.exp(self.lambda_q2 * self.lambda_k2)
        lambda_full = lambda_1 - lambda_2 + self.lambda_init

        # ## ---- split V (2D) ----
        # V1, V2 = values[..., :D], values[..., D:]
        #
        # ## ---- differential value aggregation ----
        # out1 = torch.einsum("bhls,bshd->blhd", P1, V1)
        # out2 = torch.einsum("bhls,bshd->blhd", P2, V2)
        #
        # out = out1 - lambda_full * out2  # scale λ
        # out = self.dropout(out)

        # ---- differential attention ----
        attn = P1 - lambda_full * P2
        attn = self.dropout(attn)

        # ---- apply V ----
        out = torch.einsum("bhls,bshd->blhd", attn, values)

        # ---- norm + scale ----
        self._build_norm(D, out.device)
        out = self.norm(out)
        out = out * (1.0 - self.lambda_init)

        # if self.output_attention:
        #     return out.contiguous(), attn
        # else:
        #     return out.contiguous(), None

        return out.contiguous(), None



class DiffAttentionStrong(nn.Module):
    def __init__(
        self,
        d_head,
        n_heads,
        depth,
        dropout=0.1,
        causal=False,
        norm_type="rms",   # "rms"
    ):
        super().__init__()

        self.d_head = d_head
        self.n_heads = n_heads
        self.scale = d_head ** -0.5
        self.causal = causal
        self.dropout = nn.Dropout(dropout)

        # depth-aware λ init
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * depth)

        # head-wise λ parameters
        self.lambda_q1 = nn.Parameter(torch.randn(n_heads, d_head // 2) * 0.1)
        self.lambda_k1 = nn.Parameter(torch.randn(n_heads, d_head // 2) * 0.1)
        self.lambda_q2 = nn.Parameter(torch.randn(n_heads, d_head // 2) * 0.1)
        self.lambda_k2 = nn.Parameter(torch.randn(n_heads, d_head // 2) * 0.1)

        # normalization on value output
        self.norm = RMSNorm(self.n_heads * self.d_head, eps=1e-5, elementwise_affine=True)


    def forward(self, queries, keys, values, attn_mask=None, **kwargs):
        """
        queries, keys, values: [B, L/S, H, D]
        """
        B, L, H, D = queries.shape
        S = keys.shape[1]

        # split into two sub-heads
        q = queries.view(B, L, H, 2, D // 2)
        k = keys.view(B, S, H, 2, D // 2)
        v = values.view(B, S, H, 2, D // 2)

        q = q * self.scale

        # attention scores
        attn = torch.einsum("blhpd,bshpd->bhpls", q, k)

        if attn_mask is not None:
            attn = attn + attn_mask.unsqueeze(1).unsqueeze(2)

        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # λ (head-wise scalar)
        lambda_1 = torch.exp(
            torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1)
        )  # [H]
        lambda_2 = torch.exp(
            torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1)
        )

        lambda_full = lambda_1 - lambda_2 + self.lambda_init
        lambda_full = lambda_full.view(1, H, 1, 1)

        # differential attention
        attn_diff = attn[:, :, 0] - lambda_full * attn[:, :, 1]

        # apply attention
        out = torch.einsum("bhls,bshpd->blhpd", attn_diff, v)

        out = out.reshape(B, L, self.n_heads * self.d_head)
        # norm + rescale
        out = self.norm(out)

        out = out * (1 - self.lambda_init)

        return out, attn_diff


class DiffAttentionInner(nn.Module):
    """
    Differential Attention (paper-aligned, TSLib inner_attention)
    """

    def __init__(
        self,
        d_head,
        n_heads,
        depth,
        dropout=0.0,
        use_rope=True,
    ):
        super().__init__()

        self.d_head = d_head
        self.n_heads = n_heads
        self.scale = d_head ** -0.5
        self.use_rope = use_rope
        self.dropout = nn.Dropout(dropout)

        # Variable-aware gate
        self.var_gate = nn.Sequential(
            nn.Linear(1, 16),
            nn.GELU(),
            nn.Linear(16, 1)
        )

        # depth-aware λ
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * depth)

        # head-wise λ
        self.lambda_q1 = nn.Parameter(torch.zeros(self.d_head, dtype=torch.float32).normal_(mean=0,std=0.1))
        self.lambda_k1 = nn.Parameter(torch.zeros(self.d_head, dtype=torch.float32).normal_(mean=0,std=0.1))
        self.lambda_q2 = nn.Parameter(torch.zeros(self.d_head, dtype=torch.float32).normal_(mean=0,std=0.1))
        self.lambda_k2 = nn.Parameter(torch.zeros(self.d_head, dtype=torch.float32).normal_(mean=0,std=0.1))

        # RMSNorm on value output (per head)
        self.subln = RMSNorm(2 * self.d_head, eps=1e-5, elementwise_affine=True)

    def forward(self, q, k, v, attn_mask=None, **kwargs):
        B, _, L, _ = q.shape  # q: [B, 2H, L, D]; k: [B, 2H, S, D]; v: [B, H,  S, 2D]
        _, _, S, _ = k.shape

        q = q * self.scale

        attn = torch.matmul(q, k.transpose(-1, -2))
        # print(attn.shape)

        if attn_mask is None:
            attn_mask = torch.triu(
                torch.zeros([L, S])
                .float()
                .fill_(float("-inf"))
                .type_as(attn),
                1 + S - L,
            )
        # print(attn_mask.shape)
        # attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, tgt_len, src_len]
        # attn_mask = attn_mask.expand(B, 2 * self.n_heads, L, S)

        attn_weights = torch.nan_to_num(attn)
        attn_weights += attn_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).type_as(
            attn_weights
        )

        # λ
        lambda_1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1).float()).type_as(q)
        lambda_2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1).float()).type_as(q)

        lambda_full =  lambda_1 - lambda_2 + self.lambda_init
        # lambda_full = lambda_full.view(1, self.n_heads, 1, 1)
        #

        attn_weights = attn_weights.view(B, self.n_heads, 2, L, S)
        attn_weights = attn_weights[:, :, 0] -  lambda_full * attn_weights[:, :, 1]

        # apply to V (NO differential on V)
        out = torch.matmul(attn_weights, v)

        out = self.subln(out)
        out = out * (1 - self.lambda_init)
        out = out.transpose(1, 2).reshape(B, L, self.n_heads * 2 * self.d_head)

        return out, attn_weights

class FreDiffAttentionInner(nn.Module):
    """
    Differential Attention (paper-aligned, TSLib inner_attention)
    """

    def __init__(
            self,
            d_head,
            n_heads,
            depth,
            dropout=0.0,
            use_rope=True,
    ):
        super().__init__()

        self.d_head = d_head
        self.n_heads = n_heads
        self.scale = d_head ** -0.5
        self.use_rope = use_rope
        self.dropout = nn.Dropout(dropout)
        self.freq_gate = None

        # depth-aware λ
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * depth)

        # head-wise λ
        self.lambda_q1 = nn.Parameter(torch.zeros(self.d_head, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lambda_k1 = nn.Parameter(torch.zeros(self.d_head, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lambda_q2 = nn.Parameter(torch.zeros(self.d_head, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lambda_k2 = nn.Parameter(torch.zeros(self.d_head, dtype=torch.float32).normal_(mean=0, std=0.1))

        # RMSNorm on value output (per head)
        self.subln = RMSNorm(2 * self.d_head, eps=1e-5, elementwise_affine=True)

    def forward(self, q, k, v, attn_mask=None, **kwargs):
        B, _, L, _ = q.shape  # q: [B, 2H, L, D]; k: [B, 2H, S, D]; v: [B, H,  S, 2D]
        _, _, S, _ = k.shape
        # print(q.shape, k.shape, S)

        # q = q * self.scale


        attn = torch.matmul(q, k.transpose(-1, -2))
        # print(attn.shape)

        if attn_mask is None:
            attn_mask = torch.triu(
                torch.zeros([L, S])
                .float()
                .fill_(float("-inf"))
                .type_as(attn),
                1 + S - L,
            )
        # print(attn_mask.shape)

        attn_weights = torch.nan_to_num(attn)
        attn_weights += attn_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).type_as(
            attn_weights
        )

        # λ
        if self.freq_gate is None or self.freq_gate.shape[0] != S:
            self.freq_gate = nn.Parameter(torch.zeros(S).to(q.device))

        lambda_1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1).float()).type_as(q)
        lambda_2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1).float()).type_as(q)
        lambda_full = lambda_1 - lambda_2 + self.lambda_init
        lambda_freq = torch.sigmoid(lambda_full * self.freq_gate)

        attn_weights = attn_weights.view(B, self.n_heads, 2, L, S)
        attn_weights = attn_weights[:, :, 0] - lambda_freq.view(1,1,1,S) * attn_weights[:, :, 1]


        # apply to V (NO differential on V)
        out = torch.matmul(attn_weights, v)

        out = self.subln(out)
        out = out * (1 - self.lambda_init)
        out = out.transpose(1, 2).reshape(B, L, self.n_heads * 2 * self.d_head)

        return out, attn_weights



class SpectralDiffAttentionInner(nn.Module):
    """
    Spectral Differential Attention (SDA)
    """

    def __init__(
        self,
        d_head,
        n_heads,
        depth,
        dropout=0.0,
        use_rope=True,
    ):
        super().__init__()

        self.d_head = d_head
        self.n_heads = n_heads
        self.scale = d_head ** -0.5
        self.use_rope = use_rope
        self.dropout = nn.Dropout(dropout)

        # depth-aware lambda
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * depth)

        # lambda parameters
        self.lambda_q1 = nn.Parameter(torch.randn(self.d_head) * 0.1)
        self.lambda_k1 = nn.Parameter(torch.randn(self.d_head) * 0.1)
        self.lambda_q2 = nn.Parameter(torch.randn(self.d_head) * 0.1)
        self.lambda_k2 = nn.Parameter(torch.randn(self.d_head) * 0.1)

        # learnable cutoff frequency
        self.freq_cut = nn.Parameter(torch.tensor(0.3))

        self.subln = RMSNorm(2 * self.d_head, eps=1e-5, elementwise_affine=True)

    def forward(self, q, k, v, attn_mask=None, **kwargs):

        B, _, L, _ = q.shape
        _, _, S, _ = k.shape

        q = q * self.scale

        attn = torch.matmul(q, k.transpose(-1, -2))

        if attn_mask is None:
            attn_mask = torch.triu(
                torch.zeros([L, S], device=q.device).float().fill_(float("-inf")),
                1 + S - L,
            )

        attn = torch.nan_to_num(attn)
        attn = attn + attn_mask
        # print(attn.shape)

        # reshape for differential attention
        attn = attn.view(B, self.n_heads, 2, L, S)

        attn1 = attn[:, :, 0]
        attn2 = attn[:, :, 1]

        # frequency indices
        freq = torch.fft.rfftfreq(S * 2 - 2, d=1).to(q.device)[:S]

        cutoff = torch.sigmoid(self.freq_cut)
        low_mask = (freq < cutoff).float()
        high_mask = (freq >= cutoff).float()

        low_mask = low_mask.view(1, 1, 1, S)
        high_mask = high_mask.view(1, 1, 1, S)

        # band-wise softmax
        attn_low = F.softmax(attn1.masked_fill(high_mask.bool(), -1e9), dim=-1)
        # attn_low2 = F.softmax(attn2.masked_fill(high_mask.bool(), -1e9), dim=-1)

        attn_high1 = F.softmax(attn1.masked_fill(low_mask.bool(), -1e9), dim=-1)
        attn_high2 = F.softmax(attn2.masked_fill(low_mask.bool(), -1e9), dim=-1)

        # lambda
        lambda_1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1))
        lambda_2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2))

        lambda_full = lambda_1 - lambda_2 + self.lambda_init

        attn_high = attn_high1 - lambda_full * attn_high2

        # attn_weights = attn_low + attn_high  v1
        attn_weights = attn_low + attn_high

        out = torch.matmul(attn_weights, v)

        out = self.subln(out)
        out = out * (1 - self.lambda_init)

        out = out.transpose(1, 2).reshape(B, L, self.n_heads * 2 * self.d_head)

        return out, attn_weights


class DiffAttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, rope=None,
                 d_values=None):
        super().__init__()

        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.n_rep = 1 # 1
        self.query_projection = nn.Linear(d_model , d_model , bias=False)
        self.key_projection = nn.Linear(d_model , d_model // self.n_rep , bias=False)
        self.value_projection = nn.Linear(d_model , d_model // self.n_rep, bias=False)
        self.out_projection = nn.Linear(d_model, d_model, bias=False)
        self.proj_drop = nn.Dropout(0.1)
        self.n_heads = n_heads
        self.d_values = d_values
        self.rope = rope
        if self.n_rep == 1:
            num_kv_heads = self.n_heads
        elif self.n_rep == 2:
            num_kv_heads = self.n_heads // 2

        self.num_kv_heads = num_kv_heads

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        D = self.d_values // 2

        #print(queries.shape)

        queries = self.query_projection(queries).view(B, L, H * 2, D)
        #print(queries.shape)

        keys = self.key_projection(keys).view(B, S,  2 * self.num_kv_heads, D)
        values = self.value_projection(values).view(B, S, self.num_kv_heads, 2 * D)

        if self.rope is not None:
            queries = apply_rotary_emb(queries, interleaved=True)
            keys = apply_rotary_emb(keys, interleaved=True)

        queries = queries.transpose(1, 2)
        # print(queries.shape)
        keys = repeat_kv(keys.transpose(1, 2), self.n_rep)
        values = repeat_kv(values.transpose(1, 2), self.n_rep)

        out, attn = self.inner_attention(
            queries,
            keys,
            values,
            attn_mask,
            tau=tau,
            delta=delta
        )
        # out = out.view(B, L, H * D)


        return self.out_projection(out), attn

class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None,
                 d_values=None):
        super(AttentionLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads
        self.d_values = d_values


    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        # print(queries.shape)

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)
        # values = self.value_projection(values).view(B, S, H, 2 * self.d_values)

        out, attn = self.inner_attention(
            queries,
            keys,
            values,
            attn_mask,
            tau=tau,
            delta=delta
        )
        out = out.view(B, L, -1)

        return self.out_projection(out), attn


class ReformerLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None,
                 d_values=None, causal=False, bucket_size=4, n_hashes=4):
        super().__init__()
        self.bucket_size = bucket_size
        self.attn = LSHSelfAttention(
            dim=d_model,
            heads=n_heads,
            bucket_size=bucket_size,
            n_hashes=n_hashes,
            causal=causal
        )

    def fit_length(self, queries):
        # inside reformer: assert N % (bucket_size * 2) == 0
        B, N, C = queries.shape
        if N % (self.bucket_size * 2) == 0:
            return queries
        else:
            # fill the time series
            fill_len = (self.bucket_size * 2) - (N % (self.bucket_size * 2))
            return torch.cat([queries, torch.zeros([B, fill_len, C]).to(queries.device)], dim=1)

    def forward(self, queries, keys, values, attn_mask, tau, delta):
        # in Reformer: defalut queries=keys
        B, N, C = queries.shape
        queries = self.attn(self.fit_length(queries))[:, :N, :]
        return queries, None




class TwoStageAttentionLayer(nn.Module):
    '''
    The Two Stage Attention (TSA) Layer
    input/output shape: [batch_size, Data_dim(D), Seg_num(L), d_model]
    '''

    def __init__(self, configs,
                 seg_num, factor, d_model, n_heads, d_ff=None, dropout=0.1):
        super(TwoStageAttentionLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.time_attention = AttentionLayer(FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                                           output_attention=False), d_model, n_heads)
        self.dim_sender = AttentionLayer(FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                                       output_attention=False), d_model, n_heads)
        self.dim_receiver = AttentionLayer(FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                                         output_attention=False), d_model, n_heads)
        self.router = nn.Parameter(torch.randn(seg_num, factor, d_model))

        self.dropout = nn.Dropout(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)

        self.MLP1 = nn.Sequential(nn.Linear(d_model, d_ff),
                                  nn.GELU(),
                                  nn.Linear(d_ff, d_model))
        self.MLP2 = nn.Sequential(nn.Linear(d_model, d_ff),
                                  nn.GELU(),
                                  nn.Linear(d_ff, d_model))

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        # Cross Time Stage: Directly apply MSA to each dimension
        batch = x.shape[0]
        time_in = rearrange(x, 'b ts_d seg_num d_model -> (b ts_d) seg_num d_model')
        time_enc, attn = self.time_attention(
            time_in, time_in, time_in, attn_mask=None, tau=None, delta=None
        )
        dim_in = time_in + self.dropout(time_enc)
        dim_in = self.norm1(dim_in)
        dim_in = dim_in + self.dropout(self.MLP1(dim_in))
        dim_in = self.norm2(dim_in)

        # Cross Dimension Stage: use a small set of learnable vectors to aggregate and distribute messages to build the D-to-D connection
        dim_send = rearrange(dim_in, '(b ts_d) seg_num d_model -> (b seg_num) ts_d d_model', b=batch)
        batch_router = repeat(self.router, 'seg_num factor d_model -> (repeat seg_num) factor d_model', repeat=batch)
        dim_buffer, attn = self.dim_sender(batch_router, dim_send, dim_send, attn_mask=None, tau=None, delta=None)
        dim_receive, attn = self.dim_receiver(dim_send, dim_buffer, dim_buffer, attn_mask=None, tau=None, delta=None)
        dim_enc = dim_send + self.dropout(dim_receive)
        dim_enc = self.norm3(dim_enc)
        dim_enc = dim_enc + self.dropout(self.MLP2(dim_enc))
        dim_enc = self.norm4(dim_enc)

        final_out = rearrange(dim_enc, '(b seg_num) ts_d d_model -> b ts_d seg_num d_model', b=batch)

        return final_out








