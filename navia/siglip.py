"""NAVIA-SigLIP wrapper.

Implements NAVIA on top of a timm SigLIP-style ImageNet-1K classifier.

SigLIP has no [CLS] token. The shallow-layer [CLS]-bias augmentation used in the
ViT version of NAVIA is replaced by a MAP-guided patch-token bias:

    a_l = softmax( T_l @ q_map / sqrt(D), dim=1 )         # [B, N_l]
    T_l = T_l + beta * a_l.unsqueeze(-1) * delta_l        # [B, N_l, D]

where q_map is the (frozen, detached) MAP attention-pooling query of the
SigLIP head, delta_l is a learnable per-shallow-layer bias of shape [D],
and beta is a scalar hyperparameter (default 1.0).

The injection happens in the first L_bgt shallow layers, immediately before
ToMe-style patch-token aggregation in that block.

Token aggregation merges patch tokens only (no [CLS], no prompts).
"""
import math
from typing import Optional

import torch
import torch.nn as nn
from timm.models.vision_transformer import Attention, Block, VisionTransformer

from .merge import (
    bipartite_soft_matching,
    merge_source,
    merge_wavg,
)


class NaviaSigLIPAttention(Attention):
    """timm Attention + proportional attention + key-mean return (for ToMe)."""

    def forward(self, x, size: Optional[torch.Tensor] = None):
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        if size is not None:
            attn = attn + size.log()[:, None, None, :, 0]
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, k.mean(1)


class NaviaSigLIPBlock(Block):
    """SigLIP transformer block with optional MAP-guided bias + ToMe (patch only)."""

    def _drop_path1(self, x):
        return self.drop_path1(x) if hasattr(self, "drop_path1") else self.drop_path(x)

    def _drop_path2(self, x):
        return self.drop_path2(x) if hasattr(self, "drop_path2") else self.drop_path(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_size = self._tome_info["size"] if self._tome_info["prop_attn"] else None
        x_attn, metric = self.attn(self.norm1(x), attn_size)
        x = x + self._drop_path1(x_attn)

        # NAVIA-SigLIP: MAP-guided patch-bias injection BEFORE token aggregation.
        if getattr(self, "use_map_bias", False):
            q_map = self.navia_q_map  # [D]
            scale = 1.0 / math.sqrt(q_map.shape[-1])
            scores = torch.matmul(x, q_map) * scale  # [B, N]
            a = scores.softmax(dim=1)
            x = x + self.navia_beta * a.unsqueeze(-1) * self.navia_delta_l

        # Token aggregation on patch tokens only.
        r = self._tome_info["r"].pop(0)
        if r > 0:
            merge, _ = bipartite_soft_matching(
                metric,
                r,
                class_token=False,
            )
            if self._tome_info["trace_source"]:
                self._tome_info["source"] = merge_source(
                    merge, x, self._tome_info["source"]
                )
            x, self._tome_info["size"] = merge_wavg(merge, x, self._tome_info["size"])

        x = x + self._drop_path2(self.mlp(self.norm2(x)))
        return x


def extract_map_query(vit: VisionTransformer) -> torch.Tensor:
    """Locate the MAP/attention-pool query in a timm SigLIP ViT.

    Returns a 1-D tensor of shape [D], detached from the original parameter.
    Raises a readable RuntimeError naming the module to inspect if not found.
    """
    if (
        hasattr(vit, "attn_pool")
        and vit.attn_pool is not None
        and hasattr(vit.attn_pool, "latent")
    ):
        latent = vit.attn_pool.latent.detach()
        # latent shape is typically [1, 1, D] in timm AttentionPoolLatent.
        if latent.ndim == 3:
            if latent.size(1) != 1:
                latent = latent.mean(dim=1, keepdim=True)
            latent = latent.reshape(-1)
        elif latent.ndim == 2:
            latent = latent.mean(dim=0)
        elif latent.ndim == 1:
            pass
        else:
            raise RuntimeError(
                f"Unexpected MAP latent shape {tuple(latent.shape)}; "
                "inspect `vit.attn_pool.latent`."
            )
        return latent.contiguous()

    raise RuntimeError(
        "Could not locate the MAP attention-pool query on the SigLIP model. "
        "Inspect `vit.attn_pool` (expected: a `timm.layers.attention_pool."
        "AttentionPoolLatent`-style module with a `latent` parameter of shape "
        "[1, 1, D]). For other implementations, override `extract_map_query`."
    )


class NaviaSigLIP(nn.Module):
    """Wrapper around a timm SigLIP ViT with MAP head and ImageNet-1K classifier.

    Adds:
      * shallow-layer MAP-guided patch-token bias (delta_l)
      * patch-only ToMe token aggregation (optional)
    """

    def __init__(
        self,
        vit: VisionTransformer,
        num_bgt_layers: int = 4,
        beta: float = 1.0,
        tome_r=None,
        trace_source: bool = False,
        prop_attn: bool = True,
    ):
        super().__init__()
        if getattr(vit, "cls_token", None) is not None:
            raise ValueError(
                "NAVIA-SigLIP expects a SigLIP-style ViT without a [CLS] token. "
                "Got a vit whose `cls_token` is not None. Pass a checkpoint such as "
                "`vit_so400m_patch14_siglip_378.webli_ft_in1k`."
            )
        if num_bgt_layers > len(vit.blocks):
            raise ValueError(
                f"num_bgt_layers={num_bgt_layers} exceeds depth {len(vit.blocks)}"
            )

        self.vit = vit
        self.embed_dim = vit.embed_dim
        self.num_bgt_layers = num_bgt_layers
        self.beta = beta

        # Frozen MAP query, registered once at the wrapper level for inspection.
        q_map = extract_map_query(vit)
        self.register_buffer("q_map", q_map.detach().clone(), persistent=False)

        # Patch each timm Block / Attention to NAVIA-SigLIP variants.
        self._tome_info = {
            "r": 0,
            "size": None,
            "source": None,
            "trace_source": trace_source,
            "prop_attn": prop_attn,
            "class_token": False,
        }
        self.r = tome_r if tome_r is not None else 0

        for module in self.vit.modules():
            if isinstance(module, Block):
                module.__class__ = NaviaSigLIPBlock
                module._tome_info = self._tome_info
            elif isinstance(module, Attention):
                module.__class__ = NaviaSigLIPAttention

        # Per-shallow-layer learnable bias (delta_l) and a copy of q_map for the block.
        for i, blk in enumerate(self.vit.blocks):
            if i < num_bgt_layers:
                blk.use_map_bias = True
                blk.navia_beta = float(beta)
                # Store a per-block frozen copy of q_map so .cuda()/.to() move
                # them along with the block parameters. Buffers don't get grads,
                # so q_map cannot be trained.
                blk.register_buffer(
                    "navia_q_map", q_map.detach().clone(), persistent=False
                )
                # delta_l of shape [D], zero-initialized so the model initially
                # behaves identically to vanilla SigLIP + ToMe.
                blk.navia_delta_l = nn.Parameter(torch.zeros(self.embed_dim))
            else:
                blk.use_map_bias = False

    # ------------------------------------------------------------------ ToMe state

    def _reset_tome_state(self):
        self._tome_info["r"] = [self.r] * len(self.vit.blocks)
        self._tome_info["size"] = None
        self._tome_info["source"] = None

    # ------------------------------------------------------------------ Forward

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        self._reset_tome_state()
        # Reuses timm's full forward_features so we do not duplicate logic.
        # The patched blocks apply MAP-bias + ToMe inside their forward.
        return self.vit.forward_features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.vit.forward_head(feats)

    # ---------------------------------------------- per-layer features (optional)

    def layers_map_features(self, x: torch.Tensor) -> torch.Tensor:
        """Per-layer MAP-pooled feature, used by the optional discrepancy loss.

        For each block i, computes a MAP-style pooled feature by attending to
        the post-block patch tokens using the frozen q_map, then concatenates
        across layers.  Output shape: [B, depth * D].
        """
        self._reset_tome_state()
        x = self.vit.patch_embed(x)
        x = self.vit._pos_embed(x)
        if hasattr(self.vit, "patch_drop"):
            x = self.vit.patch_drop(x)
        x = self.vit.norm_pre(x)

        scale = 1.0 / math.sqrt(self.embed_dim)
        pooled = []
        for i, blk in enumerate(self.vit.blocks):
            x = blk(x)
            if i < len(self.vit.blocks) - 1:
                T = self.vit.blocks[i + 1].norm1(x)
            else:
                T = self.vit.norm(x)
            a = (T @ self.q_map) * scale
            a = a.softmax(dim=1).detach()
            pooled.append((a.unsqueeze(-1) * T).sum(dim=1))
        return torch.cat(pooled, dim=1)
