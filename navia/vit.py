import torch
from torch import nn
from typing import Tuple
from timm.models.vision_transformer import Attention, Block
from .merge import bipartite_soft_matching, merge_source, merge_wavg

class NaviaBlock(Block):
    """
    Modifications:
     - Apply ToMe between the attention and mlp blocks
     - Compute and propogate token size and potentially the token sources.
    """

    def _drop_path1(self, x):
        return self.drop_path1(x) if hasattr(self, "drop_path1") else self.drop_path(x)

    def _drop_path2(self, x):
        return self.drop_path2(x) if hasattr(self, "drop_path2") else self.drop_path(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Note: this is copied from timm.models.vision_transformer.Block with modifications.
        attn_size = self._tome_info["size"] if self._tome_info["prop_attn"] else None
        x_attn, metric = self.attn(self.norm1(x), attn_size)
        x = x + self._drop_path1(x_attn)

        r = self._tome_info["r"].pop(0)
        if r > 0:
            # Apply ToMe here
            merge, _ = bipartite_soft_matching(
                metric,
                r,
                self._tome_info["class_token"],
            )
            if self._tome_info["trace_source"]:
                self._tome_info["source"] = merge_source(
                    merge, x, self._tome_info["source"]
                )
            x, self._tome_info["size"] = merge_wavg(merge, x, self._tome_info["size"])
        if self.use_cls_ssf:
            cls_token = x[..., :1, :] + self.cls_ssf_bias
            x = torch.cat([
                cls_token,
                x[..., 1:, :]
            ], dim=1)

        x = x + self._drop_path2(self.mlp(self.norm2(x)))
        return x


class NaviaAttention(Attention):
    """
    Modifications:
     - Apply proportional attention
     - Return the mean of k over heads from attention
    """

    def forward(
        self, x: torch.Tensor, size: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Note: this is copied from timm.models.vision_transformer.Attention with modifications.
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = (
            qkv[0],
            qkv[1],
            qkv[2],
        )  # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        # Apply proportional attention
        if size is not None:
            attn = attn + size.log()[:, None, None, :, 0]

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        # Return k as well here
        return x, k.mean(1)



class NaviaViT(nn.Module):
    """Collect normalized class-token features after each patched ViT block."""

    def __init__(self, vit, r, bias_layers):
        super().__init__()
        self.vit = vit
        self.r = r
        self.merge_state = dict(prop_attn=True, trace_source=False, class_token=True)
        for i, block in enumerate(vit.blocks):
            block.__class__ = NaviaBlock
            block.attn.__class__ = NaviaAttention
            block._tome_info = self.merge_state
            block.use_cls_ssf = i in bias_layers
            if block.use_cls_ssf:
                block.cls_ssf_bias = nn.Parameter(torch.zeros(vit.embed_dim))

    def features(self, images):
        vit = self.vit
        x = vit.norm_pre(vit._pos_embed(vit.patch_embed(images)))
        self.merge_state.update(r=[self.r] * len(vit.blocks), size=None)
        features = []
        for index, block in enumerate(vit.blocks):
            x = block(x)
            norm = vit.blocks[index + 1].norm1 if index + 1 < len(vit.blocks) else vit.norm
            features.append(norm(x[:, 0]))
        return torch.cat(features, dim=1)
