import torch
import torch.nn as nn
from timm.models.registry import register_model


class DINOPatchAttributeAlignment(nn.Module):
    def __init__(
        self,
        num_classes=200,
        backbone='dinov2_vitb14',
        align_dim=512,
        freeze_backbone=True,
        text_dim=512,
        num_heads=8,
        **kwargs
    ):
        super().__init__()

        self.visual = torch.hub.load('facebookresearch/dinov2', backbone)
        visual_dim = self.visual.embed_dim

        if freeze_backbone:
            for p in self.visual.parameters():
                p.requires_grad = False

        self.patch_proj = nn.Linear(visual_dim, align_dim)
        self.cls_proj = nn.Linear(visual_dim, align_dim)
        self.text_proj = nn.Linear(text_dim, align_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=align_dim,
            num_heads=num_heads,
            batch_first=True,
        )

        self.norm_local = nn.LayerNorm(align_dim)
        self.norm_global = nn.LayerNorm(align_dim)

        self.classifier = nn.Sequential(
            nn.Linear(align_dim * 2, align_dim),
            nn.GELU(),
            nn.LayerNorm(align_dim),
            nn.Linear(align_dim, num_classes),
        )

    def forward_features(self, x, text_tokens):
        feats = self.visual.forward_features(x)

        cls_token = feats["x_norm_clstoken"]          # [B, Dv]
        patch_tokens = feats["x_norm_patchtokens"]   # [B, N, Dv]

        patch_tokens = self.patch_proj(patch_tokens) # [B, N, 512]
        cls_token = self.cls_proj(cls_token)         # [B, 512]
        text_tokens = self.text_proj(text_tokens)    # [B, T, 512]

        local_tokens, attn = self.cross_attn(
            query=text_tokens,
            key=patch_tokens,
            value=patch_tokens,
            need_weights=True,
        )

        local_feat = self.norm_local(local_tokens.mean(dim=1))
        global_feat = self.norm_global(cls_token)

        fused = torch.cat([global_feat, local_feat], dim=-1)

        return fused, local_feat, attn

    def forward(self, x, meta=None):
        assert meta is not None, "DINO_PAA requires LongCLIP text token sequence as meta"

        fused, local_feat, attn = self.forward_features(x, meta)
        logits = self.classifier(fused)

        return fused, logits, local_feat


@register_model
def DINO_PAA_b14(pretrained=False, **kwargs):
    return DINOPatchAttributeAlignment(backbone='dinov2_vitb14', **kwargs)
