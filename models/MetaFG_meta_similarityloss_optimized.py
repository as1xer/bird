"""
MetaFG model with meta similarity loss
Optimized version with bug fixes and improvements
"""

import math
import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from timm.models.helpers import load_pretrained
from timm.models.registry import register_model
from timm.models.layers import trunc_normal_
from timm.models.fastvit import AttentionBlock
from timm.models.vision_transformer import Block
import numpy as np
from MBConv import MBConvBlock
from MHSA import MHSABlock, Mlp
from meta_encoder import ResNormLayer
import torch.nn.functional as F
from Meta_Attention import Meta_Attention
from SeModel import SEnet


long_clip = True


def _cfg(url='', **kwargs):
    return {
        'url': url,
        'num_classes': 200, 'input_size': (3, 224, 224), 'pool_size': None,
        'crop_pct': .9, 'interpolation': 'bicubic',
        'mean': (0.485, 0.456, 0.406), 'std': (0.229, 0.224, 0.225),
        'classifier': 'head',
        **kwargs
    }


default_cfgs = {
    'MetaFG_0': _cfg(),
    'MetaFG_1': _cfg(),
    'MetaFG_2': _cfg(),
}


def make_blocks(stage_index, depths, embed_dims, img_size, dpr, extra_token_num=1, num_heads=8, mlp_ratio=4.,
                stage_type='conv'):
    stage_name = f'stage_{stage_index}'
    blocks = []
    for block_idx in range(depths[stage_index]):
        stride = 2 if block_idx == 0 and stage_index != 1 else 1
        in_chans = embed_dims[stage_index] if block_idx != 0 else embed_dims[stage_index - 1]
        out_chans = embed_dims[stage_index]
        image_size = img_size if block_idx == 0 or stage_index == 1 else img_size // 2
        drop_path_rate = dpr[sum(depths[1:stage_index]) + block_idx]
        if stage_type == 'conv':
            blocks.append(MBConvBlock(ksize=3, input_filters=in_chans, output_filters=out_chans,
                                      image_size=image_size, expand_ratio=int(mlp_ratio), stride=stride,
                                      drop_connect_rate=drop_path_rate))
        elif stage_type == 'mhsa':
            blocks.append(MHSABlock(input_dim=in_chans, output_dim=out_chans,
                                    image_size=image_size, stride=stride, num_heads=num_heads,
                                    extra_token_num=extra_token_num,
                                    mlp_ratio=mlp_ratio, drop_path=drop_path_rate))
        else:
            raise NotImplementedError("We only support conv and mhsa")
    return blocks


class MetaFG_Meta(nn.Module):
    def __init__(
        self,
        img_size: int = 224,
        in_chans: int = 3,
        num_classes: int = 200,
        conv_embed_dims: list = [64, 96, 192],
        attn_embed_dims: list = [384, 768],
        conv_depths: list = [2, 2, 3],
        attn_depths: list = [5, 2],
        num_heads: int = 32,
        extra_token_num: int = 2,
        mlp_ratio: float = 4.,
        conv_norm_layer=nn.BatchNorm2d,
        attn_norm_layer=nn.LayerNorm,
        conv_act_layer=nn.ReLU,
        attn_act_layer=nn.GELU,
        qkv_bias: bool = False,
        qk_scale: float = None,
        drop_rate: float = 0.,
        attn_drop_rate: float = 0.,
        drop_path_rate: float = 0.,
        add_meta: bool = True,
        meta_dims: list = [512],
        mask_prob: float = 1.0,
        mask_type: str = 'linear',
        only_last_cls: bool = False,
        use_checkpoint: bool = False,
        meta_attn_depth: int = 3,
    ):
        super().__init__()
        self.only_last_cls = only_last_cls
        self.img_size = img_size
        self.num_classes = num_classes
        self.add_meta = add_meta
        self.meta_dims = meta_dims
        self.cur_epoch = -1
        self.total_epoch = -1
        self.mask_prob = mask_prob
        self.mask_type = mask_type
        self.attn_embed_dims = attn_embed_dims
        self.extra_token_num = extra_token_num
        
        # Meta attention layers - using sequential blocks
        self.meta_attention0 = nn.Sequential(
            *[AttentionBlock(dim=512, norm_layer=nn.LayerNorm) for _ in range(meta_attn_depth)]
        )
        
        # Adaptive pooling for meta features
        self.pool1 = nn.AdaptiveAvgPool1d(128)
        
        # Build meta heads dynamically
        if self.add_meta:
            for ind, meta_dim in enumerate(meta_dims):
                meta_head_1 = nn.Sequential(
                    nn.Linear(meta_dim, attn_embed_dims[0]),
                    nn.ReLU(inplace=True),
                    nn.LayerNorm(attn_embed_dims[0]),
                    ResNormLayer(attn_embed_dims[0]),
                ) if meta_dim > 0 else nn.Identity()
                meta_head_2 = nn.Sequential(
                    nn.Linear(meta_dim, attn_embed_dims[1]),
                    nn.ReLU(inplace=True),
                    nn.LayerNorm(attn_embed_dims[1]),
                    ResNormLayer(attn_embed_dims[1]),
                ) if meta_dim > 0 else nn.Identity()
                setattr(self, f"meta_{ind + 1}_head_1", meta_head_1)
                setattr(self, f"meta_{ind + 1}_head_2", meta_head_2)

        # Stem layers
        stem_chs = (3 * (conv_embed_dims[0] // 4), conv_embed_dims[0])
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(conv_depths[1:] + attn_depths))]
        
        # Stage 0: Stem
        self.stage_0 = nn.Sequential(*[
            nn.Conv2d(in_chans, stem_chs[0], 3, stride=2, padding=1, bias=False),
            conv_norm_layer(stem_chs[0]),
            conv_act_layer(inplace=True),
            nn.Conv2d(stem_chs[0], stem_chs[1], 3, stride=1, padding=1, bias=False),
            conv_norm_layer(stem_chs[1]),
            conv_act_layer(inplace=True),
            nn.Conv2d(stem_chs[1], conv_embed_dims[0], 3, stride=1, padding=1, bias=False)
        ])
        self.bn1 = conv_norm_layer(conv_embed_dims[0])
        self.act1 = conv_act_layer(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Image feature extraction
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.changeconv = nn.Conv2d(256, 512, kernel_size=1, stride=1, padding=0)
        
        # Stage 1 & 2: Conv stages
        self.stage_1 = nn.ModuleList(
            make_blocks(1, conv_depths + attn_depths, conv_embed_dims + attn_embed_dims, img_size // 4,
                        dpr=dpr, num_heads=num_heads, extra_token_num=extra_token_num, mlp_ratio=mlp_ratio,
                        stage_type='conv'))
        self.stage_2 = nn.ModuleList(
            make_blocks(2, conv_depths + attn_depths, conv_embed_dims + attn_embed_dims, img_size // 4,
                        dpr=dpr, num_heads=num_heads, extra_token_num=extra_token_num, mlp_ratio=mlp_ratio,
                        stage_type='conv'))

        # Stage 3: MHSA with cls token
        self.cls_token_1 = nn.Parameter(torch.zeros(1, 1, attn_embed_dims[0]))
        self.stage_3 = nn.ModuleList(
            make_blocks(3, conv_depths + attn_depths, conv_embed_dims + attn_embed_dims, img_size // 8,
                        dpr=dpr, num_heads=num_heads, extra_token_num=extra_token_num, mlp_ratio=mlp_ratio,
                        stage_type='mhsa'))
        
        # Stage 4: MHSA with cls token
        self.cls_token_2 = nn.Parameter(torch.zeros(1, 1, attn_embed_dims[1]))
        self.stage_4 = nn.ModuleList(
            make_blocks(4, conv_depths + attn_depths, conv_embed_dims + attn_embed_dims, img_size // 16,
                        dpr=dpr, num_heads=num_heads, extra_token_num=extra_token_num, mlp_ratio=mlp_ratio,
                        stage_type='mhsa'))
        self.norm_2 = attn_norm_layer(attn_embed_dims[1])

        # Aggregation layers
        if not self.only_last_cls:
            self.cl_1_fc = nn.Sequential(*[
                Mlp(in_features=attn_embed_dims[0], out_features=attn_embed_dims[1]),
                attn_norm_layer(attn_embed_dims[1])
            ])
            self.aggregate = torch.nn.Conv1d(in_channels=2, out_channels=1, kernel_size=1)
            self.norm = attn_norm_layer(attn_embed_dims[1])
            self.norm_1 = attn_norm_layer(attn_embed_dims[0])
        
        # Classifier head
        self.head = nn.Linear(attn_embed_dims[-1], num_classes) if num_classes > 0 else nn.Identity()
        
        # Learnable weight for stage aggregation
        self.weight = nn.Parameter(torch.ones(1, 1))

        self._init_weights()
        trunc_normal_(self.cls_token_1, std=.02)
        trunc_normal_(self.cls_token_2, std=.02)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'cls_token_1', 'cls_token_2'}

    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()
    
    def set_epoch(self, epoch: int, total: int):
        """Set current epoch for mask probability calculation"""
        self.cur_epoch = epoch
        self.total_epoch = total

    def _apply_meta_mask(self, meta: torch.Tensor) -> torch.Tensor:
        """Apply random masking to meta features during training"""
        if self.mask_prob == 0 or not self.training:
            return meta
        
        cur_mask_prob = self.mask_prob
        if self.mask_type == 'linear' and self.total_epoch > 0:
            cur_mask_prob = self.mask_prob - self.cur_epoch / self.total_epoch
        
        if cur_mask_prob > 0:
            # More efficient masking: use boolean tensor directly
            mask = (torch.rand(meta.shape, device=meta.device, dtype=meta.dtype) > cur_mask_prob).float()
            meta = meta * mask
        
        return meta

    def forward_features(self, x: torch.Tensor, meta: torch.Tensor = None) -> tuple:
        """Forward pass for feature extraction"""
        B = x.shape[0]
        extra_tokens_1 = [self.cls_token_1]
        extra_tokens_2 = [self.cls_token_2]
        
        if self.add_meta:
            assert meta is not None, 'meta is None when add_meta=True'
            
            if len(self.meta_dims) > 1:
                metas = torch.split(meta, self.meta_dims, dim=1)
            else:
                metas = (meta,)
            
            for ind, cur_meta in enumerate(metas):
                meta_head_1 = getattr(self, f"meta_{ind + 1}_head_1")
                meta_head_2 = getattr(self, f"meta_{ind + 1}_head_2")
                
                # Process meta features for stage 3
                meta_1 = meta_head_1(cur_meta)  # (B, seq_len, attn_embed_dims[0])
                meta_1 = meta_1.reshape(B, -1, self.attn_embed_dims[0])
                meta_1 = self.meta_attention0(meta_1)  # Apply meta attention
                # Use 1D adaptive pooling (pool1)
                meta_1 = self.pool1(meta_1.permute(0, 2, 1)).permute(0, 2, 1)  # (B, 128, 512)
                meta_1 = meta_1.squeeze(1)  # (B, 512)
                
                # Process meta features for stage 4
                meta_2 = meta_head_2(cur_meta)  # (B, seq_len, attn_embed_dims[1])
                meta_2 = meta_2.reshape(B, -1, self.attn_embed_dims[1])
                meta_2 = self.meta_attention0(meta_2)  # Apply meta attention
                meta_2 = self.pool1(meta_2.permute(0, 2, 1)).permute(0, 2, 1)  # (B, 128, 1024)
                meta_2 = meta_2.squeeze(1)  # (B, 1024)
                
                extra_tokens_1.append(meta_1)
                extra_tokens_2.append(meta_2)

        # Image processing
        x = self.stage_0(x)
        x = self.bn1(x)
        x = self.act1(x)
        x = self.maxpool(x)
        
        # Stage 1
        for blk in self.stage_1:
            x = blk(x)
        
        # Stage 2
        for blk in self.stage_2:
            x = blk(x)
        
        # Extract image feature
        image_feature = x
        image_feature_pooled = self.global_avg_pool(image_feature)
        image_feature_conv = self.changeconv(image_feature_pooled)
        image_feature_flattened = image_feature_conv.view(image_feature_conv.size(0), -1)
        
        # Stage 3
        H0, W0 = self.img_size // 8, self.img_size // 8
        weight = torch.exp(self.weight) / torch.sum(torch.exp(self.weight))
        
        for ind, blk in enumerate(self.stage_3):
            if ind == 0:
                x = blk(x, H0, W0, extra_tokens_1)
            else:
                x = blk(x, H0, W0)

        # Get first stage cls token
        if not self.only_last_cls:
            cls_1 = x[:, :1, :]
            cls_1 = self.norm_1(cls_1)
            cls_1 = self.cl_1_fc(cls_1)

        # Stage 4
        x = x[:, self.extra_token_num:, :]
        H1, W1 = self.img_size // 16, self.img_size // 16
        x = x.reshape(B, H1, W1, -1).permute(0, 3, 1, 2).contiguous()
        
        for ind, blk in enumerate(self.stage_4):
            if ind == 0:
                x = blk(x, H1, W1, extra_tokens_2)
            else:
                x = blk(x, H1, W1)

        # Final classification token
        cls_2 = x[:, :1, :]
        cls_2 = self.norm_2(cls_2)
        
        # Aggregate tokens
        if not self.only_last_cls:
            cls = torch.cat((cls_1, cls_2), dim=1)  # B, 2, C
            cls = self.aggregate(cls).squeeze(dim=1)  # B, C
            cls = self.norm(cls)
        else:
            cls = cls_2.squeeze(dim=1)
        
        return cls, image_feature_flattened

    def forward(self, x: torch.Tensor, meta: torch.Tensor = None) -> tuple:
        """Full forward pass with optional meta masking"""
        if meta is not None and self.training:
            meta = self._apply_meta_mask(meta)
        
        feats, image_feature = self.forward_features(x, meta)
        x = self.head(feats)
        return feats, x, image_feature


@register_model
def MetaFG_meta_similarityloss_0(pretrained=False, **kwargs):
    model = MetaFG_Meta(conv_embed_dims=[64, 96, 192], attn_embed_dims=[384, 768],
                        conv_depths=[2, 2, 3], attn_depths=[5, 2], num_heads=8, mlp_ratio=4., **kwargs)
    model.default_cfg = default_cfgs['MetaFG_0']
    if pretrained:
        load_pretrained(model, num_classes=model.num_classes, in_chans=kwargs.get('in_chans', 3))
    return model


@register_model
def MetaFG_meta_similarityloss_1(pretrained=False, **kwargs):
    model = MetaFG_Meta(conv_embed_dims=[64, 96, 192], attn_embed_dims=[384, 768],
                        conv_depths=[2, 2, 6], attn_depths=[14, 2], num_heads=8, mlp_ratio=4., **kwargs)
    model.default_cfg = default_cfgs['MetaFG_1']
    if pretrained:
        load_pretrained(model, num_classes=model.num_classes, in_chans=kwargs.get('in_chans', 3))
    return model


@register_model
def MetaFG_meta_similarityloss_2(pretrained=False, **kwargs):
    model = MetaFG_Meta(conv_embed_dims=[128, 128, 256], attn_embed_dims=[512, 1024],
                        conv_depths=[2, 2, 6], attn_depths=[14, 2], num_heads=8, mlp_ratio=4., **kwargs)
    model.default_cfg = default_cfgs['MetaFG_2']
    if pretrained:
        load_pretrained(model, num_classes=model.num_classes, in_chans=kwargs.get('in_chans', 3))
    return model


if __name__ == "__main__":
    x = torch.randn(2, 3, 224, 224)
    # 测试时不传入meta，设置add_meta=False，extra_token_num=1只用cls_token
    model = MetaFG_meta_similarityloss_2(add_meta=False, extra_token_num=1)
    print(model)
    output = model(x)  # 不需要meta参数
    print(f"Output shape: {output[1].shape}")
