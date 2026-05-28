from functools import partial
import torch
import torch.nn as nn
from torch import nn
from torch import Tensor
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor
from einops import rearrange, reduce, repeat
from einops.layers.torch import Rearrange, Reduce
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    def __init__(self, input_size=224, patch_size=16, in_c=3, num_feature=768, flatten=True, norm_layer=nn.LayerNorm):
        super(PatchEmbed, self).__init__()
        self.num_patchs = (input_size // patch_size * input_size // patch_size)
        self.flatten = flatten

        self.proj = nn.Conv2d(in_c, num_feature, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(num_feature) if norm_layer else nn.Identity()

    def forward(self, x):
        x = self.proj(x)
        if self.flatten:
            x = x.flatten(x).transpose(1, 2)
        x = self.norm(x)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, input_dim,  # 输入的token维度，768
                 num_heads,  # 注意力头数，8
                 qkv_bias=False,
                 qkv_scales=None,  # 用于缩放QK的系数，None则使用1/sqrt(head_dim)
                 drop_ratio=0., ):
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        head_dim = input_dim // num_heads
        self.scale = head_dim ** -0.5  # qk的缩放因子
        self.qkv = nn.Linear(input_dim, input_dim * 3, bias=qkv_bias)  # 通过全连接层生成QKV，并行计算提高计算效率
        self.drop = nn.Dropout(drop_ratio)
        self.proj = nn.Linear(input_dim, input_dim)

    def forward(self, x):
        B, N, C = x.shape  # batch,patch_num+1,embed_num
        # B,N,C ->B,N,3*C ->B,N,3,num_heads,C//num_heads
        # B,N,3,num_heads,C//num_heads -> 3,B,num_heads,N,C//num_heads
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # q:[B,num_heads,N,C//num_heads]
        # k.transpose(-2, -1):[B,num_heads,N,C//num_heads] -> [B,num_heads,C//num_heads,N]
        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B,num_heads,N,N]
        attn_weight = F.softmax(attn, dim=-1)  # 对每行进行softmax处理
        # attn @ v: B, num heads,N, c//self.num heads
        # transpose:B,N, self.num heads,C//self.num heads
        # reshape:B,N,C,将最后两个维度信息拼接，合并多个头输出，回到总的嵌入维度
        out = (attn_weight @ v).transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        out = self.drop(out)
        return out


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features, out_features, act_layer=nn.GELU, drop=0.):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop1(self.act(self.fc1(x)))
        x = self.drop2(self.fc2(x))
        return x


class Encoder_block(nn.Module):
    def __init__(self, dim,
                 num_heads,
                 mlp_ratio=4,
                 qkv_bias=False,
                 qkv_scale=None,
                 drop_ratio=0.,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm):
        super(Encoder_block, self).__init__()
        self.norm1 = norm_layer
        self.attn = MultiHeadAttention(dim, num_heads, qkv_bias, qkv_scales=qkv_scale, drop_ratio=drop_ratio)
        self.drop = nn.Dropout(drop_ratio)
        self.norm2 = norm_layer
        mlp_hidden_dim = int(dim*mlp_ratio)
        self.MLP = MLP(in_features=dim, hidden_features=mlp_hidden_dim, out_features=dim, act_layer=act_layer, drop=drop_ratio)

    def forward(self, x):
        x = x + self.drop(self.attn(self.norm1(x)))
        x = x + self.drop(self.MLP(self.norm2(x)))
        return x
    
class VisionTransformer(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_c=3, num_classes=1000,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
                 qk_scale=None, representation_size=None, distilled=False, embed_layer=PatchEmbed,
                 drop_ratio=0., drop_path_ratio=0., norm_layer=None, act_layer=None):
        super(VisionTransformer, self).__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        self.patch_embed = embed_layer(input_size=img_size, patch_size=patch_size, in_c=in_c, num_feature=embed_dim)
        num_patches = self.patch_embed.num_patchs
        # 使用nn.Parameter构建可训练参数，用零矩阵初始化，第一个为batch_size
        self.class_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.num_tokens = 2 if distilled else 1
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if distilled else None
        # position embed 大小与concat后的大小一致（197，768）
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches+self.num_tokens, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_ratio)
        # 根据传入的drop_path_ratio构建等差序列从0到drop_path_ratio，有depth个元素
        dpr = [x.item() for x in torch.linspace(0, drop_path_ratio, depth)]
        # 使用nn.Sequential将列表中的模块打包为一个整体，循环depth个
        self.block = nn.Sequential(*[
            Encoder_block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                          qkv_scale=qk_scale, drop_ratio=drop_ratio, act_layer=act_layer, norm_layer=norm_layer)
            for i in range(depth)
        ])
        self.norm = norm_layer(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        # B C H W -> B num_patches embed_dim
        x = self.patch_embed(x)
        # 1 1 768 -> B 1 768
        cls_token = self.class_token.expand(x.shape[0], -1, -1)
        # 如果dist_token存在则拼接，否则只拼接cls_token,x
        if self.dist_token is None:
            x = torch.cat((cls_token, x), dim=1)  # B 197 768
        else:
            x = torch.cat((cls_token, self.dist_token.expand(x.shape[0], -1, -1)), dim=1)
        x = self.pos_drop(x+self.pos_embed)
        x = self.block(x)
        x = self.norm(x)
        



