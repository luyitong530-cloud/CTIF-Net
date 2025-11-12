import math
import os
from functools import partial
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from model.VisionTransformer import VisionTransformer

class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv_bn = nn.Sequential(
            nn.Conv2d(in_planes, out_planes,
                      kernel_size=kernel_size, stride=stride,
                      padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_planes)
        )

    def forward(self, x):
        x = self.conv_bn(x)
        return x

class conv_upsample(nn.Module):
    def __init__(self, channel,outchannel,kernel_size=1):
        super(conv_upsample, self).__init__()
        self.conv = BasicConv2d(channel, outchannel, kernel_size)

    def forward(self, x, targetSize):

        if type(targetSize) == list:
            if x.size()[2:] != targetSize[2:]:
                # print("targetSize is ",targetSize)
                x = self.conv(F.interpolate(x, size=targetSize[2:], mode='bilinear', align_corners=True))
        else:
            if x.size()[2:] != targetSize.size()[2:]:
                 x = self.conv(F.interpolate(x, size=targetSize.size()[2:], mode='bilinear', align_corners=True))

        return x

# simple feature pyramid from Exploring Plain Vision Transformer Backbones for Object Detection
class  Plain_FPN(nn.Module):

    def __init__(self,inchannel=768,outchannel=768):
        super(Plain_FPN, self).__init__()
        self.conv1 = BasicConv2d(inchannel,outchannel,kernel_size=3,stride=2,padding=1)
        self.conv2 = BasicConv2d(inchannel,outchannel,kernel_size=1,stride=1)
        self.up_conv3 = conv_upsample(inchannel,outchannel)
        self.up_conv4 = conv_upsample(inchannel,outchannel)

    def forward(self,x):

        b,c,h,w = x.shape
        x4 = self.conv1(x)
        x3 = self.conv2(x)
        x2 = self.up_conv3(x,[b,c,2*h,2*w])
        x1 = self.up_conv4(x,[b,c,4*h,4*w])

        return x1,x2,x3,x4

class UNetLikeConcat(nn.Module):
    def __init__(self, channel,return_middle_layer=False):
        super(UNetLikeConcat, self).__init__()
        self.conv_upsample1 = conv_upsample(channel, channel,kernel_size=1)
        self.conv_upsample2 = conv_upsample(channel, channel,kernel_size=1)
        self.conv_upsample3 = conv_upsample(channel, channel,kernel_size=1)


        self.conv_cat1 = nn.Sequential(
            BasicConv2d(2 * channel, 2 * channel, 3, padding=1),
            BasicConv2d(2 * channel, channel, 1)
        )
        self.conv_cat2 = nn.Sequential(
            BasicConv2d(2 * channel, 2 * channel, 3, padding=1),
            BasicConv2d(2 * channel, channel, 1)
        )
        self.conv_cat3 = nn.Sequential(
            BasicConv2d(2 * channel, 2 * channel, 3, padding=1),
            BasicConv2d(2 * channel, channel, 1)
        )
        self.output = nn.Sequential(
            BasicConv2d(channel, channel, 3, padding=1),
            nn.Conv2d(channel, 1, 1)
        )
        self.return_middle_layer = return_middle_layer

    def forward(self, x1, x2, x3, x4):
        x3 = torch.cat((x3, self.conv_upsample1(x4,x3)), 1)
        x3 = self.conv_cat1(x3)

        x2 = torch.cat((x2, self.conv_upsample2(x3,x2)), 1)
        x2 = self.conv_cat2(x2)

        x1 = torch.cat((x1, self.conv_upsample3(x2,x1)), 1)
        x1 = self.conv_cat3(x1)

        x = self.output(x1)

        if self.return_middle_layer:
            return x, x1, x2, x3, x4
        else:
            return x

class StructureFeatureEnhancementModule(nn.Module):
    def __init__(self,channel):
        super(StructureFeatureEnhancementModule, self).__init__()
        self.conv_upsample1 = conv_upsample(channel,channel)
        self.conv_upsample2 = conv_upsample(channel,channel)
        self.conv_upsample3 = conv_upsample(channel,channel)
        self.conv_upsample4 = conv_upsample(channel,channel)
        self.conv_upsample5 = conv_upsample(channel,channel)
        self.conv_upsample6 = conv_upsample(channel,channel)
        self.conv_upsample7 = conv_upsample(channel,channel)

        self.conv_f1 = nn.Sequential(
            BasicConv2d(5 * channel, channel, 3, padding=1),
            BasicConv2d(channel, channel, 3, padding=1)
        )
        self.conv_f2 = nn.Sequential(
            BasicConv2d(4 * channel, channel, 3, padding=1),
            BasicConv2d(channel, channel, 3, padding=1)
        )
        self.conv_f3 = nn.Sequential(
            BasicConv2d(3 * channel, channel, 3, padding=1),
            BasicConv2d(channel, channel, 3, padding=1)
        )
        self.conv_f4 = nn.Sequential(
            BasicConv2d(2 * channel, channel, 3, padding=1),
            BasicConv2d(channel, channel, 3, padding=1)
        )

    def forward(self,t_1, t_2, t_3, t_4, f_1, f_2, f_3, f_4):
        t1_1 = t_1 + self.conv_f1(torch.cat((t_1, f_1,
                                               self.conv_upsample1(f_2, t_1),
                                               self.conv_upsample2(f_3, t_1),
                                               self.conv_upsample3(f_4, t_1)), 1))
        t1_2 = t_2 + self.conv_f2(torch.cat((t_2, f_2,
                                               self.conv_upsample4(f_3, t_2),
                                               self.conv_upsample5(f_4, t_2)), 1))
        t1_3 = t_3 + self.conv_f3(torch.cat((t_3, f_3,
                                               self.conv_upsample6(f_4, t_3)), 1))
        t1_4 = t_4 + self.conv_f4(torch.cat((f_4, t_4), 1))

        return t1_1,t1_2,t1_3,t1_4

class GlobalContextEnhancementModule(nn.Module):
    def __init__(self,channel):
        super(GlobalContextEnhancementModule, self).__init__()
        self.conv_upsample1 = conv_upsample(channel,channel)
        self.conv_upsample2 = conv_upsample(channel,channel)
        self.conv_upsample3 = conv_upsample(channel,channel)
        self.conv_upsample4 = conv_upsample(channel,channel)
        self.conv_upsample5 = conv_upsample(channel,channel)
        self.conv_upsample6 = conv_upsample(channel,channel)

        self.conv_f1 = nn.Sequential(
            BasicConv2d(channel, channel, 3, padding=1),
            BasicConv2d(channel, channel, 3, padding=1)
        )
        self.conv_f2 = nn.Sequential(
            BasicConv2d(channel, channel, 3, padding=1),
            BasicConv2d(channel, channel, 3, padding=1)
        )
        self.conv_f3 = nn.Sequential(
            BasicConv2d(channel, channel, 3, padding=1),
            BasicConv2d(channel, channel, 3, padding=1)
        )
        self.conv_f4 = nn.Sequential(
            BasicConv2d(channel, channel, 3, padding=1),
            BasicConv2d(channel, channel, 3, padding=1)
        )
    def forward(self,t1_1, t1_2, t1_3, t1_4, f_1, f_2, f_3, f_4):

        f1_1 = f_1 + self.conv_f1(f_1 * t1_1 *
                                    self.conv_upsample1(t1_2, f_1) *
                                    self.conv_upsample2(t1_3, f_1) *
                                    self.conv_upsample3(t1_4, f_1))

        f1_2 = f_2 + self.conv_f2(f_2 * t1_2 *
                                    self.conv_upsample4(t1_3, f_2) *
                                    self.conv_upsample5(t1_4, f_2))

        f1_3 = f_3 + self.conv_f3(f_3 * t1_3 *
                                    self.conv_upsample6(t1_4, f_3))

        f1_4 = f_4 + self.conv_f4(f_4 * t1_4)

        return f1_1,f1_2,f1_3,f1_4

class FeatureEnhancementUnit(nn.Module):

    def __init__(self, channel):
        super(FeatureEnhancementUnit, self).__init__()
        self.sfem =  StructureFeatureEnhancementModule(channel)
        self.gcem =  GlobalContextEnhancementModule(channel)

    def forward(self, t_1, t_2, t_3, t_4, f_1, f_2, f_3, f_4):
        t1_1,t1_2,t1_3,t1_4 = self.sfem(t_1, t_2, t_3, t_4, f_1, f_2, f_3, f_4)

        f1_1, f1_2, f1_3, f1_4 = self.gcem(t1_1,t1_2,t1_3,t1_4, f_1, f_2, f_3, f_4)

        return t1_1, t1_2, t1_3, t1_4, f1_1, f1_2, f1_3, f1_4

class Reduction(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(Reduction, self).__init__()
        self.reduce = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, 3, padding=1),
            BasicConv2d(out_channel, out_channel, 3, padding=1)
        )

    def forward(self, x):
        return self.reduce(x)

class TransformerConvertor(nn.Module):
    def __init__(self,inputChannel,outputChannel):
        super(TransformerConvertor, self).__init__()
        self.conv = BasicConv2d(inputChannel, outputChannel, kernel_size=1)
        self.plain_fpn = Plain_FPN(inchannel=outputChannel, outchannel=outputChannel)

    def to_2D(self, x):
        n, hw, c = x.shape
        h = w = int(math.sqrt(hw))
        x = x.transpose(1, 2).reshape(n, c, h, w)
        return x

    def forward(self,t):
        outs = self.conv(self.to_2D(t))
        t0_1, t0_2, t0_3, t0_4 = self.plain_fpn(outs)
        return t0_1, t0_2, t0_3, t0_4

class CNNConvertor(nn.Module):
    def __init__(self,channel):
        super(CNNConvertor, self).__init__()
        self.reduce_f1 = Reduction(256, channel)
        self.reduce_f2 = Reduction(512, channel)
        self.reduce_f3 = Reduction(1024, channel)
        self.reduce_f4 = Reduction(2048, channel)

    def forward(self,t1,t2,t3,t4):
        t0_1 = self.reduce_f1(t1)
        t0_2 = self.reduce_f2(t2)
        t0_3 = self.reduce_f3(t3)
        t0_4 = self.reduce_f4(t4)
        return t0_1,t0_2,t0_3,t0_4


class DepthwiseStem(nn.Module):
    def __init__(self, in_channel: int, out_channel: int = 32):
        super().__init__()
        self.reduce = nn.Conv2d(in_channel, out_channel, kernel_size=1, bias=True)
        self.dw_branches = nn.ModuleList([
            nn.Conv2d(out_channel, out_channel, kernel_size=3, padding=d, dilation=d,
                      groups=out_channel, bias=True) for d in (1, 2, 3, 4)
        ])
        self.fuse = nn.Conv2d(out_channel * 4, out_channel, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.reduce(x)
        branches = [dw(x) for dw in self.dw_branches]
        return self.fuse(torch.cat(branches, dim=1))


class ASPP(nn.Module):
    def __init__(self, in_channel: int, out_channel: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channel, out_channel, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(in_channel, out_channel, kernel_size=3, padding=6, dilation=6, bias=True)
        self.conv3 = nn.Conv2d(in_channel, out_channel, kernel_size=3, padding=12, dilation=12, bias=True)
        self.conv4 = nn.Conv2d(in_channel, out_channel, kernel_size=3, padding=18, dilation=18, bias=True)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.pool_proj = nn.Conv2d(in_channel, out_channel, kernel_size=1, bias=True)
        self.project = nn.Conv2d(out_channel * 5, out_channel, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[2:]
        p = F.interpolate(self.pool_proj(self.pool(x)), size=size, mode='bilinear', align_corners=False)
        feats = [
            self.conv1(x),
            self.conv2(x),
            self.conv3(x),
            self.conv4(x),
            p,
        ]
        return self.project(torch.cat(feats, dim=1))


class SobelFilter(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        gx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        gy = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]])
        self.register_buffer('weight_x', gx.view(1, 1, 3, 3))
        self.register_buffer('weight_y', gy.view(1, 1, 3, 3))
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight_x = self.weight_x.expand(self.channels, -1, -1, -1)
        weight_y = self.weight_y.expand(self.channels, -1, -1, -1)
        grad_x = F.conv2d(x, weight_x, padding=1, groups=self.channels)
        grad_y = F.conv2d(x, weight_y, padding=1, groups=self.channels)
        return torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)


class EdgeFeatureCalibrator(nn.Module):
    def __init__(self, channels: int = 32):
        super().__init__()
        self.spatial_gate = nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=True)
        self.freq_gate = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.edge_head = nn.Conv2d(channels, 1, kernel_size=1, bias=True)
        self.sobel = SobelFilter(channels)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.beta = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, prior: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        spatial_gate = torch.sigmoid(self.spatial_gate(torch.cat([x, prior], dim=1)))
        freq_gate = torch.sigmoid(self.freq_gate(self.sobel(x)))
        scale = 1 + self.alpha * spatial_gate + self.beta * freq_gate
        calibrated = x * scale + x
        logits = self.edge_head(calibrated)
        prob = torch.sigmoid(logits)
        return calibrated, logits, prob


class EdgeBranch(nn.Module):
    def __init__(self, in_channels: List[int], edge_channels: int = 32):
        super().__init__()
        self.stems = nn.ModuleList([DepthwiseStem(c, edge_channels) for c in in_channels])
        self.aspp = ASPP(edge_channels, edge_channels)
        self.calibrators = nn.ModuleList([EdgeFeatureCalibrator(edge_channels) for _ in range(3)])
        self.top_edge_head = nn.Conv2d(edge_channels, 1, kernel_size=1, bias=True)

    def forward(self, features: List[torch.Tensor]) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        assert len(features) == 4
        edge_feats = [stem(f) for stem, f in zip(self.stems, features)]
        top_edge = self.aspp(edge_feats[-1])
        top_logits = self.top_edge_head(top_edge)
        top_prob = torch.sigmoid(top_logits)

        detached_top = top_edge.detach()

        calibrated_feats: List[torch.Tensor] = []
        edge_logits: List[torch.Tensor] = []
        edge_probs: List[torch.Tensor] = []

        for idx in range(3):
            prior = F.interpolate(detached_top, size=edge_feats[idx].shape[2:], mode='bilinear', align_corners=False)
            calibrated, logits, prob = self.calibrators[idx](edge_feats[idx], prior)
            calibrated_feats.append(calibrated)
            edge_logits.append(logits)
            edge_probs.append(prob)

        calibrated_feats.append(top_edge)
        edge_logits.append(top_logits)
        edge_probs.append(top_prob)

        return calibrated_feats, edge_logits, edge_probs


class CrossAttentionStage(nn.Module):
    def __init__(self, q_in: int, edge_in: int, fus_channels: int, attn_dim: int = 128, num_heads: int = 4):
        super().__init__()
        if attn_dim % num_heads != 0:
            raise ValueError('Attention dimension must be divisible by number of heads.')
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.q_proj = nn.Conv2d(q_in, attn_dim, kernel_size=1, bias=True)
        self.k_proj = nn.Conv2d(edge_in, attn_dim, kernel_size=1, bias=True)
        self.v_proj = nn.Conv2d(edge_in, attn_dim, kernel_size=1, bias=True)
        self.q_norm = nn.LayerNorm(attn_dim)
        self.k_norm = nn.LayerNorm(attn_dim)
        self.out_proj = nn.Sequential(
            nn.Conv2d(attn_dim + fus_channels, fus_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(fus_channels, fus_channels, kernel_size=3, padding=1, bias=True)
        )

    def forward(self, q_src: torch.Tensor, edge_feat: torch.Tensor, fus_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = q_src.shape
        q = self.q_proj(q_src).flatten(2).transpose(1, 2)
        k = self.k_proj(edge_feat).flatten(2).transpose(1, 2)
        v = self.v_proj(edge_feat).flatten(2).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = q.view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)  # b, heads, hw, dim
        k = k.view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = torch.softmax(attn, dim=-1)
        y = torch.matmul(attn, v)
        y = y.transpose(1, 2).contiguous().view(b, -1, h * w)
        y = y.transpose(1, 2).view(b, -1, h, w)

        fused = self.out_proj(torch.cat([y, fus_feat], dim=1))
        return fused, y


class CascadedCrossAttention(nn.Module):
    def __init__(self, fus_channels: List[int], edge_channels: int = 32, attn_dim: int = 128, num_heads: int = 4):
        super().__init__()
        self.stages = nn.ModuleList([
            CrossAttentionStage(fus_channels[3], edge_channels, fus_channels[3], attn_dim, num_heads),
            CrossAttentionStage(fus_channels[3], edge_channels, fus_channels[2], attn_dim, num_heads),
            CrossAttentionStage(fus_channels[2], edge_channels, fus_channels[1], attn_dim, num_heads),
            CrossAttentionStage(fus_channels[1], edge_channels, fus_channels[0], attn_dim, num_heads),
        ])

    def forward(self, fused_feats: List[torch.Tensor], edge_feats: List[torch.Tensor]) -> List[torch.Tensor]:
        fus1, fus2, fus3, fus4 = fused_feats
        edge1, edge2, edge3, edge4 = edge_feats

        d4, _ = self.stages[0](fus4, edge4, fus4)
        q3 = F.interpolate(d4, size=fus3.shape[2:], mode='bilinear', align_corners=False)

        d3, _ = self.stages[1](q3, edge3, fus3)
        q2 = F.interpolate(d3, size=fus2.shape[2:], mode='bilinear', align_corners=False)

        d2, _ = self.stages[2](q2, edge2, fus2)
        q1 = F.interpolate(d2, size=fus1.shape[2:], mode='bilinear', align_corners=False)

        d1, _ = self.stages[3](q1, edge1, fus1)

        return [d1, d2, d3, d4]


class FusionProjector(nn.Module):
    def __init__(self, in_channel: int, out_channel: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channel, out_channel, kernel_size=3, padding=1, bias=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EMSDIFNet(nn.Module):

    def __init__(self,args):
        super(EMSDIFNet, self).__init__()

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        embed_dim = 1024
        vit_model = VisionTransformer(
            patch_size=16, embed_dim=embed_dim, depth=24, num_heads=16, mlp_ratio=4, qkv_bias=True,
            num_classes=embed_dim,
            norm_layer=partial(nn.LayerNorm, eps=1e-6), fully_conn_output=False)
        vit_model.to(device)

        mae_path = getattr(args, 'mae_model_path', None)
        if mae_path and os.path.isfile(mae_path):
            print("Load pre-trained checkpoint from: %s" % mae_path)
            checkpoint = torch.load(mae_path, map_location=device)
            checkpoint_model = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
            vit_model.load_state_dict(checkpoint_model, strict=False)
        else:
            if mae_path:
                print("[Warning] MAE checkpoint not found at %s, using random initialization." % mae_path)
            else:
                print("[Warning] No MAE checkpoint path provided, using random initialization.")

        self.vit_model = vit_model
        channel = 32
        self.cnc = CNNConvertor(channel)
        self.tnc = TransformerConvertor(embed_dim, channel)

        resnet_weights = None
        if hasattr(torchvision.models, 'ResNet50_Weights'):
            try:
                resnet_weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1
            except Exception:
                resnet_weights = None
        try:
            if resnet_weights is not None:
                self.resnet = torchvision.models.resnet50(weights=resnet_weights)
            else:
                self.resnet = torchvision.models.resnet50(pretrained=True)
        except Exception:
            print("[Warning] Could not load pretrained ResNet-50 weights, falling back to random initialization.")
            if resnet_weights is not None:
                self.resnet = torchvision.models.resnet50(weights=None)
            else:
                self.resnet = torchvision.models.resnet50(pretrained=False)
        self.resnet.to(device)

        self.feu1 = FeatureEnhancementUnit(channel)
        self.feu2 = FeatureEnhancementUnit(channel)
        self.feu3 = FeatureEnhancementUnit(channel)
        self.feu4 = FeatureEnhancementUnit(channel)

        self.fusion_projectors = nn.ModuleList([FusionProjector(channel * 2, channel) for _ in range(4)])
        self.edge_branch = EdgeBranch([channel] * 4, edge_channels=channel)
        self.cascade_attn = CascadedCrossAttention([channel] * 4, edge_channels=channel)
        self.saliency_head = nn.Sequential(
            nn.Conv2d(channel, channel, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, 1, kernel_size=1, bias=True)
        )

    def forward(self, x):

        """extract feature by Transformer"""
        x_trans = self.vit_model(x)
        t0_1, t0_2, t0_3, t0_4 =  self.tnc(x_trans)

        """extract feature by CNN"""
        x_orignal = x
        size = x.size()[2:]
        res_x = self.resnet.conv1(x_orignal)
        res_x = self.resnet.bn1(res_x)
        res_x = self.resnet.relu(res_x)
        res_x = self.resnet.maxpool(res_x)

        f1 = self.resnet.layer1(res_x)
        f2 = self.resnet.layer2(f1)
        f3 = self.resnet.layer3(f2)
        f4 = self.resnet.layer4(f3)

        f0_1,f0_2,f0_3,f0_4 = self.cnc(f1,f2,f3,f4)


        """feature fusion"""
        t1_1, t1_2, t1_3, t1_4, f1_1, f1_2, f1_3, f1_4 = self.feu1(t0_1,t0_2,t0_3,t0_4,
                                                                                 f0_1, f0_2, f0_3, f0_4)

        t2_1, t2_2, t2_3, t2_4, f2_1, f2_2, f2_3, f2_4 = self.feu2(t1_1, t1_2, t1_3, t1_4,
                                                                                  f1_1, f1_2, f1_3, f1_4)

        t3_1, t3_2, t3_3, t3_4, f3_1, f3_2, f3_3, f3_4 = self.feu3(t2_1, t2_2, t2_3, t2_4,
                                                                                   f2_1, f2_2, f2_3, f2_4)

        t4_1, t4_2, t4_3, t4_4, f4_1, f4_2, f4_3, f4_4 = self.feu4(t3_1, t3_2, t3_3, t3_4,
                                                                                    f3_1, f3_2, f3_3, f3_4)

        fused_feats = [
            projector(torch.cat([t, f], dim=1))
            for projector, t, f in zip(self.fusion_projectors, [t4_1, t4_2, t4_3, t4_4], [f4_1, f4_2, f4_3, f4_4])
        ]

        edge_calibrated, edge_logits, edge_probs = self.edge_branch(fused_feats)

        refined_feats = self.cascade_attn(fused_feats, edge_calibrated)

        saliency_logits = self.saliency_head(refined_feats[0])
        saliency_prob = torch.sigmoid(F.interpolate(saliency_logits, size=size, mode='bilinear', align_corners=False))

        edge_logits_upsampled = [F.interpolate(l, size=size, mode='bilinear', align_corners=False) for l in edge_logits]
        edge_probs_upsampled = [torch.sigmoid(l) for l in edge_logits_upsampled]

        return {
            'saliency_logits': saliency_logits,
            'saliency': saliency_prob,
            'edge_logits': edge_logits,
            'edge_probs': edge_probs,
            'edge_logits_upsampled': edge_logits_upsampled,
            'edge_probs_upsampled': edge_probs_upsampled,
            'refined_feats': refined_feats,
            'edge_features': edge_calibrated,
        }








