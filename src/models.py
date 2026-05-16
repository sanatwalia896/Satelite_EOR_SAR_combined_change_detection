"""
Hybrid Pseudo-Siamese EO-SAR Binary Change Detection Model
Architecture: ResNet50 (ImageNet EO) + ResNet50 (SSL4EO-S12 SAR)
             + CBAM Difference Fusion + Cross-Attention Bottleneck
             + Attention U-Net Decoder
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchgeo.models import resnet50 as tgeo_resnet50
from torchgeo.models import ResNet50_Weights as TGeoResNet50_Weights


# ---------------------------------------------------------------------------
# SAR Preprocessing
# ---------------------------------------------------------------------------

class SpeckleReductionBlock(nn.Module):
    """
    Learnable speckle reduction block.
    Two Conv-BN-ReLU layers suppress multiplicative SAR speckle.
    Residual connection preserves structural information.
    Input/output: (B, 1, H, W)
    """
    def __init__(self, in_channels: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


# ---------------------------------------------------------------------------
# CBAM Attention
# ---------------------------------------------------------------------------

class ChannelAttention(nn.Module):
    """Channel attention with shared MLP on avg+max pooled features."""
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        mid = max(in_channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, in_channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        scale = self.sigmoid(avg_out + max_out).unsqueeze(-1).unsqueeze(-1)
        return x * scale


class SpatialAttention(nn.Module):
    """Spatial attention via 7x7 conv on channel-pooled maps."""
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                              padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.max(dim=1, keepdim=True)[0]
        concat  = torch.cat([avg_out, max_out], dim=1)
        scale   = self.sigmoid(self.conv(concat))
        return x * scale


class CBAM(nn.Module):
    """Full CBAM: channel → spatial attention."""
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.channel_attn = ChannelAttention(in_channels, reduction)
        self.spatial_attn = SpatialAttention(kernel_size=7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x


class DiffCBAMBlock(nn.Module):
    """
    Conv3x3+BN+ReLU → CBAM applied to absolute EO-SAR difference maps.
    The conv stabilizes noisy SAR-EO diff maps before attention.
    """
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.bn   = nn.BatchNorm2d(ch)
        self.relu = nn.ReLU(inplace=True)
        self.cbam = CBAM(ch)

    def forward(self, diff: torch.Tensor) -> torch.Tensor:
        diff = self.relu(self.bn(self.conv(diff)))
        diff = self.cbam(diff)
        return diff


# ---------------------------------------------------------------------------
# Cross-Attention Bottleneck
# ---------------------------------------------------------------------------

class CrossAttentionBottleneck(nn.Module):
    """
    Transformer-style cross-attention fusion at bottleneck.
    EO features = Query, SAR features = Key/Value.
    Projects 2048 → proj_channels (512) before attention for memory efficiency.

    Args:
        in_channels:   raw bottleneck channels (2048 for ResNet50)
        proj_channels: projected dim for attention (512)
        num_heads:     number of attention heads
        dropout:       attention dropout rate
    """
    def __init__(
        self,
        in_channels:   int   = 2048,
        proj_channels: int   = 512,
        num_heads:     int   = 8,
        dropout:       float = 0.2,
    ):
        super().__init__()
        self.proj_eo  = nn.Conv2d(in_channels, proj_channels, kernel_size=1)
        self.proj_sar = nn.Conv2d(in_channels, proj_channels, kernel_size=1)

        C = proj_channels
        self.q_proj = nn.Linear(C, C, bias=False)
        self.k_proj = nn.Linear(C, C, bias=False)
        self.v_proj = nn.Linear(C, C, bias=False)
        self.attn   = nn.MultiheadAttention(
            embed_dim=C, num_heads=num_heads,
            dropout=dropout, batch_first=True,
        )
        self.out_proj = nn.Linear(C, C, bias=False)
        self.norm_eo  = nn.LayerNorm(C)
        self.norm_sar = nn.LayerNorm(C)
        self.norm_out = nn.LayerNorm(C)
        self.dropout  = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(C, C * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(C * 2, C),
        )
        self.norm_ffn = nn.LayerNorm(C)

    def forward(
        self,
        eo_feat:  torch.Tensor,   # (B, 2048, H, W)
        sar_feat: torch.Tensor,   # (B, 2048, H, W)
    ) -> torch.Tensor:             # (B, 512,  H, W)
        eo_p  = self.proj_eo(eo_feat)    # (B, 512, H, W)
        sar_p = self.proj_sar(sar_feat)  # (B, 512, H, W)

        B, C, H, W = eo_p.shape
        eo_tok  = eo_p.flatten(2).permute(0, 2, 1)   # (B, H*W, 512)
        sar_tok = sar_p.flatten(2).permute(0, 2, 1)  # (B, H*W, 512)

        eo_tok  = self.norm_eo(eo_tok)
        sar_tok = self.norm_sar(sar_tok)

        Q = self.q_proj(eo_tok)
        K = self.k_proj(sar_tok)
        V = self.v_proj(sar_tok)

        attn_out, _ = self.attn(Q, K, V)
        attn_out = eo_tok + self.dropout(self.out_proj(attn_out))
        attn_out = self.norm_out(attn_out)

        ffn_out = attn_out + self.dropout(self.ffn(attn_out))
        ffn_out = self.norm_ffn(ffn_out)

        fused = ffn_out.permute(0, 2, 1).reshape(B, C, H, W)
        return fused


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------

class ResNet50Encoder(nn.Module):
    """
    ResNet50 encoder returning multi-scale feature maps at 4 scales.

    EO branch:  ImageNet V2 pretrained (3-channel RGB).
    SAR branch: SSL4EO-S12 SENTINEL1_ALL_MOCO pretrained (1-channel, conv1 adapted).

    Returns:
        [s1: (B, 256,  H/4,  W/4),
         s2: (B, 512,  H/8,  W/8),
         s3: (B, 1024, H/16, W/16),
         s4: (B, 2048, H/32, W/32)]
    """
    def __init__(self, in_channels: int = 3, backbone: str = 'imagenet'):
        super().__init__()

        if backbone == 'ssl4eo':
            print('   Loading SENTINEL1_ALL_MOCO pretrained ResNet50 for SAR branch...')
            sar_weights = TGeoResNet50_Weights.SENTINEL1_ALL_MOCO
            base = tgeo_resnet50(weights=sar_weights)

            native_in_ch = base.conv1.in_channels
            if in_channels != native_in_ch:
                old_conv = base.conv1
                base.conv1 = nn.Conv2d(
                    in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
                )
                with torch.no_grad():
                    base.conv1.weight.copy_(
                        old_conv.weight.mean(dim=1, keepdim=True)
                    )
                print(f'   conv1 adapted: {native_in_ch}ch → {in_channels}ch (mean-init from S1 weights)')

            self.stage0 = nn.Sequential(base.conv1, base.bn1, base.act1)
            self.pool   = base.maxpool
            self.stage1 = base.layer1
            self.stage2 = base.layer2
            self.stage3 = base.layer3
            self.stage4 = base.layer4

        else:  # imagenet
            print('   Loading ImageNet V2 pretrained ResNet50 for EO branch...')
            base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
            self.stage0 = nn.Sequential(base.conv1, base.bn1, base.relu)
            self.pool   = base.maxpool
            self.stage1 = base.layer1   # 256ch
            self.stage2 = base.layer2   # 512ch
            self.stage3 = base.layer3   # 1024ch
            self.stage4 = base.layer4   # 2048ch

    def forward(self, x: torch.Tensor):
        s0 = self.pool(self.stage0(x))
        s1 = self.stage1(s0)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        s4 = self.stage4(s3)
        return [s1, s2, s3, s4]

    def freeze_early(self):
        for param in self.stage0.parameters():
            param.requires_grad = False
        for param in self.stage1.parameters():
            param.requires_grad = False

    def unfreeze_all(self):
        for param in self.parameters():
            param.requires_grad = True


# ---------------------------------------------------------------------------
# Attention U-Net Decoder
# ---------------------------------------------------------------------------

class AttentionGate(nn.Module):
    """Soft attention gate for skip connections."""
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        psi = self.relu(self.W_g(g) + self.W_x(x))
        return x * self.psi(psi)


class DecoderBlock(nn.Module):
    """Upsample → AttentionGate(skip) → Concat → Conv-BN-ReLU × 2."""
    def __init__(self, in_channels: int, skip_channels: int,
                 out_channels: int, dropout: float = 0.2):
        super().__init__()
        self.upsample  = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.attn_gate = AttentionGate(
            F_g=in_channels, F_l=skip_channels, F_int=max(skip_channels // 2, 8)
        )
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels,
                      kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x    = self.upsample(x)
        skip = self.attn_gate(g=x, x=skip)
        x    = torch.cat([x, skip], dim=1)
        return self.conv_block(x)


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class HybridEOSARChangeDetector(nn.Module):
    """
    Hybrid Pseudo-Siamese EO-SAR Change Detection Network.

    Pipeline:
        Pre-event EO  (B, 3, H, W)  → ResNet50 (ImageNet V2)
                                     → Multi-scale features [256, 512, 1024, 2048]
        Post-event SAR (B, 1, H, W) → SpeckleBlock → ResNet50 (SSL4EO-S12)
                                     → Multi-scale features [256, 512, 1024, 2048]
        Fusion:  |EO_i - SAR_i| → Conv3x3+BN+ReLU → CBAM  (scales 1–3)
        Bottleneck: Proj(2048→512) + Cross-Attention (EO=Q, SAR=K/V)
        Decoder: Attention U-Net  512 → 256 → 128 → 64
        Head:    1×1 Conv → raw logits  (NO sigmoid — use BCEWithLogitsLoss)

    Returns raw logits (B, 1, H, W). Apply sigmoid for probabilities.
    """
    def __init__(
        self,
        eo_in_channels:  int   = 3,
        sar_in_channels: int   = 1,
        num_classes:     int   = 1,
        proj_channels:   int   = 512,
        attn_heads:      int   = 8,
        dropout:         float = 0.2,
    ):
        super().__init__()

        self.speckle_block = SpeckleReductionBlock(sar_in_channels)
        self.eo_encoder    = ResNet50Encoder(eo_in_channels,  backbone='imagenet')
        self.sar_encoder   = ResNet50Encoder(sar_in_channels, backbone='ssl4eo')

        # CBAM fusion blocks for scales s1/s2/s3 (256, 512, 1024)
        self.cbam_blocks = nn.ModuleList([
            DiffCBAMBlock(ch) for ch in [256, 512, 1024]
        ])

        # Project CBAM outputs to decoder channel dimensions
        self.skip_proj = nn.ModuleList([
            nn.Conv2d(1024, 256, kernel_size=1),  # s3 → 256
            nn.Conv2d(512,  128, kernel_size=1),  # s2 → 128
            nn.Conv2d(256,   64, kernel_size=1),  # s1 → 64
        ])

        self.cross_attn = CrossAttentionBottleneck(
            in_channels=2048, proj_channels=proj_channels,
            num_heads=attn_heads, dropout=dropout
        )

        self.decoder1 = DecoderBlock(512, 256, 256, dropout)
        self.decoder2 = DecoderBlock(256, 128, 128, dropout)
        self.decoder3 = DecoderBlock(128,  64,  64, dropout)

        self.final_upsample = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)

        self.head = nn.Sequential(
            nn.Conv2d(64, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, num_classes, kernel_size=1),
        )

    def forward(self, eo: torch.Tensor, sar: torch.Tensor) -> torch.Tensor:
        """
        Args:
            eo:  (B, 3, H, W) pre-event EO RGB (ImageNet-normalised)
            sar: (B, 1, H, W) post-event SAR (log+clip+z-score normalised)
        Returns:
            logits: (B, 1, H, W) — apply sigmoid for change probability
        """
        sar = self.speckle_block(sar)

        eo_feats  = self.eo_encoder(eo)
        sar_feats = self.sar_encoder(sar)

        diff_feats = []
        for eo_f, sar_f, cbam in zip(eo_feats[:3], sar_feats[:3], self.cbam_blocks):
            diff_feats.append(cbam(torch.abs(eo_f - sar_f)))

        skip_s3 = self.skip_proj[0](diff_feats[2])  # 1024 → 256
        skip_s2 = self.skip_proj[1](diff_feats[1])  # 512  → 128
        skip_s1 = self.skip_proj[2](diff_feats[0])  # 256  → 64

        fused = self.cross_attn(eo_feats[3], sar_feats[3])  # (B, 512, H/32, W/32)

        x = self.decoder1(fused, skip_s3)
        x = self.decoder2(x,     skip_s2)
        x = self.decoder3(x,     skip_s1)

        x = self.final_upsample(x)
        return self.head(x)

    def freeze_encoders_early(self):
        """Phase 1: freeze early encoder layers (stage0 + stage1)."""
        self.eo_encoder.freeze_early()
        self.sar_encoder.freeze_early()
        print('🔒 Early encoder layers frozen (Phase 1)')

    def unfreeze_encoders(self):
        """Phase 2: unfreeze all for end-to-end fine-tuning."""
        self.eo_encoder.unfreeze_all()
        self.sar_encoder.unfreeze_all()
        print('🔓 All encoder layers unfrozen (Phase 2)')
if __name__ == "__main__":

    model = HybridEOSARChangeDetector()

    eo  = torch.randn(2, 3, 256, 256)
    sar = torch.randn(2, 1, 256, 256)

    out = model(eo, sar)

    print(out.shape)