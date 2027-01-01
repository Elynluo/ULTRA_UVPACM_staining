import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import make_grid

# -----------------------------------
#        Residual Block
# -----------------------------------
class AdaIN(nn.Module):
    def __init__(self, num_features, emb_dim):
        super().__init__()
        self.fc_gamma = nn.Linear(emb_dim, num_features)
        self.fc_beta = nn.Linear(emb_dim, num_features)

    def forward(self, x, emb):
        # x: (B,C,H,W), emb: (B,emb_dim)
        gamma = self.fc_gamma(emb).unsqueeze(2).unsqueeze(3)
        beta = self.fc_beta(emb).unsqueeze(2).unsqueeze(3)
        mean = x.mean([2,3], keepdim=True)
        var = x.var([2,3], keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + 1e-5)
        return gamma * x_norm + beta

class ResidualBlock(nn.Module):
    def __init__(self, dim, emb_dim):
        super().__init__()
        self.pad1 = nn.ReflectionPad2d(1)
        self.conv1 = nn.Conv2d(dim, dim, 3)
        self.adain1 = AdaIN(dim, emb_dim)
        self.pad2 = nn.ReflectionPad2d(1)
        self.conv2 = nn.Conv2d(dim, dim, 3)
        self.adain2 = AdaIN(dim, emb_dim)

    def forward(self, x, emb):
        out = self.conv1(self.pad1(x))
        out = F.relu(self.adain1(out, emb))
        out = self.conv2(self.pad2(out))
        out = self.adain2(out, emb)
        return x + out

# -----------------------------------
#      Generator with Condition
# -----------------------------------
class ResNetGenerator(nn.Module):
    def __init__(self, input_nc=1, output_nc=3, ngf=64, num_res_blocks=6, embedding_dim=8):
        super().__init__()
        self.embedding_dim = embedding_dim

        # Downsampling layers
        layers_down = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, 7),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True)
        ]

        in_features = ngf
        out_features = in_features * 2
        for _ in range(2):
            layers_down += [
                nn.Conv2d(in_features, out_features, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True)
            ]
            in_features = out_features
            out_features = in_features * 2

        self.model_down = nn.Sequential(*layers_down)

        # Residual blocks with AdaIN
        self.res_blocks = nn.ModuleList([ResidualBlock(in_features, embedding_dim) for _ in range(num_res_blocks)])

        layers_up = []
        out_features = in_features // 2
        for _ in range(2):
            layers_up += [
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(in_features, out_features, 3, stride=1, padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True)
            ]
            in_features = out_features
            out_features = in_features // 2

        layers_up += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, 7),
            nn.Tanh()
        ]
        self.model_up = nn.Sequential(*layers_up)

    def forward(self, x, emb, return_features=False, feature_layer="res"):
        """
        feature_layer options:
          "down" -> after downsampling
          "res"  -> after residual blocks
          "up"   -> after upsampling, before final conv
          int    -> numeric index (layer index from whole forward flow)
        """
        features = None

        # Downsample
        x = self.model_down(x)
        if return_features and feature_layer == "down":
            features = x.clone()

        # Residual blocks
        for block in self.res_blocks:
            x = block(x, emb)
        if return_features and feature_layer == "res":
            features = x.clone()

        # Upsample
        for i, layer in enumerate(self.model_up):
            x = layer(x)
            if return_features and feature_layer == "up" and i == len(self.model_up)-2:
                # just before final conv (last layer in model_up is Tanh)
                features = x.clone()

        if return_features:
            return x, features
        return x

# -----------------------------------
#         Discriminator
# -----------------------------------
class ResNetDiscriminator(nn.Module):
    def __init__(self, input_nc=3, ndf=64, embedding_dim=8):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.conv = nn.Sequential(
            nn.Conv2d(input_nc, ndf, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf * 2, 4, stride=2, padding=1),
            nn.InstanceNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 2, ndf * 4, 4, stride=2, padding=1),
            nn.InstanceNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.conv_out = nn.Conv2d(ndf * 4, 1, 4, padding=1)
        self.emb_proj = nn.Linear(embedding_dim, ndf * 4)

    def forward(self, x, emb):
        feat = self.conv(x)           # (B, C, H, W)
        out = self.conv_out(feat)     # (B,1,H,W)

        # Projection: dot product between embedding and global pooled features
        pooled = torch.mean(feat, dim=[2,3])          # (B,C)
        proj = torch.sum(self.emb_proj(emb) * pooled, dim=1, keepdim=True) # (B,1)

        # Broadcast proj to match (B,1,H,W)
        proj = proj.unsqueeze(2).unsqueeze(3).expand_as(out)
        return out + proj
