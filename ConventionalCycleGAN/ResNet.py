import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import make_grid

# -----------------------------------
#        Residual Block
# -----------------------------------
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super(ResidualBlock, self).__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3),
            nn.InstanceNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3),
            nn.InstanceNorm2d(dim)
        )

    def forward(self, x):
        return x + self.block(x)

class ResNetGenerator(nn.Module):
    def __init__(self, input_nc=1, output_nc=3, ngf=64, num_res_blocks=6, embedding_dim=8):
        super(ResNetGenerator, self).__init__()
        self.embedding_dim = embedding_dim

        layers = []

        # Initial conv
        layers += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc + embedding_dim, ngf, kernel_size=7),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True)
        ]

        in_features = ngf
        out_features = in_features * 2

        # Downsampling
        for _ in range(2):
            layers += [
                nn.Conv2d(in_features, out_features, kernel_size=3, stride=2, padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True)
            ]
            in_features = out_features
            out_features = in_features * 2

        # Residual blocks
        for _ in range(num_res_blocks):
            layers += [ResidualBlock(in_features)]
        self.feature_index = len(layers)  # Save the index for feature extraction

        # Upsampling
        out_features = in_features // 2
        for _ in range(2):
            layers += [
                # nn.Upsample(scale_factor=2, mode="nearest"),
                # nn.Conv2d(in_features, out_features, 3, stride=1, padding=1),
                nn.ConvTranspose2d(in_features, out_features, kernel_size=3, stride=2, padding=1, output_padding=1),

                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True)
            ]
            in_features = out_features
            out_features = in_features // 2

        # Output layer
        layers += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, kernel_size=7),
            nn.Tanh()
        ]

        self.model = nn.Sequential(*layers)

    def forward(self, x, embedding=None, return_features=False):
        b, _, h, w = x.shape

        if embedding is not None:
            e = embedding.view(b, self.embedding_dim, 1, 1).expand(-1, -1, h, w)
            x_cat = torch.cat([x, e], dim=1)
        else:
            x_cat = x  # <-- Skip embedding if None

        # Forward through layers, track intermediate output
        for i, layer in enumerate(self.model):
            x_cat = layer(x_cat)
            if return_features and i == self.feature_index - 1:
                features = x_cat.clone()

        if return_features:
            return x_cat, features  # output, intermediate features
        return x_cat

# -----------------------------------
#         Discriminator
# -----------------------------------
class ResNetDiscriminator(nn.Module):
    def __init__(self, input_nc=3, ndf=64, embedding_dim=8):
        super(ResNetDiscriminator, self).__init__()
        self.embedding_dim = embedding_dim
        self.input_nc = input_nc

        self.model = nn.Sequential(
            nn.Conv2d(input_nc + embedding_dim, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 4, 1, kernel_size=4, padding=1)
        )

    def forward(self, x, embedding=None):
        b, _, h, w = x.shape

        if embedding is not None:
            e = embedding.view(b, self.embedding_dim, 1, 1).expand(-1, -1, h, w)
            x_cat = torch.cat([x, e], dim=1)
        else:
            x_cat = x  # <-- Skip embedding if None
            
        return self.model(x_cat)