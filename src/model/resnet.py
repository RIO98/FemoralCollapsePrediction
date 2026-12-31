import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Type, List


class BasicBlock3D(nn.Module):
    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        dropout_rate: float = 0.0
    ) -> None:
        super(BasicBlock3D, self).__init__()
        self.conv1 = nn.Conv3d(inplanes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout3d(p=dropout_rate) if dropout_rate > 0.0 else nn.Identity()

        self.conv2 = nn.Conv3d(planes, planes, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(planes)

        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity: torch.Tensor = x

        out: torch.Tensor = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


class ResNet3D(nn.Module):
    def __init__(
        self,
        block: Type[BasicBlock3D] = BasicBlock3D,
        layers: List[int] = [2, 2, 2, 2],
        num_input_channels: int = 1,
        out_dim: int = 128,
        base_filters: int = 64,
        dropout_rate: float = 0.0
    ) -> None:
        super(ResNet3D, self).__init__()
        self.inplanes: int = base_filters
        self.dropout_rate = dropout_rate

        self.conv1 = nn.Conv3d(num_input_channels, base_filters, kernel_size=7, stride=(2, 2, 2),
                               padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(base_filters)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        # Each subsequent layer scales the number of filters
        self.layer1 = self._make_layer(block, base_filters, layers[0], stride=1, dropout_rate=dropout_rate)
        self.layer2 = self._make_layer(block, base_filters * 2, layers[1], stride=2, dropout_rate=dropout_rate)
        self.layer3 = self._make_layer(block, base_filters * 4, layers[2], stride=2, dropout_rate=dropout_rate)
        self.layer4 = self._make_layer(block, base_filters * 8, layers[3], stride=2, dropout_rate=dropout_rate)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(base_filters * 8 * block.expansion, out_dim)

    @property
    def output_dim(self) -> int:
        return self.fc.out_features

    def _make_layer(
        self,
        block: Type[BasicBlock3D],
        planes: int,
        blocks: int,
        stride: int = 1,
        dropout_rate: float = 0.0
    ) -> nn.Sequential:
        downsample: Optional[nn.Module] = None

        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(planes * block.expansion),
            )

        layers: List[nn.Module] = [block(self.inplanes, planes, stride, downsample, dropout_rate)]
        self.inplanes = planes * block.expansion

        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, dropout_rate=dropout_rate))

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)  # -> (B, base_filters, D/2, H/2, W/2)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)  # -> (B, base_filters, D/4, H/4, W/4)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class TokenizedResNet3D(nn.Module):
    def __init__(
        self,
        block: Type[BasicBlock3D] = BasicBlock3D,
        n_classes: int = 4,
        layers: List[int] = [1, 1, 1, 1],
        out_dim: int = 128,
        base_filters: int = 64,
        embedding_dim: int = 8,
        dropout_rate: float = 0.0
    ) -> None:
        super(TokenizedResNet3D, self).__init__()
        self.inplanes: int = base_filters
        self.dropout_rate = dropout_rate

        self.embedding = nn.Embedding(n_classes, embedding_dim)

        self.conv1 = nn.Conv3d(embedding_dim, base_filters, kernel_size=7, stride=(2, 2, 2),
                               padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(base_filters)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        # Each subsequent layer scales the number of filters
        self.layer1 = self._make_layer(block, base_filters, layers[0], stride=1, dropout_rate=dropout_rate)
        self.layer2 = self._make_layer(block, base_filters * 2, layers[1], stride=2, dropout_rate=dropout_rate)
        self.layer3 = self._make_layer(block, base_filters * 4, layers[2], stride=2, dropout_rate=dropout_rate)
        self.layer4 = self._make_layer(block, base_filters * 8, layers[3], stride=2, dropout_rate=dropout_rate)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(base_filters * 8 * block.expansion, out_dim)

    @property
    def output_dim(self) -> int:
        return self.fc.out_features

    def _make_layer(
        self,
        block: Type[BasicBlock3D],
        planes: int,
        blocks: int,
        stride: int = 1,
        dropout_rate: float = 0.0
    ) -> nn.Sequential:
        downsample: Optional[nn.Module] = None

        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(planes * block.expansion),
            )

        layers: List[nn.Module] = [block(self.inplanes, planes, stride, downsample, dropout_rate)]
        self.inplanes = planes * block.expansion

        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, dropout_rate=dropout_rate))

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.squeeze(1)  # Convert (B, 1, H, W, D) -> (B, H, W, D)
        x = self.embedding(x)  # (B, H, W, D, embedding_dim)
        x = x.permute(0, 4, 1, 2, 3)  # Convert to (B, C, H, W, D) for Conv3D

        x = self.conv1(x)  # -> (B, base_filters, D/2, H/2, W/2)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)  # -> (B, base_filters, D/4, H/4, W/4)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


if __name__ == "__main__":
    # Example: Adjust network size with base_filters and layers.
    # For a smaller network, you might use base_filters=32 and fewer layers.
    # model = SmallResNet3D(num_input_channels=3, out_dim=128, base_filters=64, layers=[1, 1, 1])
    # dummy_input = torch.randn(2, 3, 96, 96, 96)  # (Batch, Channels, Depth, Height, Width)
    # features = model(dummy_input)
    # print("Output shape:", features.shape)

    model = TokenizedResNet3D(out_dim=128, base_filters=64, layers=[1, 1, 1, 1], dropout_rate=0.1)
    dummy_input = torch.randint(high=2, size=(2, 1, 96, 96, 96))  # (Batch, Channels, Depth, Height, Width)
    features = model(dummy_input)
    print("Output shape:", features.shape)