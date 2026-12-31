import torch
import torch.nn as nn


class _BaseLabelFeatureExtractor(nn.Module):
    """Tokenizes a 3D segmentation mask into patch embeddings for a Transformer encoder."""

    def __init__(self, num_classes=4, d_embed=16, patch_size=16, output_dim=128, volume_size=96):
        super().__init__()
        self.num_classes = num_classes
        self.d_embed = d_embed
        self.patch_size = patch_size
        self.output_dim = output_dim
        self.volume_size = volume_size

        self.class_embedding = nn.Embedding(num_classes, d_embed)
        self.num_patches_per_dim = volume_size // patch_size
        self.num_patches = self.num_patches_per_dim ** 3
        self.patch_feature_dim = (patch_size ** 3) * d_embed

        self.projection = nn.Linear(self.patch_feature_dim, output_dim)
        self.pos_embedding = nn.Parameter(torch.randn(self.num_patches, output_dim))

    def _encode_tokens(self, labels):
        batch_size = labels.shape[0]
        labels = labels.squeeze(1)

        embedded = self.class_embedding(labels)
        p = self.patch_size
        n = self.num_patches_per_dim
        embedded = embedded.view(batch_size, n, p, n, p, n, p, self.d_embed)
        embedded = embedded.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(batch_size, self.num_patches, -1)

        patch_tokens = self.projection(embedded) + self.pos_embedding
        # Transformer uses batch_first=True to avoid per-forward sequence permutes.
        return self.transformer(patch_tokens)


class LabelFeatureExtractor(_BaseLabelFeatureExtractor):
    """Single-layer label tokenizer with mean token pooling."""

    def __init__(self, num_classes=4, d_embed=16, patch_size=16, output_dim=128, volume_size=96):
        super().__init__(num_classes, d_embed, patch_size, output_dim, volume_size)
        self.transformer = nn.TransformerEncoderLayer(
            d_model=output_dim,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )

    def forward(self, labels):
        return self._encode_tokens(labels).mean(dim=1)


class LabelFeatureExtractor2(_BaseLabelFeatureExtractor):
    """Single-layer label tokenizer with learnable attention pooling."""

    def __init__(self, num_classes=4, d_embed=16, patch_size=16, output_dim=128, volume_size=96):
        super().__init__(num_classes, d_embed, patch_size, output_dim, volume_size)
        self.transformer = nn.TransformerEncoderLayer(
            d_model=output_dim,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.attention_pool = nn.Linear(output_dim, 1)

    def forward(self, labels):
        tokens = self._encode_tokens(labels)
        weights = torch.softmax(self.attention_pool(tokens), dim=1)
        return (tokens * weights).sum(dim=1)


class LabelFeatureExtractor3(_BaseLabelFeatureExtractor):
    """Two-layer label tokenizer with learnable attention pooling."""

    def __init__(self, num_classes=4, d_embed=16, patch_size=16, output_dim=128, volume_size=96):
        super().__init__(num_classes, d_embed, patch_size, output_dim, volume_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=output_dim,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.attention_pool = nn.Linear(output_dim, 1)

    def forward(self, labels):
        tokens = self._encode_tokens(labels)
        weights = torch.softmax(self.attention_pool(tokens), dim=1)
        return (tokens * weights).sum(dim=1)


if __name__ == "__main__":
    sample_labels = torch.randint(0, 4, (2, 1, 96, 96, 96))
    extractor = LabelFeatureExtractor(patch_size=8)
    print("Feature shape:", extractor(sample_labels).shape)
