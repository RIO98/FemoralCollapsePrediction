import torch
import torch.nn as nn
import torch.nn.functional as F

class SurvivalNet(nn.Module):
    def __init__(self,
                 image_encoder,  # e.g. a 3D CNN or something
                 tabular_encoder,  # MLP/transformer for tabular data
                 hidden_dim=128):
        super().__init__()
        self.image_encoder = image_encoder
        self.tabular_encoder = tabular_encoder
        # Merge the two feature vectors and output a single risk score
        self.mlp = nn.Sequential(
            nn.Linear(image_encoder.output_dim + tabular_encoder.backbone.d_block, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)  # single scalar => risk score
        )

    def forward(self, image, cont, cat):
        img_feat = self.image_encoder(image)  # shape [B, D_img]
        tab_feat = self.tabular_encoder(cont, cat)  # shape [B, D_tab]
        concat_feat = torch.cat([img_feat, tab_feat], dim=1)  # shape [B, D_img+D_tab]
        risk_score = self.mlp(concat_feat)  # shape [B, 1]
        return risk_score.squeeze(dim=1)  # shape [B], 1D

class SurvivalEmbedNet(nn.Module):
    def __init__(self,
                 image_encoder,  # e.g. a 3D CNN or something
                 label_encoder,
                 tabular_encoder,  # MLP/transformer for tabular data
                 hidden_dim=128):
        super().__init__()
        self.image_encoder = image_encoder
        self.label_encoder = label_encoder
        self.tabular_encoder = tabular_encoder
        self.input_dim = image_encoder.output_dim + label_encoder.output_dim + tabular_encoder.backbone.d_block
        # Merge the two feature vectors and output a single risk score
        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, self.input_dim * 2),
            nn.BatchNorm1d(self.input_dim * 2),
            nn.ReLU(),
            nn.Linear(self.input_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1, bias=False)  # single scalar => risk score
        )

    def forward(self, image, label, cont, cat):
        img_feat = self.image_encoder(image)  # shape [B, D_img]
        lbl_feat = self.label_encoder(label)  # shape [B, D_lbl]
        tab_feat = self.tabular_encoder(cont, cat)  # shape [B, D_tab]
        concat_feat = torch.cat([img_feat, lbl_feat, tab_feat], dim=1)  # shape [B, D_img+D_lbl+D_tab]
        risk_score = self.mlp(concat_feat)  # shape [B, 1]
        return risk_score.squeeze(dim=1)  # shape [B], 1D

class SurvivalEmbedNet2(nn.Module):
    def __init__(self,
                 image_encoder,  # e.g. a 3D CNN or something
                 label_encoder,
                 tabular_encoder,  # MLP/transformer for tabular data
                 hidden_dim=128):
        super().__init__()
        self.image_encoder = image_encoder
        self.label_encoder = label_encoder
        self.tabular_encoder = tabular_encoder
        # Merge the two feature vectors and output a single risk score
        self.mlp = nn.Sequential(
            nn.Linear(image_encoder.output_dim + label_encoder.output_dim + tabular_encoder.backbone.d_block, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)  # single scalar => risk score
        )

    def forward(self, image, label, cont, cat):
        img_feat = self.image_encoder(image)  # shape [B, D_img]
        lbl_feat = self.label_encoder(label)  # shape [B, D_lbl]
        tab_feat = self.tabular_encoder(cont, cat)  # shape [B, D_tab]
        concat_feat = torch.cat([img_feat, lbl_feat, tab_feat], dim=1)  # shape [B, D_img+D_lbl+D_tab]
        risk_score = self.mlp(concat_feat)  # shape [B, 1]
        return risk_score.squeeze(dim=1)  # shape [B], 1D

class SurvivalEmbedNet3(nn.Module):
    def __init__(self,
                 image_encoder,  # e.g. a 3D CNN
                 label_encoder,
                 tabular_encoder,  # MLP/transformer for tabular data
                 hidden_dim=128,
                 dropout_prob=0.0):
        super().__init__()
        self.image_encoder = image_encoder
        self.label_encoder = label_encoder
        self.tabular_encoder = tabular_encoder

        # Determine output dimensions (assuming each encoder exposes an output_dim attribute)
        img_dim = image_encoder.output_dim
        lbl_dim = label_encoder.output_dim
        tab_dim = getattr(tabular_encoder, "output_dim", tabular_encoder.backbone.d_block)

        fusion_dim = img_dim + lbl_dim + tab_dim

        self.mlp = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout_prob),

            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_prob),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_prob),

            nn.Linear(hidden_dim // 2, 1)  # single scalar => risk score
        )

    def forward(self, image, label, cont, cat):
        img_feat = self.image_encoder(image)  # shape [B, D_img]
        lbl_feat = self.label_encoder(label)  # shape [B, D_lbl]
        tab_feat = self.tabular_encoder(cont, cat)  # shape [B, D_tab]

        # Optionally, you could apply modality-specific projection layers here

        concat_feat = torch.cat([img_feat, lbl_feat, tab_feat], dim=1)  # shape [B, fusion_dim]
        risk_score = self.mlp(concat_feat)  # shape [B, 1]
        return risk_score.squeeze(dim=1)  # shape [B]

class SurvivalEmbedNet4(nn.Module):
    def __init__(self,
                 image_encoder,  # e.g. a 3D CNN
                 label_encoder,
                 tabular_encoder,  # MLP/transformer for tabular data
                 hidden_dim=128,
                 dropout_prob=0.0):
        super().__init__()
        self.image_encoder = image_encoder
        self.label_encoder = label_encoder
        self.tabular_encoder = tabular_encoder

        # Determine output dimensions (assuming each encoder exposes an output_dim attribute)
        img_dim = image_encoder.output_dim
        lbl_dim = label_encoder.output_dim
        tab_dim = getattr(tabular_encoder, "output_dim", tabular_encoder.backbone.d_block)

        fusion_dim = img_dim + lbl_dim + tab_dim

        self.mlp = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim * 2),
            nn.BatchNorm1d(fusion_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout_prob),

            nn.Linear(fusion_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_prob),

            nn.Linear(hidden_dim, 1)  # single scalar => risk score
        )

    def forward(self, image, label, cont, cat):
        img_feat = self.image_encoder(image)  # shape [B, D_img]
        lbl_feat = self.label_encoder(label)  # shape [B, D_lbl]
        tab_feat = self.tabular_encoder(cont, cat)  # shape [B, D_tab]

        # Optionally, you could apply modality-specific projection layers here

        concat_feat = torch.cat([img_feat, lbl_feat, tab_feat], dim=1)  # shape [B, fusion_dim]
        risk_score = self.mlp(concat_feat)  # shape [B, 1]
        return risk_score.squeeze(dim=1)  # shape [B]

class SurvivalEmbedNet5(nn.Module):
    def __init__(self,
                 image_encoder,  # e.g. a 3D CNN
                 label_encoder,
                 tabular_encoder,  # MLP/transformer for tabular data
                 dropout_prob=0.0):
        super().__init__()
        self.image_encoder = image_encoder
        self.label_encoder = label_encoder
        self.tabular_encoder = tabular_encoder

        # Determine output dimensions (assuming each encoder exposes an output_dim attribute)
        img_dim = image_encoder.output_dim
        lbl_dim = label_encoder.output_dim
        tab_dim = getattr(tabular_encoder, "output_dim", tabular_encoder.backbone.d_block)

        fusion_dim = img_dim + lbl_dim + tab_dim

        self.mlp = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim * 2),
            nn.BatchNorm1d(fusion_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout_prob),

            nn.Linear(fusion_dim * 2, 1)  # single scalar => risk score
        )

    def forward(self, image, label, cont, cat):
        img_feat = self.image_encoder(image)  # shape [B, D_img]
        lbl_feat = self.label_encoder(label)  # shape [B, D_lbl]
        tab_feat = self.tabular_encoder(cont, cat)  # shape [B, D_tab]

        # Optionally, you could apply modality-specific projection layers here

        concat_feat = torch.cat([img_feat, lbl_feat, tab_feat], dim=1)  # shape [B, fusion_dim]
        risk_score = self.mlp(concat_feat)  # shape [B, 1]
        return risk_score.squeeze(dim=1)  # shape [B]

class SurvivalEmbedNetSwitch(nn.Module):
    def __init__(self,
                 image_encoder=None,  # Optional
                 label_encoder=None,  # Optional
                 tabular_encoder=None,  # Optional
                 hidden_dim=128):
        super().__init__()
        self.image_encoder = image_encoder
        self.label_encoder = label_encoder
        self.tabular_encoder = tabular_encoder

        # 1) Compute input_dim from all available encoders
        input_dim = 0
        if self.image_encoder is not None:
            input_dim += self.image_encoder.output_dim
        if self.label_encoder is not None:
            input_dim += self.label_encoder.output_dim
        if self.tabular_encoder is not None:
            input_dim += self.tabular_encoder.backbone.d_block

        # 2) Define the MLP based on the total input dimension
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)  # single scalar => risk score
        )

    def forward(self, image=None, label=None, cont=None, cat=None):
        # 3) Accumulate encoder features that exist and have valid inputs
        feats = []
        if self.image_encoder is not None and image is not None:
            feats.append(self.image_encoder(image))
        if self.label_encoder is not None and label is not None:
            feats.append(self.label_encoder(label))
        if self.tabular_encoder is not None and cont is not None and cat is not None:
            feats.append(self.tabular_encoder(cont, cat))

        if len(feats) == 0:
            raise ValueError("No valid encoders or inputs provided to forward method.")

        # Concatenate available features along dim=1
        concat_feat = torch.cat(feats, dim=1)

        # Pass through MLP to get risk score
        risk_score = self.mlp(concat_feat)

        # Return as a 1D tensor [B]
        return risk_score.squeeze(dim=1)

class SurvivalCrossAttentionNet(nn.Module):
    def __init__(self,
                 image_encoder,  # e.g. a 3D CNN
                 tabular_encoder,  # Transformer/MLP for tabular data
                 hidden_dim=128,
                 num_heads=4):  # Number of attention heads
        super().__init__()
        self.image_encoder = image_encoder
        self.tabular_encoder = tabular_encoder

        # Cross-Attention Layer (image features as query, tabular features as key & value)
        self.cross_attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)

        # Merge the two feature vectors after attention and output a single risk score
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)  # Single scalar => risk score
        )

        # Linear projections to match attention embedding size
        self.image_proj = nn.Linear(image_encoder.output_dim, hidden_dim)
        self.tabular_proj = nn.Linear(tabular_encoder.backbone.d_block, hidden_dim)

    def forward(self, image, cont, cat):
        # Extract feature embeddings
        img_feat = self.image_encoder(image)  # shape [B, D_img]
        tab_feat = self.tabular_encoder(cont, cat)  # shape [B, D_tab]

        # Project features to common hidden_dim space
        img_feat = self.image_proj(img_feat).unsqueeze(1)  # shape [B, 1, hidden_dim]
        tab_feat = self.tabular_proj(tab_feat).unsqueeze(1)  # shape [B, 1, hidden_dim]

        # Cross-Attention: Image queries information from tabular features
        attn_output, _ = self.cross_attention(img_feat, tab_feat, tab_feat)  # shape [B, 1, hidden_dim]

        # Flatten for MLP
        fused_representation = attn_output.squeeze(1)  # shape [B, hidden_dim]
        risk_score = self.mlp(fused_representation)  # shape [B, 1]

        return risk_score.squeeze(dim=1)  # shape [B], 1D

class SurvivalCrossAttentionNet2(nn.Module):
    def __init__(self,
                 image_encoder,  # e.g. a 3D CNN
                 tabular_encoder,  # Transformer/MLP for tabular data
                 hidden_dim=128,
                 num_heads=4):  # Number of attention heads
        super().__init__()
        self.image_encoder = image_encoder
        self.tabular_encoder = tabular_encoder

        # Cross-Attention Layer (image features as query, tabular features as key & value)
        self.cross_attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)

        # Merge the two feature vectors after attention and output a single risk score
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)  # Single scalar => risk score
        )

        # Linear projections to match attention embedding size
        self.image_proj = nn.Linear(image_encoder.output_dim, hidden_dim)
        self.tabular_proj = nn.Linear(tabular_encoder.backbone.d_block, hidden_dim)

    def forward(self, image, cont, cat):
        # Extract feature embeddings
        img_feat = self.image_encoder(image).unsqueeze(1)  # shape [B, 1, hidden_dim]
        tab_feat = self.tabular_encoder(cont, cat).unsqueeze(1)  # shape [B, 1, hidden_dim]

        # Cross-Attention: Image queries information from tabular features
        attn_output, _ = self.cross_attention(img_feat, tab_feat, tab_feat)  # shape [B, 1, hidden_dim]

        # Flatten for MLP
        fused_representation = attn_output.squeeze(1)  # shape [B, hidden_dim]
        risk_score = self.mlp(fused_representation)  # shape [B, 1]

        return risk_score.squeeze(dim=1)  # shape [B], 1D

class SurvivalContrastNet(nn.Module):
    def __init__(self,
                 image_encoder,  # e.g. a 3D CNN
                 label_encoder,
                 tabular_encoder,  # MLP/transformer for tabular data
                 dropout_prob=0.0):
        super().__init__()
        self.image_encoder = image_encoder
        self.label_encoder = label_encoder
        self.tabular_encoder = tabular_encoder

        # Determine output dimensions (assuming each encoder exposes an output_dim attribute)
        img_dim = image_encoder.output_dim
        lbl_dim = label_encoder.output_dim
        tab_dim = getattr(tabular_encoder, "output_dim", tabular_encoder.backbone.d_block)

        fusion_dim = img_dim + lbl_dim + tab_dim

        self.mlp = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim * 2),
            nn.BatchNorm1d(fusion_dim * 2),
            nn.ELU(),
            nn.Dropout(dropout_prob),
        )
        self.out_layer = nn.Linear(fusion_dim * 2, 1, bias=False)  # single scalar => risk score

    def forward(self, image, label, cont, cat):
        img_feat = self.image_encoder(image)  # shape [B, D_img]
        lbl_feat = self.label_encoder(label)  # shape [B, D_lbl]
        tab_feat = self.tabular_encoder(cont, cat)  # shape [B, D_tab]

        concat_feat = torch.cat([img_feat, lbl_feat, tab_feat], dim=1)  # shape [B, fusion_dim]
        feat = self.mlp(concat_feat)  # shape [B, fusion_dim * 2]
        risk_score = self.out_layer(feat) # shape [B, 1]
        return feat, risk_score.squeeze(dim=1)

class SurvivalContrastNet2(nn.Module):
    def __init__(self,
                 image_encoder,  # e.g. a 3D CNN or something
                 tabular_encoder,  # MLP/transformer for tabular data
                 hidden_dim=128):
        super().__init__()
        self.image_encoder = image_encoder
        self.tabular_encoder = tabular_encoder
        # Merge the two feature vectors and output a single risk score
        self.mlp = nn.Sequential(
            nn.Linear(image_encoder.output_dim + tabular_encoder.backbone.d_block, hidden_dim),
            nn.ReLU(),
        )
        self.out_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, image, cont, cat):
        img_feat = self.image_encoder(image)  # shape [B, D_img]
        tab_feat = self.tabular_encoder(cont, cat)  # shape [B, D_tab]
        concat_feat = torch.cat([img_feat, tab_feat], dim=1)  # shape [B, D_img+D_tab]
        feat = self.mlp(concat_feat)  # shape [B, hidden_dim]
        risk_score = self.out_layer(feat)  # shape [B, 1]
        return feat, risk_score.squeeze(dim=1)

class SurvivalContrastNet3(nn.Module):
    def __init__(self,
                 image_encoder,  # e.g. a 3D CNN or something
                 tabular_encoder,  # MLP/transformer for tabular data
                 hidden_dim=128):
        super().__init__()
        self.image_encoder = image_encoder
        self.tabular_encoder = tabular_encoder
        # Merge the two feature vectors and output a single risk score
        self.mlp = nn.Sequential(
            nn.Linear(image_encoder.output_dim + tabular_encoder.backbone.d_block, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.out_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, image, cont, cat):
        img_feat = self.image_encoder(image)  # shape [B, D_img]
        tab_feat = self.tabular_encoder(cont, cat)  # shape [B, D_tab]
        concat_feat = torch.cat([img_feat, tab_feat], dim=1)  # shape [B, D_img+D_tab]
        feat = self.mlp(concat_feat)  # shape [B, hidden_dim]
        risk_score = self.out_layer(feat)  # shape [B, 1]
        return feat, risk_score.squeeze(dim=1)

class SurvivalContrastNet4(nn.Module):
    def __init__(self,
                 image_encoder,  # e.g. a 3D CNN or something
                 tabular_encoder,  # MLP/transformer for tabular data
                 dropout_prob=0.0):
        super().__init__()
        self.image_encoder = image_encoder
        self.tabular_encoder = tabular_encoder
        tab_dim = getattr(tabular_encoder, "output_dim", tabular_encoder.backbone.d_block)
        self.input_dim = image_encoder.output_dim + tab_dim
        # Merge the two feature vectors and output a single risk score
        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, 128 * 3),
            nn.BatchNorm1d(128 * 3),
            nn.ELU(),
            nn.Dropout(dropout_prob),
        )
        self.out_layer = nn.Linear(128 * 3, 1, bias=False)

    def forward(self, image, cont, cat):
        img_feat = self.image_encoder(image)  # shape [B, D_img]
        tab_feat = self.tabular_encoder(cont, cat)  # shape [B, D_tab]
        concat_feat = torch.cat([img_feat, tab_feat], dim=1)  # shape [B, D_img+D_lbl+D_tab]
        feat = self.mlp(concat_feat)  # shape [B, 1]
        risk_score = self.out_layer(feat)
        return feat, risk_score.squeeze(dim=1)  # shape [B], 1D

class SurvivalSelfAttentionNet(nn.Module):
    def __init__(
            self,
            image_encoder,  # e.g. a 3D CNN
            label_encoder,  # e.g. an embedding or MLP
            tabular_encoder,  # e.g. an MLP or transformer for tabular data
            attention_dim=128,
            num_heads=4,
            dropout_prob=0.0
    ):
        super().__init__()
        self.image_encoder = image_encoder
        self.label_encoder = label_encoder
        self.tabular_encoder = tabular_encoder

        # -------------------------
        # 1) Projection Layers
        # -------------------------
        # Each encoder might have different output dims; we project them
        # all to a common 'attention_dim' for attention.
        self.img_proj = nn.Linear(image_encoder.output_dim, attention_dim)
        self.lbl_proj = nn.Linear(label_encoder.output_dim, attention_dim)

        # For tabular, either your tabular_encoder has output_dim or you can
        # compute it similarly. Here, we show a fallback attribute:
        if hasattr(tabular_encoder, "output_dim"):
            tab_dim = tabular_encoder.output_dim
        else:
            tab_dim = tabular_encoder.backbone.d_block  # Just for example

        self.tab_proj = nn.Linear(tab_dim, attention_dim)

        # -------------------------
        # 2) Self-Attention Module
        # -------------------------
        # Using PyTorch's MultiheadAttention with batch_first=True
        # so input is shape [B, seq_len, embed_dim].
        self.attention = nn.MultiheadAttention(
            embed_dim=attention_dim,
            num_heads=num_heads,
            dropout=dropout_prob,
            batch_first=True
        )

        # -------------------------
        # 3) Post-Attention MLP
        # -------------------------
        # After attention, we'll reduce the sequence of tokens (3 in this case)
        # into a single fused vector and pass it to an MLP.
        self.mlp = nn.Sequential(
            nn.Linear(attention_dim, attention_dim * 3),
            nn.BatchNorm1d(attention_dim * 3),
            nn.ELU(),
            nn.Dropout(dropout_prob),
        )
        self.out_layer = nn.Linear(attention_dim * 3, 1, bias=False)  # single scalar => risk score

    def forward(self, image, label, cont, cat):
        # -------------------------
        # 1) Get base features
        # -------------------------
        img_feat = self.image_encoder(image)  # shape [B, D_img]
        lbl_feat = self.label_encoder(label)  # shape [B, D_lbl]
        tab_feat = self.tabular_encoder(cont, cat)  # shape [B, D_tab]

        # -------------------------
        # 2) Project to attention_dim
        # -------------------------
        img_feat = self.img_proj(img_feat)  # shape [B, attention_dim]
        lbl_feat = self.lbl_proj(lbl_feat)  # shape [B, attention_dim]
        tab_feat = self.tab_proj(tab_feat)  # shape [B, attention_dim]

        # -------------------------
        # 3) Form token sequence
        # -------------------------
        # We'll create three tokens along dim=1: shape => [B, 3, attention_dim]
        tokens = torch.stack([img_feat, lbl_feat, tab_feat], dim=1)

        # -------------------------
        # 4) Apply self-attention
        # -------------------------
        # Q=K=V = tokens, shape remains [B, 3, attention_dim].
        attended, _ = self.attention(tokens, tokens, tokens)

        # -------------------------
        # 5) Pool or select final embedding
        # -------------------------
        # For a small number of tokens (3), one common approach is just mean-pooling.
        fused_feat = attended.mean(dim=1)  # shape [B, attention_dim]

        # -------------------------
        # 6) MLP -> output
        # -------------------------
        feat = self.mlp(fused_feat)  # shape [B, attention_dim * 3]
        risk_score = self.out_layer(feat)  # shape [B, 1]
        return feat, risk_score.squeeze(dim=1)

class SurvivalSelfAttentionNet2(nn.Module):
    def __init__(
            self,
            image_encoder,
            label_encoder,
            tabular_encoder,
            attention_dim=128,
            num_heads=4,
            dropout_prob=0.0
    ):
        super().__init__()
        self.image_encoder = image_encoder
        self.label_encoder = label_encoder
        self.tabular_encoder = tabular_encoder

        # 1) Projection Layers
        self.img_proj = nn.Linear(image_encoder.output_dim, attention_dim)
        self.lbl_proj = nn.Linear(label_encoder.output_dim, attention_dim)

        if hasattr(tabular_encoder, "output_dim"):
            tab_dim = tabular_encoder.output_dim
        else:
            tab_dim = tabular_encoder.backbone.d_block

        self.tab_proj = nn.Linear(tab_dim, attention_dim)

        # 2) Self-Attention Module
        self.attention = nn.MultiheadAttention(
            embed_dim=attention_dim,
            num_heads=num_heads,
            dropout=dropout_prob,
            batch_first=True
        )

        # 3) Post-Attention MLP
        self.mlp = nn.Sequential(
            nn.Linear(attention_dim, attention_dim * 3),
            nn.BatchNorm1d(attention_dim * 3),
            nn.ELU(),
            nn.Dropout(dropout_prob),
        )
        self.out_layer = nn.Linear(attention_dim * 3, 1, bias=False)

        # ---------------------------------------------------------
        # LEARNABLE WEIGHTS FOR POOLING
        # ---------------------------------------------------------
        # We have 3 tokens (image, label, tabular).
        # Initialize them to zeros or small random values.
        self.pool_weights = nn.Parameter(torch.zeros(3))

    def forward(self, image, label, cont, cat):
        # 1) Get base features
        img_feat = self.image_encoder(image)
        lbl_feat = self.label_encoder(label)
        tab_feat = self.tabular_encoder(cont, cat)

        # 2) Project to attention_dim
        img_feat = self.img_proj(img_feat)
        lbl_feat = self.lbl_proj(lbl_feat)
        tab_feat = self.tab_proj(tab_feat)

        # 3) Form token sequence => [B, 3, attention_dim]
        tokens = torch.stack([img_feat, lbl_feat, tab_feat], dim=1)

        # 4) Apply self-attention => [B, 3, attention_dim]
        attended, _ = self.attention(tokens, tokens, tokens)

        # ---------------------------------------------------------
        # 5) LEARNABLE WEIGHTED POOLING
        # ---------------------------------------------------------
        # Instead of mean-pooling, compute normalized weights and
        # perform a weighted sum of the tokens for each sample.
        weights = F.softmax(self.pool_weights, dim=0)  # shape: [3]
        # Expand shape for broadcasting: [1, 3, 1]
        weights_expanded = weights.unsqueeze(0).unsqueeze(-1)
        # Weighted sum => shape [B, attention_dim]
        fused_feat = torch.sum(attended * weights_expanded, dim=1)

        # 6) MLP -> output
        feat = self.mlp(fused_feat)
        risk_score = self.out_layer(feat)
        return feat, risk_score.squeeze(dim=1)

class SurvivalContrastEmbedNet(nn.Module):
    def __init__(self,
                 image_encoder,  # e.g. a 3D CNN or something
                 label_encoder,
                 tabular_encoder,  # MLP/transformer for tabular data
                 hidden_dim=128):
        super().__init__()
        self.image_encoder = image_encoder
        self.label_encoder = label_encoder
        self.tabular_encoder = tabular_encoder
        # Merge the two feature vectors and output a single risk score
        self.mlp = nn.Sequential(
            nn.Linear(image_encoder.output_dim + label_encoder.output_dim + tabular_encoder.backbone.d_block, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        self.out_layer = nn.Linear(hidden_dim // 2, 1)

    def forward(self, image, label, cont, cat):
        img_feat = self.image_encoder(image)  # shape [B, D_img]
        lbl_feat = self.label_encoder(label)  # shape [B, D_lbl]
        tab_feat = self.tabular_encoder(cont, cat)  # shape [B, D_tab]
        concat_feat = torch.cat([img_feat, lbl_feat, tab_feat], dim=1)  # shape [B, D_img+D_lbl+D_tab]
        feat = self.mlp(concat_feat)  # shape [B, 1]
        risk_score = self.out_layer(feat)
        return feat, risk_score.squeeze(dim=1)  # shape [B], 1D

class SurvivalContrastEmbedNet2(nn.Module):
    def __init__(self,
                 image_encoder,  # e.g. a 3D CNN or something
                 label_encoder,
                 tabular_encoder,  # MLP/transformer for tabular data
                 dropout_prob=0.0):
        super().__init__()
        self.image_encoder = image_encoder
        self.label_encoder = label_encoder
        self.tabular_encoder = tabular_encoder
        tab_dim = getattr(tabular_encoder, "output_dim", tabular_encoder.backbone.d_block)
        self.input_dim = image_encoder.output_dim + label_encoder.output_dim + tab_dim
        # Merge the two feature vectors and output a single risk score
        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, 128 * 3),
            nn.BatchNorm1d(128 * 3),
            nn.ELU(),
            nn.Dropout(dropout_prob),
        )
        self.out_layer = nn.Linear(128 * 3, 1, bias=False)

    def forward(self, image, label, cont, cat):
        img_feat = self.image_encoder(image)  # shape [B, D_img]
        lbl_feat = self.label_encoder(label)  # shape [B, D_lbl]
        tab_feat = self.tabular_encoder(cont, cat)  # shape [B, D_tab]
        concat_feat = torch.cat([img_feat, lbl_feat, tab_feat], dim=1)  # shape [B, D_img+D_lbl+D_tab]
        feat = self.mlp(concat_feat)  # shape [B, 1]
        risk_score = self.out_layer(feat)
        return feat, risk_score.squeeze(dim=1)  # shape [B], 1D

class SurvivalContrastEmbedNet3(nn.Module):
    def __init__(self,
                 image_encoder,  # e.g. a 3D CNN or something
                 label_encoder,
                 tabular_encoder,  # MLP/transformer for tabular data
                 dropout_prob=0.0):
        super().__init__()
        self.image_encoder = image_encoder
        self.label_encoder = label_encoder
        self.tabular_encoder = tabular_encoder
        tab_dim = getattr(tabular_encoder, "output_dim", tabular_encoder.backbone.d_block)
        self.input_dim = image_encoder.output_dim + label_encoder.output_dim + tab_dim
        # Merge the two feature vectors and output a single risk score
        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, 128 * 3),
            nn.BatchNorm1d(128 * 3),
            nn.ELU(),
            nn.Linear(128 * 3, 128 * 3),
            nn.BatchNorm1d(128 * 3),
            nn.ELU(),
            nn.Dropout(dropout_prob),
        )
        self.out_layer = nn.Linear(128 * 3, 1, bias=False)

    def forward(self, image, label, cont, cat):
        img_feat = self.image_encoder(image)  # shape [B, D_img]
        lbl_feat = self.label_encoder(label)  # shape [B, D_lbl]
        tab_feat = self.tabular_encoder(cont, cat)  # shape [B, D_tab]
        concat_feat = torch.cat([img_feat, lbl_feat, tab_feat], dim=1)  # shape [B, D_img+D_lbl+D_tab]
        feat = self.mlp(concat_feat)  # shape [B, 1]
        risk_score = self.out_layer(feat)
        return feat, risk_score.squeeze(dim=1)  # shape [B], 1D

class ClinicMLP(nn.Module):
    def __init__(self, input_dim=5, cat_cardinalities=None, output_dim=64, embedding_dims=None):
        super().__init__()

        if embedding_dims is None:
            embedding_dims = [16, 16, 16, 16, 16]
        if cat_cardinalities is None:
            cat_cardinalities = [2, 4, 3, 3, 3]
        self.output_dim = output_dim
        self.embeddings = nn.ModuleList([nn.Embedding(num_categories, emb_dim)
                                         for num_categories, emb_dim in zip(cat_cardinalities, embedding_dims)])

        total_emb_dim = sum(embedding_dims)

        # Define MLP
        self.mlp = nn.Sequential(
            nn.Linear(total_emb_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
        )

    def forward(self, temp, x_cat):
        """
        x_cat: Categorical input tensor of shape (B, 5)
        """
        # Apply embeddings and concatenate
        embedded_features = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_embedded = torch.cat(embedded_features, dim=1)  # shape [B, total_emb_dim]

        # Pass through MLP
        return self.mlp(x_embedded)

if __name__ == '__main__':
    a = ClinicMLP(10, 1)
    print(hasattr(a, "output_dim"))