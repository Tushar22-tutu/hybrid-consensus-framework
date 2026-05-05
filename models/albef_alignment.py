# ─────────────────────────────────────────────────────────────
# models/albef_alignment.py
#
# WHY THIS FILE EXISTS:
#   Raw image and text embeddings live in different "spaces" —
#   a visual feature for "yellow lesion" has nothing in common
#   with the text embedding for "chlorosis" unless we explicitly
#   align them. ALBEF (Align Before Fuse) does exactly this.
#
#   ALBEF has three objectives:
#   1. ITC (Image-Text Contrastive): pull matching pairs together,
#      push mismatched pairs apart in the embedding space.
#   2. ITM (Image-Text Matching): binary classifier — does this
#      image actually match this text? Trained on hard negatives.
#   3. MLM (Masked Language Model): predict masked text tokens
#      using BOTH image and text context.
#
#   After alignment, cross-attention fusion creates a joint
#   embedding where visual and linguistic features are coherent.
# ─────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict
import copy


class ImageTextContrastiveLoss(nn.Module):
    """
    ITC Loss — the core alignment objective.

    Intuition:
    Given a batch of N (image, text) pairs, we want:
    - High similarity between MATCHING pairs (diagonal of similarity matrix)
    - Low similarity between NON-MATCHING pairs (off-diagonal)

    This is the same principle as CLIP, but ALBEF applies it BEFORE fusion,
    ensuring the representations are already aligned when cross-attention runs.

    The temperature parameter τ controls how "sharp" the distribution is:
    - Low τ → very sharp (strict alignment required)
    - High τ → soft (more tolerance for near-matches)
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        # Learnable temperature — let the model find the right scale
        self.temperature = nn.Parameter(torch.tensor(temperature))

    def forward(
        self,
        image_embeddings: torch.Tensor,   # [batch, embed_dim]
        text_embeddings: torch.Tensor,    # [batch, embed_dim]
    ) -> torch.Tensor:
        """
        Compute symmetric ITC loss (image→text + text→image) / 2.

        Args:
            image_embeddings: L2-normalized image [CLS] vectors [batch, dim]
            text_embeddings:  L2-normalized text  [CLS] vectors [batch, dim]

        Returns:
            scalar loss
        """
        batch_size = image_embeddings.size(0)

        # L2-normalize so we compute cosine similarity via dot product
        img_norm  = F.normalize(image_embeddings, dim=-1)   # [batch, dim]
        text_norm = F.normalize(text_embeddings,  dim=-1)   # [batch, dim]

        # Compute all-pairs similarity matrix [batch, batch]
        # sim[i, j] = cosine_similarity(image_i, text_j)
        sim_matrix = torch.matmul(img_norm, text_norm.T) / self.temperature

        # Ground truth: diagonal is the only positive pair
        labels = torch.arange(batch_size, device=image_embeddings.device)

        # Symmetric: image→text direction + text→image direction
        loss_i2t = F.cross_entropy(sim_matrix,   labels)   # row-wise
        loss_t2i = F.cross_entropy(sim_matrix.T, labels)   # column-wise

        return (loss_i2t + loss_t2i) / 2.0


class MomentumEncoder(nn.Module):
    """
    Momentum Distillation (MoD) — ALBEF's noise-handling mechanism.

    WHY:
    Agricultural datasets are noisy — a "Tomato Mosaic Virus" image
    might be mislabeled, or the query might describe the wrong disease.
    A standard contrastive model trains on these noisy pairs directly,
    which hurts performance.

    MoD solution:
    - Maintain an EMA (Exponential Moving Average) copy of the encoder
    - The EMA model generates "soft pseudo-labels" from noisy data
    - We distill from these soft labels instead of hard 0/1 targets
    - The EMA model is more stable and robust than the instantaneous model

    The EMA model is NEVER trained with gradients — it's updated via:
        θ_ema = m * θ_ema + (1 - m) * θ_online
    where m = 0.995 (momentum coefficient, very high → slow update)
    """

    def __init__(self, online_model: nn.Module, momentum: float = 0.995):
        super().__init__()
        self.momentum = momentum

        # Deep copy of the online model — this is the EMA "target" model
        self.ema_model = copy.deepcopy(online_model)

        # Freeze EMA model parameters — updated only via @update()
        for param in self.ema_model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def update(self, online_model: nn.Module):
        """
        Update EMA parameters after each training step.
        Call this once per batch: momentum_encoder.update(online_encoder)
        """
        for ema_param, online_param in zip(
            self.ema_model.parameters(),
            online_model.parameters()
        ):
            # Exponential moving average update
            ema_param.data = (
                self.momentum * ema_param.data +
                (1.0 - self.momentum) * online_param.data
            )

    def forward(self, *args, **kwargs):
        return self.ema_model(*args, **kwargs)


class CrossAttentionFusion(nn.Module):
    """
    Cross-modal fusion via multi-head cross-attention.

    WHY cross-attention (not simple concatenation)?
    Concatenation treats all visual tokens equally.
    Cross-attention lets text tokens QUERY the image for
    relevant visual information — e.g., when the text says
    "lesion color", the attention focuses on the colored spot.

    Architecture:
      For each fusion layer:
        - Text tokens attend to image patches (text-to-image cross-attention)
        - Image patches attend to text tokens (image-to-text cross-attention)
        - Residual connections + LayerNorm throughout

    Output: joint embedding Z that captures both modalities.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        fusion_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.fusion_dim = fusion_dim

        # Project both modalities to the same fusion dimension
        self.img_proj  = nn.Linear(embed_dim, fusion_dim)
        self.text_proj = nn.Linear(embed_dim, fusion_dim)

        # Multi-head attention layers for cross-modal interaction
        self.cross_attn_layers = nn.ModuleList([
            CrossAttentionLayer(fusion_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        # Final projection: produce the joint embedding vector
        self.output_proj = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.GELU(),
            nn.LayerNorm(fusion_dim),
        )

    def forward(
        self,
        image_tokens: torch.Tensor,    # [batch, num_patches, embed_dim]
        text_tokens: torch.Tensor,     # [batch, seq_len, embed_dim]
        text_mask: Optional[torch.Tensor] = None,  # [batch, seq_len] attention mask
    ) -> torch.Tensor:
        """
        Returns:
            joint_embedding: [batch, fusion_dim]
            The [CLS] token of the fused representation.
        """
        # Project to fusion dimension
        img  = self.img_proj(image_tokens)    # [batch, num_patches, fusion_dim]
        text = self.text_proj(text_tokens)    # [batch, seq_len, fusion_dim]

        # Iteratively apply cross-attention fusion layers
        for layer in self.cross_attn_layers:
            img, text = layer(img, text, text_mask)

        # Use the [CLS] token (index 0) of the text stream as the joint embedding
        # (It attends to all image patches → aggregates visual info into one vector)
        joint_embedding = self.output_proj(text[:, 0, :])  # [batch, fusion_dim]

        return joint_embedding


class CrossAttentionLayer(nn.Module):
    """
    A single bidirectional cross-attention layer.

    Text → Image direction:  text tokens query image patches
    Image → Text direction:  image patches query text tokens
    Each direction includes: attention + residual + FFN + LayerNorm
    """

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()

        # Text-to-image cross-attention (text queries, image keys/values)
        self.t2i_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.t2i_norm = nn.LayerNorm(dim)

        # Image-to-text cross-attention (image queries, text keys/values)
        self.i2t_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.i2t_norm = nn.LayerNorm(dim)

        # Feed-forward networks (applied after each attention block)
        self.text_ffn = FeedForward(dim, dropout)
        self.img_ffn  = FeedForward(dim, dropout)

    def forward(
        self,
        img_tokens: torch.Tensor,    # [batch, num_patches, dim]
        text_tokens: torch.Tensor,   # [batch, seq_len, dim]
        text_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        # Convert attention_mask to key_padding_mask format:
        # MultiheadAttention expects True = IGNORE this position
        # but our mask has 1=real, 0=pad, so we invert
        key_pad_mask = None
        if text_mask is not None:
            key_pad_mask = (text_mask == 0)  # [batch, seq_len], True = padding

        # ── Text attends to Image ─────────────────────────────
        t2i_out, _ = self.t2i_attn(
            query=text_tokens,
            key=img_tokens,
            value=img_tokens,
        )
        text_tokens = self.t2i_norm(text_tokens + t2i_out)  # residual
        text_tokens = self.text_ffn(text_tokens)

        # ── Image attends to Text ─────────────────────────────
        i2t_out, _ = self.i2t_attn(
            query=img_tokens,
            key=text_tokens,
            value=text_tokens,
            key_padding_mask=key_pad_mask,  # ignore padding tokens
        )
        img_tokens = self.i2t_norm(img_tokens + i2t_out)   # residual
        img_tokens = self.img_ffn(img_tokens)

        return img_tokens, text_tokens


class FeedForward(nn.Module):
    """Standard transformer FFN: Linear → GELU → Dropout → Linear → Residual → Norm."""

    def __init__(self, dim: int, dropout: float = 0.1, expand: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * expand),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * expand, dim),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.net(x))   # pre-norm residual


class ITMLoss(nn.Module):
    """
    Image-Text Matching Loss.

    Binary classifier: given (image, text), does the text describe the image?

    Training strategy (hard negative mining):
    - Positive: original matched pairs (label=1)
    - Hard negatives: find the MOST similar mismatched pair in the batch
      (label=0). These are harder than random negatives and force the model
      to learn fine-grained distinctions (e.g., "early blight" vs "late blight").

    The ITM head is a simple 2-class linear layer applied to the joint embedding.
    """

    def __init__(self, fusion_dim: int = 512):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU(),
            nn.Linear(fusion_dim // 2, 2),  # 2 classes: match / no-match
        )

    def forward(
        self,
        joint_embedding: torch.Tensor,   # [batch, fusion_dim]
        labels: torch.Tensor,            # [batch] — 1=match, 0=no-match
    ) -> torch.Tensor:
        logits = self.head(joint_embedding)  # [batch, 2]
        return F.cross_entropy(logits, labels)
