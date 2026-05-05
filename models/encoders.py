# ─────────────────────────────────────────────────────────────
# models/encoders.py
#
# WHY THIS FILE EXISTS:
#   We need separate, specialized encoders for each modality
#   before we can align and fuse them.
#
#   VisionEncoder:
#     Uses ViT-B/16 (Vision Transformer, Base, 16×16 patches).
#     WHY ViT over CNN?
#     - ViT models global relationships across the whole image
#       (important: disease patterns may span the entire leaf)
#     - ViT patch embeddings naturally align with text tokens —
#       both are sequences, making cross-attention intuitive
#     - Pretrained on ImageNet, strong transfer to leaf images
#
#   TextEncoder:
#     Uses BERT (6-layer lite version for edge deployment).
#     WHY BERT?
#     - Same tokenizer that ALBEF expects
#     - Bidirectional context (unlike GPT which is unidirectional)
#     - [CLS] token provides a single sentence-level vector
# ─────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
import timm
from typing import Tuple, Optional


class VisionEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "vit_base_patch16_224",
        embed_dim: int = 768,
        pretrained: bool = True,
        freeze_layers: int = 8,
    ):
        super().__init__()
        print(f"[VisionEncoder] Loading {model_name}, pretrained={pretrained}")
        self.vit = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.embed_dim = embed_dim
        self._freeze_early_layers(freeze_layers)

    def _freeze_early_layers(self, num_layers: int):
        for param in self.vit.patch_embed.parameters():
            param.requires_grad = False
        for i, block in enumerate(self.vit.blocks):
            if i < num_layers:
                for param in block.parameters():
                    param.requires_grad = False

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        patch_embeddings = self.vit.forward_features(images)
        cls_embedding = patch_embeddings[:, 0, :]
        return patch_embeddings, cls_embedding


class TextEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        embed_dim: int = 768,
        pretrained: bool = True,
        freeze_layers: int = 4,
    ):
        super().__init__()
        print(f"[TextEncoder] Loading {model_name}, pretrained={pretrained}")
        config = AutoConfig.from_pretrained(model_name)
        if pretrained:
            self.bert = AutoModel.from_pretrained(model_name, config=config)
        else:
            self.bert = AutoModel.from_config(config)
        self.embed_dim = embed_dim
        if freeze_layers > 0:
            self._freeze_early_layers(freeze_layers)

    def _freeze_early_layers(self, num_layers: int):
        for param in self.bert.embeddings.parameters():
            param.requires_grad = False
        for i, layer in enumerate(self.bert.encoder.layer):
            if i < num_layers:
                for param in layer.parameters():
                    param.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        token_embeddings = outputs.last_hidden_state
        cls_embedding = token_embeddings[:, 0, :]
        return token_embeddings, cls_embedding


class MLMHead(nn.Module):
    def __init__(self, hidden_dim: int = 768, vocab_size: int = 30522):
        super().__init__()
        self.dense = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.GELU()
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.decoder = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = self.dense(hidden_states)
        x = self.activation(x)
        x = self.layer_norm(x)
        return self.decoder(x)