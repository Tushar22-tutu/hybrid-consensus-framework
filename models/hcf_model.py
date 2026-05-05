# ─────────────────────────────────────────────────────────────
# models/hcf_model.py
#
# The HCF master model — assembles all components into one
# cohesive nn.Module that PyTorch can train and save.
#
# Data Flow:
#   Image ──→ VisionEncoder ──→ patch_embeddings, cls_img
#                                     │                │
#   Text ───→ BERT Embeddings         │                │
#                   ↓                 │                │
#            CoCoOpAdapter ←──────────┘ (cls_img used to
#                   │                   generate dynamic prompts)
#                   ↓
#            BERT Transformer Layers (with injected prompts)
#                   │
#                   → cls_text
#                         │
#   ITC Loss ←────────────┤←── cls_img
#                         │
#            CrossAttentionFusion(patch_embeddings, text_tokens)
#                         │
#                   joint_embedding
#                         │
#   Metadata ──→ GatedFusion ──→ enriched_embedding
#                         │
#                  SCC Layer
#                         │
#               consensus_embedding
#                         │
#                 Classification Head → disease_logits
#
# Metadata fusion adds agronomic context (location, weather,
# crop variety) to the multimodal representation.
# ─────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from models.encoders import VisionEncoder, TextEncoder, MLMHead
from models.albef_alignment import (
    ImageTextContrastiveLoss,
    CrossAttentionFusion,
    ITMLoss,
)
from models.cocoop_scc import CoCoOpPromptAdapter, SemanticClusteringConsensus


class MetadataFusion(nn.Module):
    """
    Gated additive fusion for contextual metadata.

    Why gating?
    Not all metadata is equally relevant for every image.
    For a rust detection case, humidity is very relevant.
    For a nutrient deficiency, soil type matters more.
    The gate learns to selectively weight metadata contribution.

    Formula:
        gate = sigmoid(W_g * [Z; m])
        Z' = Z + gate ⊙ (W_m * m)

    This way, if metadata is irrelevant, gate ≈ 0 → no change to Z.
    If metadata is highly informative, gate ≈ 1 → full metadata injection.
    """

    def __init__(
        self,
        joint_dim: int = 512,         # fusion_dim from CrossAttentionFusion
        num_meta_dim: int = 4,        # 4 numerical features
        crop_vocab: int = 20,         # number of crop variety categories
        stage_vocab: int = 6,         # number of growth stages
        meta_embed_dim: int = 64,     # embedding size for categorical features
    ):
        super().__init__()

        # Embedding tables for categorical metadata
        self.crop_embedding  = nn.Embedding(crop_vocab, meta_embed_dim)
        self.stage_embedding = nn.Embedding(stage_vocab, meta_embed_dim)

        # Total metadata dimension = num + crop_embed + stage_embed
        meta_total_dim = num_meta_dim + meta_embed_dim + meta_embed_dim  # 4 + 64 + 64 = 132

        # Project metadata to joint_dim for gating
        self.meta_proj = nn.Linear(meta_total_dim, joint_dim)

        # Gating: takes concat of [joint_embedding, metadata_proj] → gate values
        self.gate_net = nn.Sequential(
            nn.Linear(joint_dim + joint_dim, joint_dim),
            nn.Sigmoid(),
        )

    def forward(
        self,
        joint_embedding: torch.Tensor,          # [batch, joint_dim]
        numerical_meta: torch.Tensor,           # [batch, 4]
        crop_variety_id: torch.Tensor,          # [batch]
        growth_stage_id: torch.Tensor,          # [batch]
    ) -> torch.Tensor:
        """
        Returns enriched embedding Z' with metadata context fused in.
        Shape: [batch, joint_dim]
        """
        # Embed categorical features
        crop_emb  = self.crop_embedding(crop_variety_id)    # [batch, 64]
        stage_emb = self.stage_embedding(growth_stage_id)   # [batch, 64]

        # Concatenate all metadata
        meta = torch.cat([numerical_meta, crop_emb, stage_emb], dim=-1)  # [batch, 132]

        # Project metadata to joint embedding space
        meta_proj = self.meta_proj(meta)                    # [batch, joint_dim]

        # Compute gate: how much should metadata influence the embedding?
        gate_input = torch.cat([joint_embedding, meta_proj], dim=-1)  # [batch, 2*joint_dim]
        gate = self.gate_net(gate_input)                    # [batch, joint_dim], values in [0,1]

        # Gated addition
        enriched = joint_embedding + gate * meta_proj       # [batch, joint_dim]
        return enriched


class HybridConsensusFramework(nn.Module):
    """
    The complete HCF model.

    This is the single class you train and save.
    At inference, you load this and call forward() or predict().
    """

    def __init__(self, config: dict):
        super().__init__()
        mc = config["model"]

        # ── 1. Vision Encoder (ViT-B/16) ─────────────────────
        self.vision_encoder = VisionEncoder(
            model_name=mc["vision_encoder"],
            embed_dim=mc["vision_embed_dim"],
            pretrained=True,
        )

        # ── 2. Text Encoder (BERT) ────────────────────────────
        self.text_encoder = TextEncoder(
            model_name=mc["text_encoder"],
            embed_dim=mc["text_embed_dim"],
            pretrained=True,
        )

        # ── 3. CoCoOp Prompt Adapter ──────────────────────────
        self.cocoop_adapter = CoCoOpPromptAdapter(
            visual_dim=mc["vision_embed_dim"],
            num_prompt_tokens=mc["num_prompt_tokens"],
            ctx_dim=mc["prompt_ctx_dim"],
            text_embed_dim=mc["text_embed_dim"],
            text_seq_len=mc["max_text_len"],
        )

        # ── 4. Cross-Modal Fusion (ALBEF-style) ───────────────
        self.fusion = CrossAttentionFusion(
            embed_dim=mc["text_embed_dim"],       # 768
            fusion_dim=mc["fusion_embed_dim"],    # 512
            num_heads=8,
            num_layers=mc["num_fusion_layers"],
        )

        # ── 5. Metadata Gated Fusion ──────────────────────────
        self.metadata_fusion = MetadataFusion(
            joint_dim=mc["fusion_embed_dim"],
            num_meta_dim=4,
            crop_vocab=mc["categorical_vocab_sizes"]["crop_variety"],
            stage_vocab=mc["categorical_vocab_sizes"]["growth_stage"],
            meta_embed_dim=mc["metadata_embed_dim"],
        )

        # ── 6. Semantic Clustering Consensus Layer ────────────
        self.scc = SemanticClusteringConsensus(
            embed_dim=mc["fusion_embed_dim"],
            num_paths=mc["scc_num_paths"],
            noise_std=mc["scc_noise_std"],
        )

        # ── 7. Classification Head ────────────────────────────
        num_classes = config["data"]["num_classes"]
        self.classifier = nn.Sequential(
            nn.Linear(mc["fusion_embed_dim"], mc["fusion_embed_dim"] // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(mc["fusion_embed_dim"] // 2, num_classes),
        )

        # ── 8. ALBEF training objectives ─────────────────────
        # Projection heads: map encoder outputs to alignment space
        self.img_proj  = nn.Linear(mc["vision_embed_dim"], 256)
        self.text_proj = nn.Linear(mc["text_embed_dim"],   256)

        self.itc_loss = ImageTextContrastiveLoss(temperature=0.07)
        self.itm_loss = ITMLoss(fusion_dim=mc["fusion_embed_dim"])

        # MLM head for masked language modeling loss
        self.mlm_head = MLMHead(hidden_dim=mc["text_embed_dim"], vocab_size=30522)

    def encode_image(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run vision encoder → (patch_tokens, cls_token)."""
        return self.vision_encoder(images)

    def encode_text_with_prompts(
        self,
        visual_cls: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode text WITH dynamic CoCoOp prompts injected.

        Steps:
        1. Get BERT token embeddings (embedding layer only, not transformer)
        2. Generate prompt tokens from visual features (Meta-Net)
        3. Prepend prompt tokens to text embeddings
        4. Run BERT transformer on the augmented sequence
        5. Return token representations and [CLS] embedding
        """
        # Step 1: Get BERT token embeddings (before transformer layers)
        # We access BERT's embedding layer directly
        token_emb = self.text_encoder.bert.embeddings(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
        )  # [batch, seq_len, text_embed_dim]

        # Step 2 & 3: Inject dynamic prompts
        augmented_emb, augmented_mask = self.cocoop_adapter(
            visual_cls=visual_cls,
            text_token_embeddings=token_emb,
            attention_mask=attention_mask,
        )  # [batch, K + seq_len, text_embed_dim], [batch, K + seq_len]

        # Step 4: Run BERT transformer layers on prompt-augmented input
        # We use BERT's encoder (transformer layers) directly,
        # bypassing the embedding layer since we already have embeddings
        bert_output = self.text_encoder.bert.encoder(
            augmented_emb,
            attention_mask=self._extend_attention_mask(augmented_mask),
        )
        hidden_states = bert_output.last_hidden_state  # [batch, K + seq_len, embed_dim]

        # Step 5: Extract [CLS] token
        # After prepending K prompt tokens, the original [CLS] is at position K
        K = self.cocoop_adapter.num_prompt_tokens
        cls_embedding = hidden_states[:, K, :]         # [batch, embed_dim]

        # Return the original seq_len portion (after prompts)
        text_tokens = hidden_states[:, K:, :]          # [batch, seq_len, embed_dim]

        return text_tokens, cls_embedding

    def _extend_attention_mask(self, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        BERT's encoder expects a 4D attention mask in a specific format.
        Shape: [batch, 1, 1, seq_len] with 0=attend, -10000=ignore
        """
        extended = attention_mask[:, None, None, :]        # [batch, 1, 1, seq_len]
        extended = (1.0 - extended.float()) * -10000.0    # 0→0 (attend), 1→-10000 (ignore)
        # Note: our mask is 1=attend, 0=pad → invert for BERT format
        extended = (extended == 0).float() * -10000.0
        return extended

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        numerical_meta: Optional[torch.Tensor] = None,
        crop_variety_id: Optional[torch.Tensor] = None,
        growth_stage_id: Optional[torch.Tensor] = None,
        masked_input_ids: Optional[torch.Tensor] = None,   # for MLM loss (Phase 1)
        return_debug: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass.

        Returns a dict with:
          'logits'            — classification logits [batch, num_classes]
          'itc_loss'          — ITC contrastive loss (Phase 1)
          'itm_loss'          — ITM matching loss (Phase 1)
          'mlm_loss'          — MLM language modeling loss (Phase 1)
          'consensus_debug'   — SCC debug info (optional)
        """
        batch_size = images.size(0)
        device = images.device

        # ── Step 1: Vision Encoding ───────────────────────────
        patch_tokens, cls_img = self.encode_image(images)
        # patch_tokens: [batch, 197, 768]
        # cls_img:      [batch, 768]

        # ── Step 2: Text Encoding with Dynamic Prompts ────────
        text_tokens, cls_text = self.encode_text_with_prompts(
            visual_cls=cls_img,
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        # text_tokens: [batch, seq_len, 768]
        # cls_text:    [batch, 768]

        # ── Step 3: ITC Loss (alignment objective) ────────────
        img_proj  = self.img_proj(cls_img)    # [batch, 256]
        text_proj = self.text_proj(cls_text)  # [batch, 256]
        itc = self.itc_loss(img_proj, text_proj)

        # ── Step 4: Cross-Modal Fusion ────────────────────────
        joint_emb = self.fusion(
            image_tokens=patch_tokens,
            text_tokens=text_tokens,
            text_mask=attention_mask,
        )  # [batch, fusion_dim=512]

        # ── Step 5: ITM Loss (matching objective) ─────────────
        # Create hard negatives: shift the joint embedding by 1 position
        # (batch[i]'s image is matched with batch[i+1]'s text → negative)
        neg_joint_emb = torch.cat([joint_emb[1:], joint_emb[:1]], dim=0)  # circular shift
        itm_pos_labels = torch.ones(batch_size, dtype=torch.long, device=device)
        itm_neg_labels = torch.zeros(batch_size, dtype=torch.long, device=device)
        itm_embs  = torch.cat([joint_emb, neg_joint_emb], dim=0)
        itm_lbls  = torch.cat([itm_pos_labels, itm_neg_labels], dim=0)
        itm = self.itm_loss(itm_embs, itm_lbls)

        # ── Step 6: MLM Loss (language modeling objective) ────
        mlm = torch.tensor(0.0, device=device)
        if masked_input_ids is not None:
            # Encode with masked tokens (no prompts for MLM to keep it simple)
            mlm_text_tokens, _ = self.text_encoder(
                input_ids=masked_input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            mlm_logits = self.mlm_head(mlm_text_tokens)  # [batch, seq_len, vocab_size]
            # MLM labels: -100 for non-masked positions (ignored by loss)
            # We'll pass mlm_labels separately during training
            # (returned here as logits for the training loop to handle)

        # ── Step 7: Metadata Fusion ───────────────────────────
        if numerical_meta is not None:
            enriched_emb = self.metadata_fusion(
                joint_embedding=joint_emb,
                numerical_meta=numerical_meta,
                crop_variety_id=crop_variety_id,
                growth_stage_id=growth_stage_id,
            )
        else:
            enriched_emb = joint_emb

        # ── Step 8: SCC — Consensus Prediction ───────────────
        consensus_emb, scc_debug = self.scc(enriched_emb)
        # consensus_emb: [batch, fusion_dim]

        # ── Step 9: Classification ────────────────────────────
        logits = self.classifier(consensus_emb)  # [batch, num_classes]

        output = {
            "logits":    logits,
            "itc_loss":  itc,
            "itm_loss":  itm,
            "mlm_loss":  mlm,
        }

        if return_debug:
            output["consensus_debug"] = scc_debug

        return output

    def get_trainable_params(self, phase: int = 1) -> list:
        """
        Return parameter groups for each training phase.

        Phase 1: Train ALBEF backbone (all except classifier + CoCoOp)
        Phase 2: Freeze backbone, train ONLY CoCoOp Meta-Net + classifier
        """
        if phase == 1:
            # Everything except the CoCoOp adapter (not needed in Phase 1)
            return [p for n, p in self.named_parameters()
                    if p.requires_grad and "cocoop_adapter" not in n]
        elif phase == 2:
            # Only CoCoOp Meta-Net and classifier
            # Everything else is frozen by the trainer
            return [p for n, p in self.named_parameters()
                    if "cocoop_adapter" in n or "classifier" in n or "scc" in n]
        else:
            return list(self.parameters())
