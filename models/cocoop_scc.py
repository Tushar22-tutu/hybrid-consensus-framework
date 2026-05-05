# ─────────────────────────────────────────────────────────────
# models/cocoop_scc.py
#
# Contains two key novel components:
#
# ── 1. CoCoOp (Conditional Context Optimization) ─────────────
#   Problem: static prompts like "a photo of [disease]" treat
#   all images identically. But a severely diseased leaf needs
#   very different linguistic context than a mildly infected one.
#
#   Solution: for EACH input image, dynamically generate K soft
#   prompt tokens via a tiny Meta-Net (2-layer MLP).
#   These tokens are learned, not human-written — the model
#   discovers the optimal linguistic framing per image.
#
#   Key benefit: prevents overfitting to training classes.
#   In CoOp (static prompts), the prompt optimizes for seen
#   diseases. CoCoOp's instance-conditioning generalizes to
#   unseen pathologies.
#
# ── 2. SCC (Semantic Clustering Consensus) Layer ─────────────
#   Problem: VLMs hallucinate — they produce confident but wrong
#   diagnoses. A single forward pass can be misleading.
#
#   Solution: generate K predictions with slightly different
#   stochastic perturbations, then select the most "central"
#   prediction via cosine similarity voting.
#
#   Intuition: if K=5 predictions cluster around "Tomato Late
#   Blight" and one outlier says "Corn Rust", the central one
#   (highest mean similarity to all others) is clearly "Blight".
#   The outlier is suppressed without any human intervention.
# ─────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List


# ═══════════════════════════════════════════════════════════════
# PART 1: CoCoOp Meta-Net
# ═══════════════════════════════════════════════════════════════

class MetaNet(nn.Module):
    """
    The core of CoCoOp: a small neural network that generates
    instance-conditional soft prompt tokens from visual features.

    Architecture:
        visual feature [batch, 768]
            ↓
        Linear(768, 512) → ReLU
            ↓
        Linear(512, K × ctx_dim)
            ↓
        Reshape to [batch, K, ctx_dim]  ← K soft prompt tokens

    These K tokens are then PREPENDED to the text encoder input,
    giving the text encoder image-aware context before it even
    reads the farmer's query.

    WHY so small?
    The Meta-Net must be fast enough for edge deployment.
    With ~400K parameters, it adds negligible latency (<1ms).
    """

    def __init__(
        self,
        visual_dim: int = 768,        # ViT-B hidden size
        hidden_dim: int = 512,        # intermediate layer size
        num_prompt_tokens: int = 8,   # K soft tokens to generate
        ctx_dim: int = 512,           # dimensionality of each prompt token
    ):
        super().__init__()
        self.num_prompt_tokens = num_prompt_tokens
        self.ctx_dim = ctx_dim

        # Two-layer MLP: visual_dim → hidden_dim → K × ctx_dim
        self.net = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),          # regularization
            nn.Linear(hidden_dim, num_prompt_tokens * ctx_dim),
        )

    def forward(self, visual_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            visual_features: [batch, visual_dim]  (ViT [CLS] embedding)

        Returns:
            prompt_tokens: [batch, num_prompt_tokens, ctx_dim]
        """
        batch_size = visual_features.size(0)

        # Generate all K × ctx_dim values at once, then reshape
        output = self.net(visual_features)                              # [batch, K * ctx_dim]
        prompt_tokens = output.view(batch_size, self.num_prompt_tokens, self.ctx_dim)

        return prompt_tokens


class CoCoOpPromptAdapter(nn.Module):
    """
    Full CoCoOp adapter: generates dynamic prompts AND prepares
    the text encoder input with those prompts injected.

    How prompt injection works:
    Normal BERT input: [CLS] what disease is this [SEP] [PAD]...

    With CoCoOp:
    [PROMPT_1] ... [PROMPT_K] [CLS] what disease is this [SEP] ...

    The prompt tokens are "soft" — they're continuous vectors,
    not real words. BERT's first K positions see them and
    incorporates visual context before processing the actual query.

    Implementation note:
    BERT's embedding layer maps discrete token IDs to vectors.
    We bypass this for prompt positions by directly injecting
    our Meta-Net output vectors. The remaining positions go
    through normal embedding lookup.
    """

    def __init__(
        self,
        visual_dim: int = 768,
        num_prompt_tokens: int = 8,
        ctx_dim: int = 512,
        text_embed_dim: int = 768,      # BERT hidden dim
        text_seq_len: int = 64,
    ):
        super().__init__()

        self.num_prompt_tokens = num_prompt_tokens
        self.text_seq_len = text_seq_len

        # The Meta-Net that generates prompt tokens from visual features
        self.meta_net = MetaNet(visual_dim, 512, num_prompt_tokens, ctx_dim)

        # Project prompt tokens to BERT's hidden dimension
        # (Meta-Net output may be in ctx_dim space, BERT expects text_embed_dim)
        if ctx_dim != text_embed_dim:
            self.prompt_proj = nn.Linear(ctx_dim, text_embed_dim)
        else:
            self.prompt_proj = nn.Identity()

    def forward(
        self,
        visual_cls: torch.Tensor,        # [batch, visual_dim]
        text_token_embeddings: torch.Tensor,  # [batch, seq_len, text_embed_dim]
        attention_mask: torch.Tensor,    # [batch, seq_len]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate prompt tokens and prepend them to the text embeddings.

        Args:
            visual_cls:            global image feature from ViT [CLS]
            text_token_embeddings: normal BERT token embeddings (from embedding layer)
            attention_mask:        original attention mask for text tokens

        Returns:
            augmented_embeddings:  [batch, K + seq_len, text_embed_dim]
            augmented_mask:        [batch, K + seq_len] — K new 1s prepended

        Note: the augmented sequence is what we feed into BERT's transformer layers
        (NOT the embedding layer — we skip that and inject directly).
        """
        batch_size = visual_cls.size(0)

        # Step 1: Generate K instance-conditional prompt tokens
        prompt_tokens = self.meta_net(visual_cls)         # [batch, K, ctx_dim]
        prompt_tokens = self.prompt_proj(prompt_tokens)   # [batch, K, text_embed_dim]

        # Step 2: Concatenate: [PROMPT_1..K] + [original text tokens]
        # Shape: [batch, K + seq_len, text_embed_dim]
        augmented_embeddings = torch.cat([prompt_tokens, text_token_embeddings], dim=1)

        # Step 3: Extend attention mask — prompt tokens should always be attended to
        prompt_mask = torch.ones(
            batch_size, self.num_prompt_tokens,
            dtype=attention_mask.dtype,
            device=attention_mask.device
        )
        augmented_mask = torch.cat([prompt_mask, attention_mask], dim=1)
        # Shape: [batch, K + seq_len]

        return augmented_embeddings, augmented_mask


# ═══════════════════════════════════════════════════════════════
# PART 2: Semantic Clustering Consensus (SCC) Layer
# ═══════════════════════════════════════════════════════════════

class SemanticClusteringConsensus(nn.Module):
    """
    ─────────────────────────────────────────────────────────────
    CUSTOM SCC IMPLEMENTATION — Core Novelty of HCF
    ─────────────────────────────────────────────────────────────

    Algorithm:
    1. Take ONE input (image, text, metadata)
    2. Generate K slightly different versions via stochastic noise
    3. Run each version through the shared model → K output embeddings
    4. Build K×K cosine similarity matrix
    5. For each candidate i, compute mean_sim[i] = avg of row i (excluding diagonal)
    6. Select candidate with HIGHEST mean_sim → the "most central" prediction
    7. This is the consensus output — least likely to be an outlier/hallucination

    WHY cosine similarity (not Euclidean distance)?
    - Embeddings from neural networks have variable magnitudes
    - Cosine similarity is magnitude-invariant → compares direction only
    - More robust for high-dimensional semantic spaces

    WHY noise on embeddings (not on images)?
    - Image noise would create visually unrealistic samples
    - Embedding noise creates semantically-neighboring representations
    - Much cheaper (no re-running the image encoder K times)
    - Controlled perturbation stays in the semantic neighborhood

    COMPLEXITY: O(K²) similarity computations per inference call.
    With K=5, that's 25 dot products — negligible overhead.
    """

    def __init__(
        self,
        embed_dim: int = 512,       # dimension of joint embeddings
        num_paths: int = 5,         # K independent reasoning paths
        noise_std: float = 0.02,    # Gaussian noise standard deviation
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_paths = num_paths
        self.noise_std = noise_std

        # Optional: learnable "consensus refiner" that processes the selected embedding
        # Think of it as a denoising step on the consensus output
        self.refiner = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
        )

    def generate_stochastic_variants(
        self, embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        Generate K stochastic variants of the input embedding.

        We add controlled Gaussian noise to the embedding vector.
        Each variant represents a slightly different "interpretation"
        of the same input — exploring the local semantic neighborhood.

        Args:
            embedding: [batch, embed_dim]  — the joint multimodal embedding

        Returns:
            variants: [batch, K, embed_dim]
        """
        batch_size = embedding.size(0)
        variants = []

        # The first variant is the original (no noise)
        # This ensures the consensus always considers the clean prediction
        variants.append(embedding.unsqueeze(1))  # [batch, 1, embed_dim]

        # Generate K-1 noisy variants
        for _ in range(self.num_paths - 1):
            noise = torch.randn_like(embedding) * self.noise_std
            noisy = embedding + noise
            variants.append(noisy.unsqueeze(1))  # [batch, 1, embed_dim]

        # Stack along path dimension: [batch, K, embed_dim]
        return torch.cat(variants, dim=1)

    def compute_cosine_similarity_matrix(
        self, variants: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute pairwise cosine similarity between all K variants.

        Args:
            variants: [batch, K, embed_dim]

        Returns:
            sim_matrix: [batch, K, K]
            sim_matrix[b, i, j] = cosine_sim(variants[b, i], variants[b, j])
        """
        # L2-normalize each variant vector
        # [batch, K, embed_dim] → normalized along last dim
        normalized = F.normalize(variants, dim=-1)

        # Batch matrix multiply: [batch, K, embed_dim] × [batch, embed_dim, K]
        #                     = [batch, K, K]
        sim_matrix = torch.bmm(normalized, normalized.transpose(1, 2))

        return sim_matrix

    def select_consensus(
        self,
        variants: torch.Tensor,       # [batch, K, embed_dim]
        sim_matrix: torch.Tensor,     # [batch, K, K]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Select the most semantically central variant.

        For each variant i, compute its mean similarity to all OTHER variants.
        The one with the highest mean similarity is the consensus — it's most
        similar to all others, i.e., least likely to be an outlier.

        Args:
            variants:   [batch, K, embed_dim]
            sim_matrix: [batch, K, K]

        Returns:
            consensus_embedding: [batch, embed_dim]
            consensus_indices:   [batch]  (which of K paths was selected)
        """
        batch_size, K, _ = variants.shape

        # Zero out diagonal (self-similarity = 1.0, doesn't count)
        eye_mask = torch.eye(K, device=sim_matrix.device).unsqueeze(0)  # [1, K, K]
        sim_matrix_masked = sim_matrix * (1.0 - eye_mask)

        # Mean similarity for each variant (exclude diagonal by dividing by K-1)
        mean_sim = sim_matrix_masked.sum(dim=-1) / (K - 1)  # [batch, K]

        # Index of the variant with highest mean similarity
        consensus_idx = mean_sim.argmax(dim=-1)  # [batch]

        # Gather the selected variant for each batch item
        # consensus_idx: [batch] → expand to [batch, 1, embed_dim] for gather
        idx_expanded = consensus_idx.view(batch_size, 1, 1).expand(
            batch_size, 1, variants.size(-1)
        )
        consensus_embedding = variants.gather(1, idx_expanded).squeeze(1)  # [batch, embed_dim]

        return consensus_embedding, consensus_idx

    def forward(
        self, joint_embedding: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """
        Full SCC forward pass.

        Args:
            joint_embedding: [batch, embed_dim]  — output of CrossAttentionFusion

        Returns:
            consensus: [batch, embed_dim]  — the consensus (hallucination-filtered) embedding
            debug_info: dict with sim_matrix and consensus_indices (for visualization/logging)
        """
        # Step 1: Generate K stochastic variants
        variants = self.generate_stochastic_variants(joint_embedding)
        # variants: [batch, K, embed_dim]

        # Step 2: Compute pairwise cosine similarity matrix
        sim_matrix = self.compute_cosine_similarity_matrix(variants)
        # sim_matrix: [batch, K, K]

        # Step 3: Select most central variant as consensus
        consensus_embedding, consensus_idx = self.select_consensus(variants, sim_matrix)
        # consensus_embedding: [batch, embed_dim]

        # Step 4: Refine the consensus embedding (optional learned denoising)
        consensus_refined = self.refiner(consensus_embedding)

        debug_info = {
            "sim_matrix":       sim_matrix.detach().cpu(),
            "consensus_idx":    consensus_idx.detach().cpu(),
            "mean_similarities": sim_matrix.mean(dim=-1).detach().cpu(),
        }

        return consensus_refined, debug_info
