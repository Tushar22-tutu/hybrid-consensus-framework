#!/usr/bin/env python3
"""
test_pipeline_offline.py
Smoke test that bypasses HuggingFace network calls
by building all components from config/random weights directly.
"""

import sys, types
import torch
import torch.nn as nn

print("=" * 60)
print("HCF Pipeline Smoke Test  (offline / no-download mode)")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# STEP 0: Stub out HuggingFace network calls
# We replace AutoTokenizer / AutoModel / timm with lightweight
# stubs so the test runs without any internet access.
# ─────────────────────────────────────────────────────────────

VOCAB_SIZE = 30522
TEXT_DIM   = 768
IMG_DIM    = 768
SEQ_LEN    = 64
NUM_PATCHES = 197  # 196 patches + 1 CLS

class FakeTokenizerOutput(dict):
    pass

class FakeTokenizer:
    cls_token_id  = 101
    sep_token_id  = 102
    pad_token_id  = 0
    mask_token_id = 103

    def __call__(self, text, max_length=64, padding=None,
                 truncation=None, return_tensors=None,
                 return_token_type_ids=True):
        batch = 1 if isinstance(text, str) else len(text)
        out = FakeTokenizerOutput({
            "input_ids":      torch.zeros(batch, max_length, dtype=torch.long),
            "attention_mask": torch.ones(batch, max_length, dtype=torch.long),
            "token_type_ids": torch.zeros(batch, max_length, dtype=torch.long),
        })
        return out

    def batch_decode(self, ids, skip_special_tokens=True):
        return ["fake decoded text"] * len(ids)

    @classmethod
    def from_pretrained(cls, *a, **kw):
        return cls()

class FakeBertOutput:
    def __init__(self, b, s, dim=TEXT_DIM):
        self.last_hidden_state = torch.randn(b, s, dim)

class FakeBertEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.ModuleList([nn.Identity() for _ in range(12)])

    def __call__(self, hidden_states, attention_mask=None, **kw):
        class O: pass
        o = O()
        o.last_hidden_state = hidden_states + 0.01 * torch.randn_like(hidden_states)
        return o

class FakeBertEmbeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(1, TEXT_DIM, bias=False)
    def forward(self, input_ids=None, token_type_ids=None):
        b, s = input_ids.shape
        return torch.randn(b, s, TEXT_DIM)

class FakeBertModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = FakeBertEmbeddings()
        self.encoder    = FakeBertEncoder()

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        b, s = input_ids.shape
        return FakeBertOutput(b, s)

class FakeAutoModel:
    @staticmethod
    def from_pretrained(*a, **kw): return FakeBertModel()
    @staticmethod
    def from_config(*a, **kw):     return FakeBertModel()

class FakeAutoConfig:
    @staticmethod
    def from_pretrained(*a, **kw): return object()

class FakeAutoTokenizer:
    @staticmethod
    def from_pretrained(*a, **kw): return FakeTokenizer()

# Patch transformers
import transformers
transformers.AutoTokenizer  = FakeAutoTokenizer
transformers.AutoModel      = FakeAutoModel
transformers.AutoConfig     = FakeAutoConfig

# Patch timm
class FakeViT(nn.Module):
    def __init__(self, *a, **kw):
        super().__init__()
        self.patch_embed = nn.Identity()
        self.blocks      = nn.ModuleList([nn.Identity() for _ in range(12)])
        self.head        = nn.Linear(IMG_DIM, 1000)
    def forward_features(self, x):
        b = x.size(0)
        return torch.randn(b, NUM_PATCHES, IMG_DIM)

class FakeTimm:
    @staticmethod
    def create_model(*a, **kw): return FakeViT()

sys.modules["timm"] = FakeTimm()

# ─────────────────────────────────────────────────────────────
# STEP 1: Config
# ─────────────────────────────────────────────────────────────
print("\n[1/7] Config loading...")
from utils.config_loader import load_config
config = load_config("configs/config.yaml")
assert "model" in config and "data" in config
print("  ✓ Config OK")

# ─────────────────────────────────────────────────────────────
# STEP 2: Preprocessors
# ─────────────────────────────────────────────────────────────
print("\n[2/7] Preprocessors...")
from data.image_preprocessing import get_train_transforms, get_val_transforms
from data.text_preprocessing  import TextPreprocessor, MetadataPreprocessor

train_tf = get_train_transforms(224)
val_tf   = get_val_transforms(224)

text_pp = TextPreprocessor("bert-base-uncased", 64)
meta_pp = MetadataPreprocessor()

enc  = text_pp.encode("What disease is on this leaf?")
meta = meta_pp.process({"temperature": 32.0, "humidity": 75.0}, "tomato", "flowering")

assert enc["input_ids"].shape      == (1, 64)
assert enc["attention_mask"].shape == (1, 64)
assert meta["numerical"].shape     == (4,)
print("  ✓ TextPreprocessor  OK  — input_ids:", enc["input_ids"].shape)
print("  ✓ MetadataPreprocessor OK — numerical:", meta["numerical"].shape)

# MLM masking
masked_ids, mlm_labels = text_pp.mask_tokens_for_mlm(enc["input_ids"].squeeze(0))
assert masked_ids.shape == (64,)
n_masked = (mlm_labels != -100).sum().item()
print(f"  ✓ MLM masking OK — {n_masked} tokens masked out of 64")

# ─────────────────────────────────────────────────────────────
# STEP 3: Dummy Dataset
# ─────────────────────────────────────────────────────────────
print("\n[3/7] Dummy Dataset + DataLoader...")
from data.dataset import DummyDataset
from torch.utils.data import DataLoader

ds = DummyDataset(num_samples=16, num_classes=38)
dl = DataLoader(ds, batch_size=4, shuffle=False)
batch = next(iter(dl))

assert batch["image"].shape          == (4, 3, 224, 224)
assert batch["input_ids"].shape      == (4, 64)
assert batch["attention_mask"].shape == (4, 64)
assert batch["numerical_meta"].shape == (4, 4)
assert batch["crop_variety_id"].shape == (4,)
assert batch["label"].shape           == (4,)
print(f"  ✓ Dataset: {len(ds)} samples")
print(f"  ✓ Batch keys: {list(batch.keys())}")
print(f"  ✓ image: {batch['image'].shape}  |  label: {batch['label'].shape}")

# ─────────────────────────────────────────────────────────────
# STEP 4: Individual Model Components
# ─────────────────────────────────────────────────────────────
print("\n[4/7] Individual model components...")

# 4a. Vision Encoder
from models.encoders import VisionEncoder, TextEncoder, MLMHead

vis_enc = VisionEncoder("vit_base_patch16_224", 768)
patches, cls_img = vis_enc(batch["image"])
assert patches.shape == (4, NUM_PATCHES, IMG_DIM)
assert cls_img.shape == (4, IMG_DIM)
print(f"  ✓ VisionEncoder: patches={patches.shape}  cls={cls_img.shape}")

# 4b. Text Encoder
txt_enc = TextEncoder("bert-base-uncased", 768)
tokens, cls_txt = txt_enc(batch["input_ids"], batch["attention_mask"], batch["token_type_ids"])
assert tokens.shape  == (4, SEQ_LEN, TEXT_DIM)
assert cls_txt.shape == (4, TEXT_DIM)
print(f"  ✓ TextEncoder:   tokens={tokens.shape}  cls={cls_txt.shape}")

# 4c. MLM Head
mlm_head = MLMHead(hidden_dim=768, vocab_size=VOCAB_SIZE)
mlm_logits = mlm_head(tokens)
assert mlm_logits.shape == (4, SEQ_LEN, VOCAB_SIZE)
print(f"  ✓ MLMHead:       logits={mlm_logits.shape}")

# 4d. CoCoOp Meta-Net
from models.cocoop_scc import MetaNet, CoCoOpPromptAdapter

meta_net = MetaNet(visual_dim=768, hidden_dim=512, num_prompt_tokens=8, ctx_dim=512)
prompts  = meta_net(cls_img)
assert prompts.shape == (4, 8, 512)
print(f"  ✓ MetaNet:       prompts={prompts.shape}")

# 4e. CoCoOp Adapter
adapter = CoCoOpPromptAdapter(visual_dim=768, num_prompt_tokens=8, ctx_dim=512,
                               text_embed_dim=768, text_seq_len=64)
aug_emb, aug_mask = adapter(cls_img, tokens, batch["attention_mask"])
assert aug_emb.shape  == (4, 8 + SEQ_LEN, 768)
assert aug_mask.shape == (4, 8 + SEQ_LEN)
print(f"  ✓ CoCoOpAdapter: aug_emb={aug_emb.shape}  aug_mask={aug_mask.shape}")

# 4f. ITC Loss
from models.albef_alignment import ImageTextContrastiveLoss, CrossAttentionFusion, ITMLoss

itc_loss_fn = ImageTextContrastiveLoss(temperature=0.07)
img_proj    = nn.Linear(768, 256)(cls_img)
txt_proj    = nn.Linear(768, 256)(cls_txt)
itc_loss    = itc_loss_fn(img_proj, txt_proj)
assert itc_loss.ndim == 0          # scalar
print(f"  ✓ ITC Loss:      {itc_loss.item():.4f}")

# 4g. Cross-Attention Fusion
fusion = CrossAttentionFusion(embed_dim=768, fusion_dim=512, num_heads=8, num_layers=2)
joint  = fusion(patches, tokens, batch["attention_mask"])
assert joint.shape == (4, 512)
print(f"  ✓ CrossAttFusion: joint={joint.shape}")

# 4h. ITM Loss
itm_loss_fn = ITMLoss(fusion_dim=512)
itm_labels  = torch.ones(4, dtype=torch.long)
itm_loss    = itm_loss_fn(joint, itm_labels)
assert itm_loss.ndim == 0
print(f"  ✓ ITM Loss:      {itm_loss.item():.4f}")

# ─────────────────────────────────────────────────────────────
# STEP 5: SCC Layer — Deep Test
# ─────────────────────────────────────────────────────────────
print("\n[5/7] SCC Layer — full validation...")
from models.cocoop_scc import SemanticClusteringConsensus

scc = SemanticClusteringConsensus(embed_dim=512, num_paths=5, noise_std=0.02)
dummy_emb = torch.randn(4, 512)

# 5a. Variant generation
variants = scc.generate_stochastic_variants(dummy_emb)
assert variants.shape == (4, 5, 512)
# First variant should be identical to input (no noise)
assert torch.allclose(variants[:, 0, :], dummy_emb, atol=1e-5)
print(f"  ✓ Variants generated:   {variants.shape}")
print(f"  ✓ Path-0 = original:    {torch.allclose(variants[:, 0, :], dummy_emb, atol=1e-5)}")

# 5b. Cosine similarity matrix
sim_mat = scc.compute_cosine_similarity_matrix(variants)
assert sim_mat.shape == (4, 5, 5)
# Diagonal must be 1.0 (every vector is perfectly similar to itself)
diag = sim_mat[:, range(5), range(5)]
assert (diag > 0.999).all(), f"Diagonal not ~1.0: {diag}"
# All values in [-1, 1]
assert sim_mat.min().item() >= -1.01
assert sim_mat.max().item() <=  1.01
print(f"  ✓ Sim matrix shape:     {sim_mat.shape}")
print(f"  ✓ Diagonal ≈ 1.0:       {diag.mean():.6f}")
print(f"  ✓ Value range:          [{sim_mat.min():.4f}, {sim_mat.max():.4f}]")

# 5c. Consensus selection
consensus_emb, consensus_idx = scc.select_consensus(variants, sim_mat)
assert consensus_emb.shape == (4, 512)
assert consensus_idx.shape == (4,)
assert (consensus_idx >= 0).all() and (consensus_idx < 5).all()
print(f"  ✓ Consensus selected:   {consensus_emb.shape}")
print(f"  ✓ Consensus path idxs:  {consensus_idx.tolist()}")

# 5d. Full SCC forward
consensus_out, debug_info = scc(dummy_emb)
assert consensus_out.shape == (4, 512)
assert "sim_matrix" in debug_info
assert "consensus_idx" in debug_info
assert "mean_similarities" in debug_info
print(f"  ✓ Full SCC forward:     {consensus_out.shape}")

# 5e. Verify consensus IS the most central path
mean_sims = debug_info["mean_similarities"]  # [4, 5]
for b in range(4):
    selected = debug_info["consensus_idx"][b].item()
    best     = mean_sims[b].argmax().item()
    assert selected == best, f"Batch {b}: selected {selected} != best {best}"
print(f"  ✓ Consensus = argmax(mean_sim): verified for all 4 batch items")

# ─────────────────────────────────────────────────────────────
# STEP 6: Full HCF Model Forward Pass
# ─────────────────────────────────────────────────────────────
print("\n[6/7] Full HCF Model forward pass...")
from models.hcf_model import HybridConsensusFramework

model = HybridConsensusFramework(config)
model.eval()

with torch.no_grad():
    outputs = model(
        images=batch["image"],
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        token_type_ids=batch["token_type_ids"],
        numerical_meta=batch["numerical_meta"],
        crop_variety_id=batch["crop_variety_id"],
        growth_stage_id=batch["growth_stage_id"],
        masked_input_ids=batch["masked_input_ids"],
        return_debug=True,
    )

assert outputs["logits"].shape == (4, 38), \
    f"Logits shape mismatch: got {outputs['logits'].shape}"
assert "itc_loss" in outputs
assert "itm_loss" in outputs
assert "consensus_debug" in outputs

print(f"  ✓ Logits:           {outputs['logits'].shape}")
print(f"  ✓ ITC loss:         {outputs['itc_loss'].item():.4f}")
print(f"  ✓ ITM loss:         {outputs['itm_loss'].item():.4f}")
print(f"  ✓ SCC paths chosen: {outputs['consensus_debug']['consensus_idx'].tolist()}")

# Verify predictions are valid probability distributions after softmax
import torch.nn.functional as F
probs = F.softmax(outputs["logits"], dim=-1)
assert (probs >= 0).all() and (probs <= 1).all()
assert torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-4)
print(f"  ✓ Softmax probs sum to 1: {probs.sum(dim=-1).tolist()}")

# ─────────────────────────────────────────────────────────────
# STEP 7: Advisory Generator
# ─────────────────────────────────────────────────────────────
print("\n[7/7] Advisory generator (all 4 languages)...")
from inference.advisory_generator import AdvisoryGenerator

adv_gen  = AdvisoryGenerator(config, use_model=False)
diseases = ["Tomato___Late_blight", "Potato___Late_blight", "Apple___healthy"]

for disease in diseases:
    for lang in ["en", "hi", "ta", "mr"]:
        text = adv_gen.generate(disease, confidence=0.87, language=lang)
        assert len(text) > 5
    print(f"  ✓ {disease:<35} → 4 languages OK")

# Low-confidence warning check
text_low = adv_gen.generate("Tomato___Late_blight", confidence=0.30, language="en")
assert "Low confidence" in text_low or "⚠" in text_low
print("  ✓ Low-confidence warning injected correctly")

# ─────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("ALL 7 TESTS PASSED ✓")
print("=" * 60)

total     = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen    = total - trainable

print("\nModel statistics:")
print(f"  Total parameters:     {total:>12,}")
print(f"  Trainable parameters: {trainable:>12,}  ({100*trainable/total:.1f}%)")
print(f"  Frozen parameters:    {frozen:>12,}  ({100*frozen/total:.1f}%)")

# Component breakdown
components = {
    "VisionEncoder (ViT-B/16)": model.vision_encoder,
    "TextEncoder (BERT)":       model.text_encoder,
    "CoCoOp Meta-Net":          model.cocoop_adapter,
    "CrossAttn Fusion":         model.fusion,
    "Metadata Fusion":          model.metadata_fusion,
    "SCC Layer":                model.scc,
    "Classifier Head":          model.classifier,
}
print("\nPer-component parameter counts:")
for name, module in components.items():
    n = sum(p.numel() for p in module.parameters())
    print(f"  {name:<30} {n:>10,}")

print("\nReady to train:")
print("  python train.py")
print("\nReady to infer (after training):")
print("  python predict.py --image leaf.jpg --lang hi")
