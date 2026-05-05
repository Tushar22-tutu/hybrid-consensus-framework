#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────
# test_pipeline.py
#
# Smoke test: verifies the entire pipeline (data → model → inference)
# works correctly WITHOUT needing a GPU or real images.
# Run this before training to catch import/shape errors early.
#
# Usage:
#   python test_pipeline.py
# ─────────────────────────────────────────────────────────────

import sys
import torch

print("=" * 60)
print("HCF Pipeline Smoke Test")
print("=" * 60)

# ── Test 1: Config loading ────────────────────────────────────
print("\n[1/6] Config loading...")
from utils.config_loader import load_config
config = load_config("configs/config.yaml")
assert "model" in config and "data" in config
print("  ✓ Config loaded")

# ── Test 2: Data preprocessors ───────────────────────────────
print("\n[2/6] Data preprocessors...")
from data.image_preprocessing import get_train_transforms, get_val_transforms
from data.text_preprocessing import TextPreprocessor, MetadataPreprocessor

transform = get_train_transforms(224)
text_pp   = TextPreprocessor("bert-base-uncased", max_length=64)
meta_pp   = MetadataPreprocessor()

# Fake image tensor
dummy_img = torch.randn(3, 224, 224)
assert dummy_img.shape == (3, 224, 224)

# Text encoding
enc = text_pp.encode("What disease is on this leaf?")
assert enc["input_ids"].shape == (1, 64)
assert enc["attention_mask"].shape == (1, 64)

# Metadata
meta = meta_pp.process({"temperature": 32.0, "humidity": 75.0}, "tomato", "flowering")
assert meta["numerical"].shape == (4,)
print("  ✓ All preprocessors OK")

# ── Test 3: Dummy Dataset ─────────────────────────────────────
print("\n[3/6] Dummy dataset + DataLoader...")
from data.dataset import DummyDataset
from torch.utils.data import DataLoader

ds = DummyDataset(num_samples=8, num_classes=38)
dl = DataLoader(ds, batch_size=4, shuffle=False)
batch = next(iter(dl))

assert batch["image"].shape          == (4, 3, 224, 224)
assert batch["input_ids"].shape      == (4, 64)
assert batch["numerical_meta"].shape == (4, 4)
assert batch["label"].shape          == (4,)
print(f"  ✓ Dataset: {len(ds)} samples, Batch shapes verified")

# ── Test 4: Model forward pass ────────────────────────────────
print("\n[4/6] Model forward pass...")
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

assert outputs["logits"].shape == (4, 38), f"Expected (4, 38), got {outputs['logits'].shape}"
assert "itc_loss" in outputs
assert "itm_loss" in outputs
assert "consensus_debug" in outputs

print(f"  ✓ Logits shape: {outputs['logits'].shape}")
print(f"  ✓ ITC loss: {outputs['itc_loss'].item():.4f}")
print(f"  ✓ ITM loss: {outputs['itm_loss'].item():.4f}")
print(f"  ✓ SCC selected path: {outputs['consensus_debug']['consensus_idx']}")

# ── Test 5: SCC Layer standalone ─────────────────────────────
print("\n[5/6] SCC Layer standalone test...")
from models.cocoop_scc import SemanticClusteringConsensus

scc = SemanticClusteringConsensus(embed_dim=512, num_paths=5, noise_std=0.02)
dummy_emb = torch.randn(4, 512)

consensus, debug = scc(dummy_emb)
assert consensus.shape == (4, 512)
assert debug["sim_matrix"].shape == (4, 5, 5)

# Verify diagonal of similarity matrix ≈ 1.0 (self-similarity)
diag_vals = debug["sim_matrix"][:, range(5), range(5)]
assert (diag_vals > 0.95).all(), "Diagonal should be ~1.0 (self-similarity)"
print(f"  ✓ SCC consensus shape: {consensus.shape}")
print(f"  ✓ Sim matrix shape: {debug['sim_matrix'].shape}")
print(f"  ✓ Diagonal ≈ 1.0: {diag_vals.mean():.4f}")

# ── Test 6: Advisory Generator ────────────────────────────────
print("\n[6/6] Advisory generator...")
from inference.advisory_generator import AdvisoryGenerator

adv_gen = AdvisoryGenerator(config, use_model=False)
advisory_en = adv_gen.generate("Tomato___Late_blight", confidence=0.87, language="en")
advisory_hi = adv_gen.generate("Tomato___Late_blight", confidence=0.87, language="hi")

assert len(advisory_en) > 10
assert len(advisory_hi) > 10
print(f"  ✓ English advisory: {advisory_en[:60]}...")
print(f"  ✓ Hindi advisory:   {advisory_hi[:60]}...")

# ── Summary ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("ALL TESTS PASSED ✓")
print("=" * 60)
print("\nModel parameter counts:")
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Total:     {total:,}")
print(f"  Trainable: {trainable:,}")
print(f"  Frozen:    {total - trainable:,}")
print("\nYou're ready to train!")
print("  python train.py")
print("\nFor inference (after training):")
print("  python predict.py --image path/to/leaf.jpg --lang hi")
