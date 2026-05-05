#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────
# train.py  — Main Training Script
#
# Run:
#   python train.py                        # use config.yaml defaults
#   python train.py --config configs/config.yaml
#   python train.py --phase 1              # only Phase 1
#   python train.py --phase 2              # only Phase 2 (needs Phase 1 checkpoint)
# ─────────────────────────────────────────────────────────────
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import os
import torch
from pathlib import Path

from utils.config_loader import load_config
from data.dataset import build_dataloaders
from models.hcf_model import HybridConsensusFramework
from training.trainer import HCFTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="HCF Training")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--phase",  type=int, default=0,
                        help="0=both phases, 1=phase1 only, 2=phase2 only")
    parser.add_argument("--resume", default=None,
                        help="path to checkpoint to resume from")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    # ── Device Setup ──────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ── Create Output Directories ─────────────────────────────
    Path(config["phase1"]["save_dir"]).mkdir(parents=True, exist_ok=True)
    Path(config["phase2"]["save_dir"]).mkdir(parents=True, exist_ok=True)

    # ── Build DataLoaders ─────────────────────────────────────
    print("\n[Train] Building data loaders...")
    train_loader, val_loader, test_loader = build_dataloaders(config)
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")
    print(f"  Test batches:  {len(test_loader)}")

    # ── Build Model ───────────────────────────────────────────
    print("\n[Train] Building HCF model...")
    model = HybridConsensusFramework(config)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters:     {n_params:,}")
    print(f"  Trainable parameters: {n_trainable:,}")

    # Resume from checkpoint if specified
    if args.resume:
        print(f"  Loading checkpoint: {args.resume}")
        model.load_state_dict(torch.load(args.resume, map_location="cpu"))

    # ── Build Trainer ─────────────────────────────────────────
    trainer = HCFTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
    )

    # ── Training ──────────────────────────────────────────────
    phase = args.phase

    if phase in (0, 1):
        print("\n[Train] Starting Phase 1...")
        model = trainer.train_phase1()
        print("[Train] Phase 1 complete.")

    if phase in (0, 2):
        # If only Phase 2, load Phase 1 checkpoint first
        if phase == 2:
            p1_ckpt = os.path.join(config["phase1"]["save_dir"], "best_model.pt")
            if os.path.exists(p1_ckpt):
                print(f"[Train] Loading Phase 1 checkpoint for Phase 2: {p1_ckpt}")
                model.load_state_dict(torch.load(p1_ckpt, map_location="cpu"))
            else:
                print("[WARN] No Phase 1 checkpoint found. Running Phase 2 on fresh model.")

        print("\n[Train] Starting Phase 2...")
        model = trainer.train_phase2()
        print("[Train] Phase 2 complete.")

    # ── Final Evaluation on Test Set ──────────────────────────
    from utils.metrics import compute_metrics, print_classification_report
    import torch.nn as nn

    print("\n[Train] Running final test set evaluation...")
    model.eval()
    model = model.to(device)
    all_preds, all_labels = [], []
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            outputs = model(
                images=batch["image"],
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                token_type_ids=batch["token_type_ids"],
                numerical_meta=batch["numerical_meta"],
                crop_variety_id=batch["crop_variety_id"],
                growth_stage_id=batch["growth_stage_id"],
            )
            preds = outputs["logits"].argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch["label"].cpu().tolist())

    metrics = compute_metrics(all_labels, all_preds)
    print("\n" + "="*50)
    print("FINAL TEST SET RESULTS")
    print("="*50)
    print(f"  Accuracy:   {metrics['accuracy']:.4f}")
    print(f"  F1 (macro): {metrics['f1_macro']:.4f}")
    print(f"  F1 (weighted): {metrics['f1_weighted']:.4f}")
    print("="*50)

    print("\n[Train] Training complete! ✓")


if __name__ == "__main__":
    main()
