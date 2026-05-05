# ─────────────────────────────────────────────────────────────
# training/trainer.py
#
# Implements Phase 1 (ALBEF backbone) and Phase 2 (CoCoOp)
# training with:
#   - Composite loss (ITC + ITM + MLM)
#   - AdamW with cosine schedule + linear warmup (Phase 1)
#   - SGD with momentum (Phase 2)
#   - Gradient clipping
#   - Early stopping
#   - Checkpoint saving / loading
#   - TensorBoard logging
# ─────────────────────────────────────────────────────────────

import os
import time
import math
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from models.hcf_model import HybridConsensusFramework
from utils.metrics import compute_metrics


class EarlyStopping:
    """
    Stop training when validation accuracy stops improving.

    Why: prevents overfitting to training data.
    We monitor validation accuracy (higher = better) with patience=5,
    meaning we allow 5 epochs of no improvement before stopping.

    Saves the best model checkpoint automatically.
    """

    def __init__(self, patience: int = 5, save_path: str = "best_model.pt"):
        self.patience = patience
        self.save_path = save_path
        self.best_score = -float("inf")
        self.counter = 0
        self.should_stop = False

    def __call__(self, score: float, model: nn.Module) -> bool:
        """
        Args:
            score: validation metric (accuracy) — higher is better
            model: current model to potentially save

        Returns:
            True if training should stop
        """
        if score > self.best_score:
            self.best_score = score
            self.counter = 0
            # Save best model
            Path(self.save_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), self.save_path)
            print(f"  ✓ New best score: {score:.4f} — checkpoint saved")
        else:
            self.counter += 1
            print(f"  ✗ No improvement for {self.counter}/{self.patience} epochs")
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """
    Linear warmup followed by cosine decay.

    WHY warmup?
    At the start of training, weights are random. Large learning rates
    cause unstable gradients. Warmup gradually increases LR from 0 to
    the target value over the first 10% of steps, stabilizing early training.

    WHY cosine decay?
    Smooth, gradual LR reduction (vs abrupt step decay) generally
    produces better final models.
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            # Linear ramp: 0 → 1
            return float(current_step) / float(max(1, num_warmup_steps))
        # Cosine decay: 1 → 0
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class HCFTrainer:
    """
    Manages the complete two-phase training process.

    Phase 1: Train the full ALBEF backbone.
              Loss = α·ITC + β·ITM + γ·MLM
              Optimizer: AdamW (adaptive, with weight decay)
              Schedule: cosine with warmup

    Phase 2: Freeze backbone, fine-tune CoCoOp + classifier.
              Loss = CrossEntropy (disease classification)
              Optimizer: SGD (works better than Adam for prompt tuning)
    """

    def __init__(
        self,
        model: HybridConsensusFramework,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict,
        device: torch.device,
    ):
        self.model  = model.to(device)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.config = config
        self.device = device

        # TensorBoard writer for loss/accuracy curves
        log_dir = os.path.join("outputs", "logs")
        self.writer = SummaryWriter(log_dir=log_dir)
        print(f"[Trainer] TensorBoard logs → {log_dir}")
        print(f"  Run: tensorboard --logdir {log_dir}")

    # ─────────────────────────────────────────────────────────
    # PHASE 1: ALBEF Backbone Training
    # ─────────────────────────────────────────────────────────

    def train_phase1(self) -> HybridConsensusFramework:
        """
        Phase 1: Pre-train ALBEF backbone with ITC + ITM + MLM.

        Returns the model after Phase 1 training.
        """
        cfg = self.config["phase1"]
        print("\n" + "="*60)
        print("PHASE 1: ALBEF Backbone Training")
        print(f"  Epochs={cfg['epochs']}, LR={cfg['learning_rate']}, BS={cfg['batch_size']}")
        print("="*60)

        loss_weights = cfg["loss_weights"]

        # Optimizer: AdamW with weight decay
        # We exclude bias and LayerNorm params from weight decay —
        # these parameters shouldn't be regularized
        no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
        param_groups = [
            {
                "params": [p for n, p in self.model.named_parameters()
                           if not any(nd in n for nd in no_decay) and p.requires_grad],
                "weight_decay": cfg["weight_decay"],
            },
            {
                "params": [p for n, p in self.model.named_parameters()
                           if any(nd in n for nd in no_decay) and p.requires_grad],
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(param_groups, lr=cfg["learning_rate"])

        # Cosine schedule with warmup
        total_steps   = cfg["epochs"] * len(self.train_loader)
        warmup_steps  = int(total_steps * cfg["warmup_ratio"])
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        # Early stopping monitors validation accuracy
        early_stop = EarlyStopping(
            patience=cfg["early_stop_patience"],
            save_path=os.path.join(cfg["save_dir"], "best_model.pt"),
        )

        # Classification loss (also computed during Phase 1 for monitoring)
        cls_criterion = nn.CrossEntropyLoss()
        global_step = 0

        for epoch in range(1, cfg["epochs"] + 1):
            print(f"\n── Epoch {epoch}/{cfg['epochs']} ──")
            self.model.train()
            epoch_losses = {"total": 0, "itc": 0, "itm": 0, "mlm": 0, "cls": 0}

            pbar = tqdm(self.train_loader, desc=f"  Train", leave=False)
            for batch in pbar:
                batch = self._to_device(batch)

                # Forward pass
                outputs = self.model(
                    images=batch["image"],
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    token_type_ids=batch["token_type_ids"],
                    numerical_meta=batch["numerical_meta"],
                    crop_variety_id=batch["crop_variety_id"],
                    growth_stage_id=batch["growth_stage_id"],
                    masked_input_ids=batch["masked_input_ids"],
                )

                # Classification loss (uses logits from current model)
                cls_loss = cls_criterion(outputs["logits"], batch["label"])

                # Composite ALBEF loss
                total_loss = (
                    loss_weights["itc"] * outputs["itc_loss"] +
                    loss_weights["itm"] * outputs["itm_loss"] +
                    loss_weights["mlm"] * outputs["mlm_loss"] +
                    cls_loss   # also optimize classification during Phase 1
                )

                # Backward pass
                optimizer.zero_grad()
                total_loss.backward()

                # Gradient clipping prevents exploding gradients
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), cfg["grad_clip_norm"]
                )

                optimizer.step()
                scheduler.step()

                # Track losses
                epoch_losses["total"] += total_loss.item()
                epoch_losses["itc"]   += outputs["itc_loss"].item()
                epoch_losses["itm"]   += outputs["itm_loss"].item()
                epoch_losses["cls"]   += cls_loss.item()

                pbar.set_postfix(loss=f"{total_loss.item():.4f}")

                # Log to TensorBoard every 10 steps
                if global_step % 10 == 0:
                    self.writer.add_scalar("Phase1/total_loss", total_loss.item(), global_step)
                    self.writer.add_scalar("Phase1/itc_loss",   outputs["itc_loss"].item(), global_step)
                    self.writer.add_scalar("Phase1/itm_loss",   outputs["itm_loss"].item(), global_step)
                    self.writer.add_scalar("Phase1/lr", scheduler.get_last_lr()[0], global_step)

                global_step += 1

            # Epoch summary
            n_batches = len(self.train_loader)
            print(f"  Train Loss: {epoch_losses['total']/n_batches:.4f} "
                  f"| ITC: {epoch_losses['itc']/n_batches:.4f} "
                  f"| ITM: {epoch_losses['itm']/n_batches:.4f} "
                  f"| CLS: {epoch_losses['cls']/n_batches:.4f}")

            # Validation
            val_metrics = self.evaluate(cls_criterion)
            print(f"  Val Accuracy: {val_metrics['accuracy']:.4f} | F1: {val_metrics['f1']:.4f}")

            self.writer.add_scalar("Phase1/val_accuracy", val_metrics["accuracy"], epoch)
            self.writer.add_scalar("Phase1/val_f1",       val_metrics["f1"],       epoch)

            # Early stopping check
            if early_stop(val_metrics["accuracy"], self.model):
                print(f"  Early stopping triggered at epoch {epoch}")
                break

        # Load the best checkpoint before returning
        best_ckpt = os.path.join(cfg["save_dir"], "best_model.pt")
        if os.path.exists(best_ckpt):
            self.model.load_state_dict(torch.load(best_ckpt, map_location=self.device))
            print(f"[Phase 1] Loaded best checkpoint (val_acc={early_stop.best_score:.4f})")

        return self.model

    # ─────────────────────────────────────────────────────────
    # PHASE 2: CoCoOp Prompt Tuning
    # ─────────────────────────────────────────────────────────

    def train_phase2(self) -> HybridConsensusFramework:
        """
        Phase 2: Freeze backbone, fine-tune CoCoOp + classifier.

        Only the Meta-Net, SCC layer, and classifier head are updated.
        WHY SGD (not AdamW)?
        SGD with momentum often works better for prompt tuning —
        AdamW's adaptive learning rates can over-shoot in the small
        prompt parameter space.
        """
        cfg = self.config["phase2"]
        print("\n" + "="*60)
        print("PHASE 2: CoCoOp Prompt Tuning")
        print(f"  Epochs={cfg['epochs']}, LR={cfg['learning_rate']}, BS={cfg['batch_size']}")
        print("="*60)

        # Freeze ALL parameters first
        for param in self.model.parameters():
            param.requires_grad = False

        # Unfreeze only CoCoOp, SCC, and classifier
        trainable_params = []
        for name, param in self.model.named_parameters():
            if any(k in name for k in ["cocoop_adapter", "classifier", "scc"]):
                param.requires_grad = True
                trainable_params.append(param)

        n_trainable = sum(p.numel() for p in trainable_params)
        print(f"  Trainable parameters: {n_trainable:,}")

        # SGD with momentum for Phase 2
        optimizer = torch.optim.SGD(
            trainable_params,
            lr=cfg["learning_rate"],
            momentum=cfg["momentum"],
            weight_decay=1e-4,
        )

        cls_criterion = nn.CrossEntropyLoss()
        early_stop = EarlyStopping(
            patience=cfg["early_stop_patience"],
            save_path=os.path.join(cfg["save_dir"], "best_model.pt"),
        )

        global_step = 0

        for epoch in range(1, cfg["epochs"] + 1):
            print(f"\n── Epoch {epoch}/{cfg['epochs']} ──")
            self.model.train()
            total_loss_sum = 0.0

            pbar = tqdm(self.train_loader, desc=f"  Train", leave=False)
            for batch in pbar:
                batch = self._to_device(batch)

                outputs = self.model(
                    images=batch["image"],
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    token_type_ids=batch["token_type_ids"],
                    numerical_meta=batch["numerical_meta"],
                    crop_variety_id=batch["crop_variety_id"],
                    growth_stage_id=batch["growth_stage_id"],
                )

                # Phase 2: pure classification loss only
                loss = cls_criterion(outputs["logits"], batch["label"])

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg["grad_clip_norm"])
                optimizer.step()

                total_loss_sum += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.4f}")

                if global_step % 10 == 0:
                    self.writer.add_scalar("Phase2/cls_loss", loss.item(), global_step)

                global_step += 1

            n_batches = len(self.train_loader)
            print(f"  Train Loss: {total_loss_sum/n_batches:.4f}")

            val_metrics = self.evaluate(cls_criterion)
            print(f"  Val Accuracy: {val_metrics['accuracy']:.4f} | F1: {val_metrics['f1']:.4f}")

            self.writer.add_scalar("Phase2/val_accuracy", val_metrics["accuracy"], epoch)

            if early_stop(val_metrics["accuracy"], self.model):
                print(f"  Early stopping triggered at epoch {epoch}")
                break

        best_ckpt = os.path.join(cfg["save_dir"], "best_model.pt")
        if os.path.exists(best_ckpt):
            self.model.load_state_dict(torch.load(best_ckpt, map_location=self.device))
            print(f"[Phase 2] Loaded best checkpoint (val_acc={early_stop.best_score:.4f})")

        self.writer.close()
        return self.model

    # ─────────────────────────────────────────────────────────
    # Evaluation
    # ─────────────────────────────────────────────────────────

    @torch.no_grad()
    def evaluate(self, criterion: nn.Module) -> Dict[str, float]:
        """
        Run evaluation on the validation set.

        Returns dict with 'accuracy', 'f1', 'loss'.
        """
        self.model.eval()
        all_preds, all_labels = [], []
        total_loss = 0.0

        for batch in self.val_loader:
            batch = self._to_device(batch)
            outputs = self.model(
                images=batch["image"],
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                token_type_ids=batch["token_type_ids"],
                numerical_meta=batch["numerical_meta"],
                crop_variety_id=batch["crop_variety_id"],
                growth_stage_id=batch["growth_stage_id"],
            )
            loss = criterion(outputs["logits"], batch["label"])
            total_loss += loss.item()

            preds = outputs["logits"].argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch["label"].cpu().tolist())

        metrics = compute_metrics(all_labels, all_preds)
        metrics["loss"] = total_loss / len(self.val_loader)
        return metrics

    # ─────────────────────────────────────────────────────────
    # Utilities
    # ─────────────────────────────────────────────────────────

    def _to_device(self, batch: dict) -> dict:
        """Move all tensors in a batch dict to the target device."""
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
