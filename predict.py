#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────
# predict.py  — Inference Script
#
# Run:
#   python predict.py --image leaf.jpg
#   python predict.py --image leaf.jpg --query "Is this leaf diseased?" --lang hi
#   python predict.py --image leaf.jpg --temp 32.5 --humidity 80 --debug
# ─────────────────────────────────────────────────────────────

import argparse
import json
import sys
from pathlib import Path

from utils.config_loader import load_config


def parse_args():
    parser = argparse.ArgumentParser(description="HCF Crop Disease Prediction")
    parser.add_argument("--image",    required=True, help="Path to crop leaf image")
    parser.add_argument("--query",    default="What disease is affecting this crop?")
    parser.add_argument("--lang",     default="en",
                        choices=["en", "hi", "ta", "mr"], help="Advisory language")
    parser.add_argument("--crop",     default="unknown", help="Crop variety (e.g., tomato)")
    parser.add_argument("--stage",    default="unknown", help="Growth stage (e.g., flowering)")
    parser.add_argument("--temp",     type=float, default=None, help="Temperature (Celsius)")
    parser.add_argument("--humidity", type=float, default=None, help="Humidity (%%)")
    parser.add_argument("--checkpoint", default=None, help="Path to model checkpoint")
    parser.add_argument("--config",   default="configs/config.yaml")
    parser.add_argument("--debug",    action="store_true", help="Show SCC debug info")
    parser.add_argument("--topk",     type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    # ── Determine checkpoint path ─────────────────────────────
    checkpoint = args.checkpoint or config.get("inference", {}).get("checkpoint_path")
    if not checkpoint or not Path(checkpoint).exists():
        print("[predict.py] No checkpoint found. Running in DEMO mode with random weights.")
        print("             Train the model first: python train.py")
        print("             Then run: python predict.py --image <path>")
        demo_mode = True
    else:
        demo_mode = False

    # ── Build metadata ────────────────────────────────────────
    metadata = {}
    if args.temp is not None:
        metadata["temperature"] = args.temp
    if args.humidity is not None:
        metadata["humidity"] = args.humidity

    if demo_mode:
        # Demo mode: build model with random weights for pipeline demonstration
        import torch
        from models.hcf_model import HybridConsensusFramework
        from inference.predictor import HCFPredictor

        print("\n[Demo] Building model with random weights...")
        model = HybridConsensusFramework(config)
        device = torch.device("cpu")
        predictor = HCFPredictor(model, config, device)
    else:
        from inference.predictor import HCFPredictor
        predictor = HCFPredictor.from_checkpoint(checkpoint, config)

    # ── Run prediction ────────────────────────────────────────
    print(f"\n[Predict] Image:    {args.image}")
    print(f"[Predict] Query:    {args.query}")
    print(f"[Predict] Language: {args.lang}")
    if metadata:
        print(f"[Predict] Metadata: {metadata}")

    result = predictor.predict(
        image_path=args.image,
        query=args.query,
        metadata=metadata,
        crop_variety=args.crop,
        growth_stage=args.stage,
        language=args.lang,
        return_top_k=args.topk,
        return_debug=args.debug,
    )

    # ── Display results ───────────────────────────────────────
    print("\n" + "═"*60)
    print("  DIAGNOSIS RESULT")
    print("═"*60)
    print(f"  Disease:    {result['disease']}")
    print(f"  Confidence: {result['confidence']:.1%}")
    print(f"\n  Top-{args.topk} Predictions:")
    for pred in result["top_k"]:
        bar = "█" * int(pred["confidence"] * 20)
        print(f"    {pred['rank']}. {pred['disease']:<40} {pred['confidence']:.1%} {bar}")

    print(f"\n  Advisory ({args.lang.upper()}):")
    print("  " + result["advisory"].replace("\n", "\n  "))

    if args.debug and "consensus_debug" in result:
        debug = result["consensus_debug"]
        print(f"\n  SCC Debug:")
        print(f"    Selected Path: {debug['selected_path']}")
        print(f"    Mean Similarities: {[f'{s:.4f}' for s in debug['mean_sims']]}")

        # Optional: visualize the similarity matrix
        try:
            from utils.metrics import plot_scc_similarity_matrix
            plot_scc_similarity_matrix(
                debug["sim_matrix"],
                debug["selected_path"],
                save_path="outputs/scc_debug.png",
            )
        except Exception as e:
            print(f"    (Visualization skipped: {e})")

    print("═"*60)


if __name__ == "__main__":
    main()
