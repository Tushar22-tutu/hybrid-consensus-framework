# ─────────────────────────────────────────────────────────────
# inference/predictor.py
#
# Production-ready inference pipeline.
#
# Steps per inference call:
#   1. Load and preprocess image
#   2. Tokenize text query
#   3. Process metadata
#   4. Run HCF forward pass (with SCC consensus built in)
#   5. Get disease label + confidence
#   6. Generate multilingual advisory text
#
# The SCC consensus is AUTOMATICALLY applied inside HCF.forward()
# We don't need to loop K times here — that happens in the SCC layer.
# ─────────────────────────────────────────────────────────────

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Any
from PIL import Image

from models.hcf_model import HybridConsensusFramework
from data.image_preprocessing import get_val_transforms, load_image
from data.text_preprocessing import TextPreprocessor, MetadataPreprocessor
from inference.advisory_generator import AdvisoryGenerator


# ── Disease class names (PlantVillage order) ─────────────────
# In dummy mode, we use generic names. With real data, load from dataset.
DISEASE_CLASSES_DUMMY = [f"Disease_{i:02d}" for i in range(38)]

PLANTVILLAGE_CLASSES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust",
    "Apple___healthy", "Blueberry___healthy", "Cherry___Powdery_mildew",
    "Cherry___healthy", "Corn___Cercospora_leaf_spot",
    "Corn___Common_rust", "Corn___Northern_Leaf_Blight", "Corn___healthy",
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot",
    "Peach___healthy", "Pepper___Bacterial_spot", "Pepper___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Raspberry___healthy", "Soybean___healthy", "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites", "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]


class HCFPredictor:
    """
    End-to-end inference class.

    Usage:
        predictor = HCFPredictor.from_checkpoint("outputs/phase2/best_model.pt", config)
        result = predictor.predict(
            image_path="leaf.jpg",
            query="What is wrong with this tomato leaf?",
            metadata={"temperature": 32.0, "humidity": 80.0},
            language="hi"
        )
        print(result)
    """

    def __init__(
        self,
        model: HybridConsensusFramework,
        config: dict,
        device: torch.device,
        class_names: Optional[List[str]] = None,
    ):
        self.model = model.to(device)
        self.model.eval()
        self.config = config
        self.device = device

        self.transform = get_val_transforms(config["data"]["image_size"])
        self.text_preprocessor = TextPreprocessor(
            model_name=config["model"]["text_encoder"],
            max_length=config["model"]["max_text_len"],
        )
        self.meta_preprocessor = MetadataPreprocessor()
        self.advisory_gen = AdvisoryGenerator(config)

        self.class_names = class_names or DISEASE_CLASSES_DUMMY
        print(f"[Predictor] Ready. Classes={len(self.class_names)}, Device={device}")

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        config: dict,
        class_names: Optional[List[str]] = None,
    ) -> "HCFPredictor":
        """Load model from saved checkpoint."""
        device_str = config.get("inference", {}).get("device", "cpu")
        device = torch.device(device_str)

        model = HybridConsensusFramework(config)
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"[Predictor] Loaded checkpoint from {checkpoint_path}")

        return cls(model, config, device, class_names)

    @torch.no_grad()
    def predict(
        self,
        image_path: str,
        query: str = "What disease is affecting this crop?",
        metadata: Optional[Dict[str, Any]] = None,
        crop_variety: str = "unknown",
        growth_stage: str = "unknown",
        language: str = "en",
        return_top_k: int = 3,       # return top-K predictions with probabilities
        return_debug: bool = False,  # include SCC debug info
    ) -> Dict[str, Any]:
        """
        Full end-to-end prediction.

        Args:
            image_path:   path to crop leaf image
            query:        farmer's natural language question
            metadata:     dict with "temperature", "humidity", etc.
            crop_variety: crop type string (e.g., "tomato")
            growth_stage: plant growth stage (e.g., "flowering")
            language:     advisory output language ("en", "hi", "ta", "mr")
            return_top_k: how many top predictions to include
            return_debug: whether to include SCC similarity matrix

        Returns:
            dict with:
              'disease'         — top-1 disease name
              'confidence'      — confidence score [0, 1]
              'top_k'           — list of (disease, confidence) pairs
              'advisory'        — multilingual advisory text
              'consensus_debug' — (optional) SCC debug info
        """
        # ── Step 1: Preprocess image ──────────────────────────
        image = load_image(image_path, self.transform)  # [3, H, W]
        image = image.unsqueeze(0).to(self.device)      # [1, 3, H, W]

        # ── Step 2: Preprocess text ───────────────────────────
        text_enc = self.text_preprocessor.encode(query)
        input_ids      = text_enc["input_ids"].to(self.device)
        attention_mask = text_enc["attention_mask"].to(self.device)
        token_type_ids = text_enc["token_type_ids"].to(self.device)

        # ── Step 3: Preprocess metadata ───────────────────────
        meta = self.meta_preprocessor.process(
            numerical=metadata or {},
            crop_variety=crop_variety,
            growth_stage=growth_stage,
        )
        numerical_meta   = meta["numerical"].unsqueeze(0).to(self.device)
        crop_variety_id  = meta["crop_variety_id"].unsqueeze(0).to(self.device)
        growth_stage_id  = meta["growth_stage_id"].unsqueeze(0).to(self.device)

        # ── Step 4: HCF Forward Pass (SCC inside) ─────────────
        # NOTE: SCC consensus is automatically applied in model.forward()
        # The model internally:
        #   a) Generates K=5 embedding variants (via noise)
        #   b) Computes cosine similarity matrix
        #   c) Selects the most central embedding as consensus
        #   d) Classifies the consensus embedding
        outputs = self.model(
            images=image,
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            numerical_meta=numerical_meta,
            crop_variety_id=crop_variety_id,
            growth_stage_id=growth_stage_id,
            return_debug=return_debug,
        )

        # ── Step 5: Extract predictions ───────────────────────
        logits = outputs["logits"]           # [1, num_classes]
        probs  = F.softmax(logits, dim=-1)   # [1, num_classes]
        probs_np = probs.squeeze(0).cpu()    # [num_classes]

        # Top-1 prediction
        top1_idx   = probs_np.argmax().item()
        top1_conf  = probs_np[top1_idx].item()
        top1_name  = self.class_names[top1_idx] if top1_idx < len(self.class_names) else f"class_{top1_idx}"

        # Top-K predictions
        top_k_vals, top_k_idxs = probs_np.topk(min(return_top_k, len(self.class_names)))
        top_k_results = [
            {
                "rank":       i + 1,
                "disease":    self.class_names[idx.item()] if idx.item() < len(self.class_names) else f"class_{idx.item()}",
                "confidence": conf.item(),
            }
            for i, (conf, idx) in enumerate(zip(top_k_vals, top_k_idxs))
        ]

        # ── Step 6: Generate multilingual advisory ────────────
        advisory_text = self.advisory_gen.generate(
            disease_name=top1_name,
            confidence=top1_conf,
            language=language,
        )

        # ── Step 7: Assemble result ───────────────────────────
        result = {
            "disease":    top1_name,
            "confidence": round(top1_conf, 4),
            "top_k":      top_k_results,
            "advisory":   advisory_text,
            "language":   language,
        }

        if return_debug and "consensus_debug" in outputs:
            debug = outputs["consensus_debug"]
            result["consensus_debug"] = {
                "selected_path":   debug["consensus_idx"].item(),
                "sim_matrix":      debug["sim_matrix"].tolist(),
                "mean_sims":       debug["mean_similarities"].squeeze(0).tolist(),
            }

        return result

    @torch.no_grad()
    def predict_batch(
        self,
        image_paths: List[str],
        queries: Optional[List[str]] = None,
        language: str = "en",
    ) -> List[Dict[str, Any]]:
        """
        Batch inference for multiple images.
        Useful when processing a field survey with many leaf images.
        """
        if queries is None:
            queries = ["What disease is affecting this crop?"] * len(image_paths)

        results = []
        for img_path, query in zip(image_paths, queries):
            result = self.predict(img_path, query, language=language)
            results.append(result)

        return results
