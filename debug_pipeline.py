from utils.config_loader import load_config
from data.dataset import build_dataloaders
from models.hcf_model import HybridConsensusFramework

# Load config
config = load_config("configs/config.yaml")

# Build dataloaders
train_loader, val_loader, test_loader = build_dataloaders(config)

# Get one batch
batch = next(iter(train_loader))

print("\n===== DATA CHECK =====")
print("Image shape:", batch["image"].shape)
print("Labels sample:", batch["label"][:5])

# Dataset info
print("\n===== DATASET INFO =====")
print("Num classes:", train_loader.dataset.num_classes)
print("Class mapping:", train_loader.dataset.idx_to_class)

# Model check
model = HybridConsensusFramework(config)

outputs = model(
    images=batch["image"],
    input_ids=batch["input_ids"],
    attention_mask=batch["attention_mask"],
    token_type_ids=batch["token_type_ids"],
    numerical_meta=batch["numerical_meta"],
    crop_variety_id=batch["crop_variety_id"],
    growth_stage_id=batch["growth_stage_id"],
    masked_input_ids=batch["masked_input_ids"],
)

print("\n===== MODEL OUTPUT =====")
print("Logits shape:", outputs["logits"].shape)