"""
Export trained diabetic retinopathy model to portable files.

Outputs:
- exports/dr_model_step8_weights.pth (weights only)
- exports/dr_model_step8_scripted.pt (TorchScript)
- exports/model_metadata.json
- exports/dr_model_step8_bundle.zip
"""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

import torch

from model import get_model


def export_model(
    checkpoint_path: Path,
    output_dir: Path,
    model_name: str = "resnet50",
    num_classes: int = 5,
    image_size: int = 224,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    device = "cpu"
    model = get_model(model_name=model_name, num_classes=num_classes, pretrained=False).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model_state"] if isinstance(checkpoint, dict) and "model_state" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    weights_file = output_dir / "dr_model_step8_weights.pth"
    scripted_file = output_dir / "dr_model_step8_scripted.pt"
    metadata_file = output_dir / "model_metadata.json"
    zip_file = output_dir / "dr_model_step8_bundle.zip"

    torch.save(model.state_dict(), weights_file)

    dummy_input = torch.randn(1, 3, image_size, image_size)
    scripted_model = torch.jit.trace(model, dummy_input)
    scripted_model.save(str(scripted_file))

    metadata = {
        "model_name": model_name,
        "num_classes": num_classes,
        "class_names": ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"],
        "input_shape": [1, 3, image_size, image_size],
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "source_checkpoint": str(checkpoint_path),
        "exported_files": [weights_file.name, scripted_file.name],
    }
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    with zipfile.ZipFile(zip_file, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(weights_file, arcname=weights_file.name)
        zf.write(scripted_file, arcname=scripted_file.name)
        zf.write(metadata_file, arcname=metadata_file.name)

    print(f"Export complete.\n- {weights_file}\n- {scripted_file}\n- {metadata_file}\n- {zip_file}")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    checkpoint = project_root / "checkpoints" / "best_model_step8.pth"
    output_dir = project_root / "exports"

    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    export_model(checkpoint_path=checkpoint, output_dir=output_dir)


if __name__ == "__main__":
    main()
