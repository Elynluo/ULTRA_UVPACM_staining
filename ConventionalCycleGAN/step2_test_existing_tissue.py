from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.utils import save_image
from tqdm import tqdm

from ResNet import ResNetGenerator


MODEL_DIR = Path(__file__).resolve().parent
PAM_ROOT = MODEL_DIR.parent / "Data" / "MultiTissueData" / "pam_images"
CHECKPOINT = MODEL_DIR / "checkpoints_mixed" / "G_PAM2HE_best.pth"
TISSUE = "HumanKidney"  # HumanKidney, Kidney


def load_crops(path):
    with Image.open(path) as source:
        image = source.convert("L")
    width, height = image.size
    if min(width, height) < 2:
        raise ValueError(f"Image too small for a 2x2 split: {path}")

    # Row-major order. The right and bottom halves keep any extra pixel.
    x, y = width // 2, height // 2
    boxes = (
        (0, 0, x, y),
        (x, 0, width, y),
        (0, y, x, height),
        (x, y, width, height),
    )
    for box in boxes:
        yield TF.resize(image.crop(box), (256, 256))


@torch.inference_mode()
def test_tissue(tissue_dir, output_dir, *, device=None):
    inputs = sorted(
        path for path in tissue_dir.iterdir()
        if path.is_file() and path.suffix in {".jpg", ".png"}
    )
    if not inputs:
        raise ValueError(f"No Step 1 PAM training images in {tissue_dir}")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Step 1 checkpoint not found: {CHECKPOINT}")

    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    generator = ResNetGenerator(1, 3, embedding_dim=0).to(device)
    generator.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    generator.eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    for path in tqdm(inputs, desc=tissue_dir.name):
        for index, pa in enumerate(load_crops(path), start=1):
            prefix = f"{path.stem}_{index}"
            pam = (TF.to_tensor(pa) * 2.0 - 1.0).unsqueeze(0).to(device)
            fake_he = (generator(pam) + 1.0) / 2.0
            pa.save(output_dir / f"{prefix}_PA.png")
            save_image(fake_he, output_dir / f"{prefix}_virtualHE.png")
    print(f"Saved {4 * len(inputs)} PA and virtual H&E pairs to {output_dir}")


def main():
    if not PAM_ROOT.is_dir():
        raise FileNotFoundError(f"PAM training directory not found: {PAM_ROOT}")

    tissues = {
        path.name.casefold(): path
        for path in sorted(PAM_ROOT.iterdir())
        if path.is_dir()
    }
    tissue_dir = tissues.get(TISSUE.strip().casefold())
    if tissue_dir is None:
        names = ", ".join(path.name for path in tissues.values()) or "(none)"
        raise ValueError(f"Unknown tissue {TISSUE!r}. Available tissues: {names}")

    test_tissue(tissue_dir, MODEL_DIR / f"Base_{tissue_dir.name}_staining")


if __name__ == "__main__":
    main()
