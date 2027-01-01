from pathlib import Path
import torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.utils import save_image
from tqdm import tqdm
from ResNet_conditioned import ResNetGenerator
from utils import TissueEmbedding

MODEL_DIR = Path(__file__).resolve().parent
PAM_ROOT = MODEL_DIR.parent / "Data" / "MultiTissueData" / "pam_images"
CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
GENERATOR_CHECKPOINT = CHECKPOINT_DIR / "G_PAM2HE_best.pth"
EMBEDDING_CHECKPOINT = CHECKPOINT_DIR / "E_best.pth"
TISSUE = "MouseLung" #Kidney, HumanKidney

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
def test_tissue(tissue_dir, output_dir, tissue_names, *, device=None):
    inputs = sorted(
        path for path in tissue_dir.iterdir()
        if path.is_file() and path.suffix in {".jpg", ".png"}
    )
    if not inputs:
        raise ValueError(f"No Step 1 PAM training images in {tissue_dir}")
    for checkpoint in (GENERATOR_CHECKPOINT, EMBEDDING_CHECKPOINT):
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Step 1 checkpoint not found: {checkpoint}")

    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    embedding_state = torch.load(EMBEDDING_CHECKPOINT, map_location="cpu", weights_only=True)
    num_tissues, embedding_dim = embedding_state["embedding.weight"].shape
    if len(tissue_names) != num_tissues:
        raise ValueError(
            f"The embedding checkpoint has {num_tissues} tissue rows, but "
            f"{PAM_ROOT} contains {len(tissue_names)} tissue folders."
        )

    embedding = TissueEmbedding(num_tissues, embedding_dim).to(device)
    embedding.load_state_dict(embedding_state)
    embedding.eval()
    tissue_idx = tissue_names.index(tissue_dir.name)
    condition = embedding(torch.tensor([tissue_idx], device=device))

    generator = ResNetGenerator(1, 3, embedding_dim=embedding_dim).to(device)
    generator.load_state_dict(
        torch.load(GENERATOR_CHECKPOINT, map_location="cpu", weights_only=True)
    )
    generator.eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    for path in tqdm(inputs, desc=tissue_dir.name):
        for index, pa in enumerate(load_crops(path), start=1):
            prefix = f"{path.stem}_{index}"
            pam = (TF.to_tensor(pa) * 2.0 - 1.0).unsqueeze(0).to(device)
            fake_he = (generator(pam, condition) + 1.0) / 2.0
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

    # Step 1 assigns embedding rows by sorted tissue folder name.
    tissue_names = sorted(path.name for path in tissues.values())
    test_tissue(tissue_dir, MODEL_DIR / f"Base_{tissue_dir.name}_staining", tissue_names)


if __name__ == "__main__":
    main()
