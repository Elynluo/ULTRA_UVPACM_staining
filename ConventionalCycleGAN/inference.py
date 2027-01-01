from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.utils import save_image
from tqdm import tqdm

from ResNet import ResNetGenerator


def load_image(path):
    with Image.open(path) as image:
        image = TF.resize(image.convert("L"), (256, 256))
        tensor = TF.to_tensor(image)
    return (tensor * 2.0 - 1.0).unsqueeze(0)


@torch.inference_mode()
def generate(pam_dir, output_dir, checkpoint_dir, test_epoch="best", *, epoch_names=False, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    suffix = "best" if test_epoch == "best" else f"epoch{test_epoch}"
    checkpoint = checkpoint_dir / f"G_PAM2HE_{suffix}.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing {checkpoint}. Train the selected tissue first.")
    print(f"Loading {checkpoint}")
    inputs = sorted(
        path for path in pam_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not inputs:
        raise ValueError(f"No supported PAM images in {pam_dir}")

    generator = ResNetGenerator(1, 3, embedding_dim=0).to(device)
    generator.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    generator.eval()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in tqdm(inputs, disable=epoch_names):
        pam = load_image(path).to(device)
        fake_he = (generator(pam) + 1.0) / 2.0
        if epoch_names:
            parent = output_dir if len(inputs) == 1 else output_dir / path.name
            parent.mkdir(parents=True, exist_ok=True)
            name = "output_best.png" if test_epoch == "best" else f"output_epoch={test_epoch}.png"
            save_path = parent / name
        else:
            save_path = output_dir / path.name
        save_image(fake_he, save_path)


