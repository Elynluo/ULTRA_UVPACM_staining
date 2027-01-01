import torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.utils import save_image
from tqdm import tqdm

from ResNet_conditioned import ResNetGenerator
from utils import TissueEmbedding
from tissues import DATA


@torch.inference_mode()
def generate(tissue, checkpoint, output, *, styles=False, suffix="best"):
    source = DATA / "test_data" / tissue / "PAM"
    images = sorted(p for p in source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise ValueError(f"No PAM images in {source}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load(name):
        return torch.load(checkpoint / f"{name}_{suffix}.pth", map_location=device, weights_only=True)

    state = load("E")
    count, dim = state["embedding.weight"].shape
    embedding = TissueEmbedding(count, dim).to(device).eval()
    embedding.load_state_dict(state)
    generator = ResNetGenerator(1, 3, embedding_dim=dim).to(device).eval()
    generator.load_state_dict(load("G_PAM2HE"))

    def label(index):
        return embedding(torch.tensor([index], device=device))

    if styles:
        a, b = label(1), label(2)
        targets = {"style_A": a, "style_B": b, "style_AandB": (a + b) / 2}
    else:
        targets = {"": label(count - 1)}
    for folder in targets:
        (output / folder).mkdir(parents=True, exist_ok=True)
    for path in tqdm(images):
        with Image.open(path) as image:
            pam = TF.to_tensor(TF.resize(image.convert("L"), (256, 256)))
        pam = (pam * 2 - 1).unsqueeze(0).to(device)
        for folder, vector in targets.items():
            save_image((generator(pam, vector) + 1) / 2, output / folder / path.name)
