import random
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from ResNet import ResNetDiscriminator, ResNetGenerator
from utils import FewShotDataset, RandomTransform


MODEL_DIR = Path(__file__).resolve().parent
FEWSHOT_ROOT = MODEL_DIR.parent / "Data" / "NewTissueData"

TISSUE = "intestine"
NUM_TRAINING_SAMPLES = 3
BATCH_SIZE = 1
RESUME = False
RESUME_EPOCH = 0
NUM_EPOCHS = 5000
# these are tuned to balance the network
lr_forward = 1e-4
lr_reverse = 5e-5
lr_d_he = 1.25e-5
lr_d_pam = 2.5e-5
pool_size = 50
d_interval = 4
decay_start, decay_end = 1500, 5000
TRAINABLE_G = 2  # Train only last two convolution layers
TRAINABLE_D = 2  # Train only last two convolution layers
SAVE_EVERY = 50
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

DATA_DIR = FEWSHOT_ROOT / f"fewshot_data_{NUM_TRAINING_SAMPLES}" / TISSUE
if not DATA_DIR.exists():
    DATA_DIR = FEWSHOT_ROOT / "fewshot_data" / TISSUE
BASE_CHECKPOINT_DIR = MODEL_DIR / "checkpoints_mixed"
OUTPUT_DIR = MODEL_DIR / f"checkpoints_finetune_mixed_{NUM_TRAINING_SAMPLES}" / TISSUE


def lr_factor(step):
    if step <= decay_start:
        return 1.0
    if step >= decay_end:
        return 0.1
    return 1.0 - 0.9 * (step - decay_start) / (decay_end - decay_start)


class ReplayPool:
    """Detached single-tissue images used only for discriminator updates."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.images = []

    def query(self, batch):
        batch = batch.detach()
        if self.capacity <= 0:
            return batch
        result = []
        for image in batch:
            if len(self.images) < self.capacity:
                self.images.append(image.clone())
            elif random.random() < 0.5:
                idx = random.randrange(self.capacity)
                image, self.images[idx] = self.images[idx], image.clone()
            result.append(image)
        return torch.stack(result)


def train_last_convs(model, count):
    layers = [layer for layer in model.modules()
              if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d))]
    if type(count) is not int or not 1 <= count <= len(layers):
        raise ValueError(f"{type(model).__name__} needs 1 to {len(layers)} trainable layers.")
    model.requires_grad_(False)
    for layer in layers[-count:]:
        layer.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def save_models(models, output_dir, suffix):
    for name, model in models.items():
        torch.save(model.state_dict(), output_dir / f"{name}_{suffix}.pth")


def fine_tune():
    device = DEVICE

    data_dir = DATA_DIR
    dataset = FewShotDataset(data_dir / "PAM", data_dir / "HE", RandomTransform())
    if (
        len(dataset.pam_paths) != NUM_TRAINING_SAMPLES or len(dataset.he_paths) != NUM_TRAINING_SAMPLES
    ):
        raise ValueError(f"Expected {NUM_TRAINING_SAMPLES} images per modality under {data_dir}.")
    if not dataset.pam_paths or not dataset.he_paths:
        raise ValueError(f"Both PAM and HE folders must have images under {data_dir}.")
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

    G_PAM2HE = ResNetGenerator(1, 3, embedding_dim=0).to(device)
    G_HE2PAM = ResNetGenerator(3, 1, embedding_dim=0).to(device)
    D_HE = ResNetDiscriminator(3, embedding_dim=0).to(device)
    D_PAM = ResNetDiscriminator(1, embedding_dim=0).to(device)
    models = {"G_PAM2HE": G_PAM2HE, "G_HE2PAM": G_HE2PAM, "D_HE": D_HE, "D_PAM": D_PAM}

    start_epoch = 0
    checkpoint_dir = BASE_CHECKPOINT_DIR
    base_suffix = "best"
    if RESUME:
        start_epoch = RESUME_EPOCH + 1  # weights only, optimizer and replay restart
        checkpoint_dir = OUTPUT_DIR
        base_suffix = f"epoch{RESUME_EPOCH}"
    for name, model in models.items():
        checkpoint = checkpoint_dir / f"{name}_{base_suffix}.pth"
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))

    opt_G = torch.optim.Adam([
        {"params": train_last_convs(G_PAM2HE, TRAINABLE_G), "lr": lr_forward},
        {"params": train_last_convs(G_HE2PAM, TRAINABLE_G), "lr": lr_reverse},
    ], betas=(0.5, 0.999))
    he_params = train_last_convs(D_HE, TRAINABLE_D)
    pam_params = train_last_convs(D_PAM, TRAINABLE_D)
    opt_D = torch.optim.Adam([
        {"params": he_params, "lr": lr_d_he},
        {"params": pam_params, "lr": lr_d_pam},
    ], betas=(0.5, 0.999))
    groups = opt_G.param_groups + opt_D.param_groups
    names = ("PAM2HE", "HE2PAM", "D_HE", "D_PAM")
    rates = [(name, group, group["lr"]) for name, group in zip(names, groups)]
    pools = {name: ReplayPool(pool_size) for name in ("D_HE", "D_PAM")}

    adversarial_loss = nn.MSELoss()
    cycle_loss = nn.L1Loss()
    identity_loss = nn.L1Loss()

    output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = MODEL_DIR / "runs" / f"mixed_v3_{TISSUE}_{NUM_TRAINING_SAMPLES}" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    print(f"Fine-tuning mixed checkpoint {base_suffix} on {data_dir} using {device}.")
    best_loss = float("inf")

    with SummaryWriter(str(log_dir)) as writer:
        for epoch in range(start_epoch, NUM_EPOCHS):

            epoch_loss_G = 0.0

            for i, (pam, he, _) in enumerate(loader):
                pam, he = pam.to(device), he.to(device)
                step = epoch * len(loader) + i
                factor = lr_factor(step)
                for name, group, base_lr in rates:
                    group["lr"] = base_lr * factor
                    if step % 50 == 0:
                        writer.add_scalar("LR/" + name, group["lr"], step)


                opt_G.zero_grad()

                # Forward
                fake_he = G_PAM2HE(pam)
                rec_pam = G_HE2PAM(fake_he)
                fake_pam = G_HE2PAM(he)
                rec_he = G_PAM2HE(fake_pam)
                idt_he = G_PAM2HE(torch.mean(he, dim=1, keepdim=True))
                idt_pam = G_HE2PAM(pam.repeat(1, 3, 1, 1))

                # Keep permanently frozen parameters frozen during both phases.
                for p in he_params + pam_params:
                    p.requires_grad_(False)
                pred_he = D_HE(fake_he)
                pred_pam = D_PAM(fake_pam)
                parts = {
                    "Adv_HE": adversarial_loss(pred_he, torch.ones_like(pred_he)),
                    "Adv_PAM": adversarial_loss(pred_pam, torch.ones_like(pred_pam)),
                    "Cycle_PAM": cycle_loss(rec_pam, pam) * 10,
                    "Cycle_HE": cycle_loss(rec_he, he) * 10,
                    "Identity_HE": identity_loss(idt_he, he) * 5,
                    "Identity_PAM": identity_loss(idt_pam, pam) * 5,
                }
                loss_G = sum(parts.values())
                loss_G.backward()
                opt_G.step()
                writer.add_scalar("FineTuneLoss/G", loss_G.item(), step)
                for name, value in parts.items():
                    writer.add_scalar("WeightedLoss/" + name, value.item(), step)

                if step % d_interval == 0:
                    for p in he_params + pam_params:
                        p.requires_grad_(True)
                    opt_D.zero_grad()
                    for name, disc, real, fake in (
                        ("D_HE", D_HE, he, fake_he),
                        ("D_PAM", D_PAM, pam, fake_pam),
                    ):
                        pos = disc(real)
                        neg = disc(pools[name].query(fake))
                        loss = 0.5 * (adversarial_loss(pos, torch.ones_like(pos))
                                      + adversarial_loss(neg, torch.zeros_like(neg)))
                        loss.backward()
                        writer.add_scalar("FineTuneLoss/" + name, loss.item(), step)
                    opt_D.step()

                if step % 50 == 0:
                    for name, img in dict(Real_PAM=pam, Fake_HE=fake_he, Rec_PAM=rec_pam,
                                          Real_HE=he, Fake_PAM=fake_pam, Rec_HE=rec_he).items():
                        writer.add_image("FineTuneLoss/" + name, make_grid(img.detach(), normalize=True), step)

                epoch_loss_G += loss_G.item()

            avg_loss_G = epoch_loss_G / len(loader)
            print(f"Epoch {epoch}: Avg Generator Loss = {avg_loss_G:.4f}")

            if epoch % SAVE_EVERY == 0 or epoch == NUM_EPOCHS - 1:
                save_models(models, output_dir, f"epoch{epoch}")
            if avg_loss_G < best_loss:
                best_loss = avg_loss_G
                save_models(models, output_dir, "best")


if __name__ == "__main__":
    fine_tune()

