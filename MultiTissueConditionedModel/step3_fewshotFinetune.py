from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from ResNet_conditioned import ResNetGenerator, ResNetDiscriminator
from utils import FewShotDataset, RandomTransform, TissueEmbedding
from tissues import BASE, DATA, checkpoint_dir

# Edit these settings before running the script.
TISSUE = "intestine"
TRAINABLE_G = 2  # Last convolutions to unfreeze in each generator
TRAINABLE_D = 2  # Last convolutions to unfreeze in each discriminator
RESUME_EPOCH = None  # Set a saved epoch number to resume
EPOCHS = 5000
learning_rate = 5e-5


def configure_finetuning(generator, discriminator):
    # Freeze all other parameters, including AdaIN and discriminator projections.
    for model, count in ((generator, TRAINABLE_G), (discriminator, TRAINABLE_D)):
        layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
        if not 1 <= count <= len(layers):
            raise ValueError("Invalid number of trainable convolutions")
        model.requires_grad_(False)
        for layer in layers[-count:]:
            layer.requires_grad_(True)


def few_shot_train():
    out = checkpoint_dir(TISSUE).parent / "retraining" / checkpoint_dir(TISSUE).name
    print(f"Training {TISSUE}, saving checkpoints to {out}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = DATA / "fewshot_data" / TISSUE
    epochs = EPOCHS
    start_epoch = 0 if RESUME_EPOCH is None else RESUME_EPOCH + 1
    if not 0 <= start_epoch < epochs:
        raise ValueError("The starting epoch must be below EPOCHS")

    def load(path):
        return torch.load(path, map_location=device, weights_only=True)

    old_weight = load(BASE / "E_best.pth")["embedding.weight"]
    new_label_idx, embedding_dim = old_weight.shape
    E = TissueEmbedding(new_label_idx + 1, embedding_dim).to(device)
    with torch.no_grad():
        E.embedding.weight[:new_label_idx].copy_(old_weight)

    G_PAM2HE = ResNetGenerator(1, 3, embedding_dim=embedding_dim).to(device)
    G_HE2PAM = ResNetGenerator(3, 1, embedding_dim=embedding_dim).to(device)
    D_HE = ResNetDiscriminator(3, embedding_dim=embedding_dim).to(device)
    D_PAM = ResNetDiscriminator(1, embedding_dim=embedding_dim).to(device)
    models = dict(G_PAM2HE=G_PAM2HE, G_HE2PAM=G_HE2PAM, D_HE=D_HE, D_PAM=D_PAM, E=E)
    for name, model in models.items():
        if RESUME_EPOCH is not None:
            model.load_state_dict(load(out / f"{name}_epoch{RESUME_EPOCH}.pth"))
        elif name != "E":
            model.load_state_dict(load(BASE / f"{name}_best.pth"))

    configure_finetuning(G_PAM2HE, D_HE)
    configure_finetuning(G_HE2PAM, D_PAM)

    dataset = FewShotDataset(data / "PAM", data / "HE", RandomTransform(), new_label_idx)
    if not dataset.pam_paths or not dataset.he_paths:
        raise ValueError(f"Missing PAM or HE images in {data}")
    loader = DataLoader(dataset, batch_size=2, shuffle=True)
    out.mkdir(parents=True, exist_ok=True)
    best_loss = float('inf')

    opt_G = torch.optim.Adam([p for g in (G_PAM2HE, G_HE2PAM) for p in g.parameters() if p.requires_grad], lr=learning_rate, betas=(0.5, 0.999))
    he_params = [p for p in D_HE.parameters() if p.requires_grad]
    pam_params = [p for p in D_PAM.parameters() if p.requires_grad]
    opt_D = torch.optim.Adam(he_params + pam_params, lr=learning_rate, betas=(0.5, 0.999))
    opt_E = torch.optim.Adam(E.parameters(), lr=learning_rate)

    adversarial_loss = nn.MSELoss()
    cycle_loss = nn.L1Loss()
    identity_loss = nn.L1Loss()

    writer = SummaryWriter(out / "logs" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    for epoch in range(start_epoch, epochs):

        epoch_loss_G = 0.0

        for i, (pam, he, label) in enumerate(loader):
            pam, he, label = pam.to(device), he.to(device), label.to(device)
            step = epoch * len(loader) + i

            emb = E(label)

            opt_G.zero_grad()
            opt_E.zero_grad()

            # Forward
            fake_he = G_PAM2HE(pam, emb)
            rec_pam = G_HE2PAM(fake_he, emb)
            fake_pam = G_HE2PAM(he, emb)
            rec_he = G_PAM2HE(fake_pam, emb)
            idt_he = G_PAM2HE(torch.mean(he, dim=1, keepdim=True), emb)
            idt_pam = G_HE2PAM(pam.repeat(1, 3, 1, 1), emb)

            # Keep permanently frozen parameters frozen during both phases.
            for p in he_params + pam_params:
                p.requires_grad_(False)
            pred_he = D_HE(fake_he, emb)
            pred_pam = D_PAM(fake_pam, emb)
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
            opt_E.step()
            writer.add_scalar("FineTuneLoss/G", loss_G.item(), step)
            for name, value in parts.items():
                writer.add_scalar("WeightedLoss/" + name, value.item(), step)

            if step % 2 == 0:
                for p in he_params + pam_params:
                    p.requires_grad_(True)
                opt_D.zero_grad()
                losses_D = []
                for name, disc, real, fake in (
                    ("D_HE", D_HE, he, fake_he),
                    ("D_PAM", D_PAM, pam, fake_pam),
                ):
                    pos = disc(real, emb.detach())
                    neg = disc(fake.detach(), emb.detach())
                    loss = 0.5 * (adversarial_loss(pos, torch.ones_like(pos))
                                  + adversarial_loss(neg, torch.zeros_like(neg)))
                    losses_D.append(loss)
                    writer.add_scalar("FineTuneLoss/" + name, loss.item(), step)
                sum(losses_D).backward()
                opt_D.step()

            if step % 50 == 0:
                for name, img in dict(Real_PAM=pam, Fake_HE=fake_he, Rec_PAM=rec_pam,
                                      Real_HE=he, Fake_PAM=fake_pam, Rec_HE=rec_he).items():
                    writer.add_image("FineTuneLoss/" + name, make_grid(img.detach(), normalize=True), step)

            epoch_loss_G += loss_G.item()

        avg_loss_G = epoch_loss_G / len(loader)
        print(f"Epoch {epoch}: Avg Generator Loss = {avg_loss_G:.4f}")

        if epoch % 50 == 0 or epoch == epochs - 1:
            for name, model in models.items():
                torch.save(model.state_dict(), out / f"{name}_epoch{epoch}.pth")
        if avg_loss_G < best_loss:
            best_loss = avg_loss_G
            for name, model in models.items():
                torch.save(model.state_dict(), out / f"{name}_best.pth")
    writer.close()


if __name__ == "__main__":
    few_shot_train()
