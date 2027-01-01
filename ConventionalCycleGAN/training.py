"""Shared unconditioned CycleGAN training loop."""
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from ResNet import ResNetGenerator, ResNetDiscriminator


def train(dataset, output, *, batch_size, num_epochs, learning_rate, resume_epoch,
          gpu_index, tag, workers=2):
    device = torch.device(f"cuda:{gpu_index}" if torch.cuda.is_available() else "cpu")
    output.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers)
    G_PAM2HE = ResNetGenerator(1, 3, embedding_dim=0).to(device)
    G_HE2PAM = ResNetGenerator(3, 1, embedding_dim=0).to(device)
    D_HE = ResNetDiscriminator(3, embedding_dim=0).to(device)
    D_PAM = ResNetDiscriminator(1, embedding_dim=0).to(device)

    opt_G = torch.optim.Adam(list(G_PAM2HE.parameters()) + list(G_HE2PAM.parameters()), lr=learning_rate, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(list(D_HE.parameters()) + list(D_PAM.parameters()), lr=learning_rate, betas=(0.5, 0.999))

    models = dict(G_PAM2HE=G_PAM2HE, G_HE2PAM=G_HE2PAM, D_HE=D_HE, D_PAM=D_PAM)
    start_epoch = 0
    if resume_epoch is not None:
        for name, model in models.items():
            path = output / f"{name}_epoch{resume_epoch}.pth"
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        start_epoch = resume_epoch + 1

    def save(suffix):
        for name, model in models.items():
            torch.save(model.state_dict(), output / f"{name}_{suffix}.pth")

    logs = Path(__file__).resolve().parent / "runs" / tag / output.name
    writer = SummaryWriter(logs / datetime.now().strftime("%Y%m%d_%H%M%S"))
    adversarial_loss = nn.MSELoss()
    cycle_loss = nn.L1Loss()
    identity_loss = nn.L1Loss()

    best_loss = float('inf')

    for epoch in range(start_epoch, num_epochs):
        epoch_loss_G = 0.0
        for i, (pam, he, _) in enumerate(loader):  # label is ignored (underscore)
            pam, he = pam.to(device), he.to(device)
            emb = None

            # ---------------------
            # Train Generators
            # ---------------------
            opt_G.zero_grad()

            fake_he = G_PAM2HE(pam, emb)
            rec_pam = G_HE2PAM(fake_he, emb)
            fake_pam = G_HE2PAM(he, emb)
            rec_he = G_PAM2HE(fake_pam, emb)
            idt_he = G_PAM2HE(he[:, 0:1, :, :], emb)
            idt_pam = G_HE2PAM(pam.repeat(1, 3, 1, 1), emb)

            loss_G = (
                adversarial_loss(D_HE(fake_he, emb), torch.ones_like(D_HE(fake_he, emb))) +
                adversarial_loss(D_PAM(fake_pam, emb), torch.ones_like(D_PAM(fake_pam, emb))) +
                cycle_loss(rec_pam, pam) * 10 +
                cycle_loss(rec_he, he) * 10 
                + 
                identity_loss(idt_he, he) * 5.0 +
                identity_loss(idt_pam, pam) * 5.0
            )

            loss_G.backward()
            opt_G.step()

            # ---------------------
            # Train Discriminators
            # ---------------------
            opt_D.zero_grad()
            fake_he_detach = fake_he.detach()
            fake_pam_detach = fake_pam.detach()

            loss_D_HE = 0.5 * (
                adversarial_loss(D_HE(he, emb), torch.ones_like(D_HE(he, emb))) +
                adversarial_loss(D_HE(fake_he_detach, emb), torch.zeros_like(D_HE(fake_he_detach, emb)))
            )

            loss_D_PAM = 0.5 * (
                adversarial_loss(D_PAM(pam, emb), torch.ones_like(D_PAM(pam, emb))) +
                adversarial_loss(D_PAM(fake_pam_detach, emb), torch.zeros_like(D_PAM(fake_pam_detach, emb)))
            )
            loss_D = loss_D_HE + loss_D_PAM
            loss_D.backward()
            opt_D.step()

            if i % 50 == 0:
                step = epoch * len(loader) + i
                writer.add_scalar(f"{tag}/G", loss_G.item(), step)
                writer.add_scalar(f"{tag}/D_HE", loss_D_HE.item(), step)
                writer.add_scalar(f"{tag}/D_PAM", loss_D_PAM.item(), step)
                writer.add_image(f"{tag}/Real_PAM", make_grid(pam, normalize=True), step)
                writer.add_image(f"{tag}/Fake_HE", make_grid(fake_he, normalize=True), step)
                writer.add_image(f"{tag}/Rec_PAM", make_grid(rec_pam, normalize=True), step)
                writer.add_image(f"{tag}/Real_HE", make_grid(he, normalize=True), step)
                writer.add_image(f"{tag}/Fake_PAM", make_grid(fake_pam, normalize=True), step)
                writer.add_image(f"{tag}/Rec_HE", make_grid(rec_he, normalize=True), step)

            epoch_loss_G += loss_G.item()

        avg_loss_G = epoch_loss_G / len(loader)
        print(f"Epoch {epoch}: Avg Generator Loss = {avg_loss_G:.4f}")

        if epoch % 50 == 0 or epoch == num_epochs - 1:
            save(f"epoch{epoch}")
        if avg_loss_G < best_loss:
            best_loss = avg_loss_G
            save("best")
    writer.close()
