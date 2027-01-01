import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
from utils import *
from ResNet_conditioned import *
from pathlib import Path

learning_rate = 1e-4
# Resume training if checkpoints exist
resume = False
start_epoch = 0
embedding_dim = 8

# Set the GPU index here (e.g., 0, 1, 2, ...)
GPU_INDEX = 0

# Optional: Limit visible devices (only needed if you want to hide others)
os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU_INDEX)

# Create device using relative index (always use cuda:0 after setting above)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# -----------------------------------
#         Training Loop
# -----------------------------------
def train(G_PAM2HE, G_HE2PAM, D_HE, D_PAM, E,
          opt_G, opt_D, opt_E,
          dataset, start_epoch=0, num_epochs=50000000):

    device = next(G_PAM2HE.parameters()).device
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=2)

    adversarial_loss = nn.MSELoss()
    cycle_loss = nn.L1Loss()
    identity_loss = nn.L1Loss()

    writer = SummaryWriter(f"runs/CycleGAN_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs("checkpoints", exist_ok=True)
    best_loss = float('inf')

    for epoch in range(start_epoch, num_epochs):
        epoch_loss_G = 0.0
        for i, (pam, he, label) in enumerate(loader):
            pam, he, label = pam.to(device), he.to(device), label.to(device)
            emb = E(label)

            # ---------------------
            # Train Generators
            # ---------------------
            opt_G.zero_grad()
            opt_E.zero_grad()

            fake_he = G_PAM2HE(pam, emb)
            rec_pam = G_HE2PAM(fake_he, emb)
            fake_pam = G_HE2PAM(he, emb)
            rec_he = G_PAM2HE(fake_pam, emb)
            idt_he = G_PAM2HE(torch.mean(he, dim=1, keepdim=True), emb)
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
            opt_E.step()

            # ---------------------
            # Train Discriminators
            # ---------------------

            n_distriminator_frequency = 2
            if i % n_distriminator_frequency == 0:

                opt_D.zero_grad()
                fake_he_detach = fake_he.detach()
                fake_pam_detach = fake_pam.detach()
                emb_detach = emb.detach()

                loss_D_HE = 0.5 * (adversarial_loss(D_HE(he, emb_detach), torch.ones_like(D_HE(he, emb_detach))) +
                                    adversarial_loss(D_HE(fake_he_detach, emb_detach), torch.zeros_like(D_HE(fake_he_detach, emb_detach))))

                loss_D_PAM = 0.5 * (adversarial_loss(D_PAM(pam, emb_detach), torch.ones_like(D_PAM(pam, emb_detach))) +
                                    adversarial_loss(D_PAM(fake_pam_detach, emb_detach), torch.zeros_like(D_PAM(fake_pam_detach, emb_detach))))
                loss_D = loss_D_HE + loss_D_PAM
                loss_D.backward()
                opt_D.step()

            if i % 50 == 0:
                step = epoch * len(loader) + i
                writer.add_scalar("BaseLoss/G", loss_G.item(), step)
                writer.add_scalar("BaseLoss/D_HE", loss_D_HE.item(), step)
                writer.add_scalar("BaseLoss/D_PAM", loss_D_PAM.item(), step)
                writer.add_image("BaseLoss/Real_PAM", make_grid(pam, normalize=True), step)
                writer.add_image("BaseLoss/Fake_HE", make_grid(fake_he, normalize=True), step)
                writer.add_image("BaseLoss/Rec_PAM", make_grid(rec_pam, normalize=True), step)

                writer.add_image("BaseLoss/Real_HE", make_grid(he, normalize=True), step)
                writer.add_image("BaseLoss/Fake_PAM", make_grid(fake_pam, normalize=True), step)
                writer.add_image("BaseLoss/Rec_HE", make_grid(rec_he, normalize=True), step)

            epoch_loss_G += loss_G.item()

        avg_loss_G = epoch_loss_G / len(loader)
        print(f"Epoch {epoch}: Avg Generator Loss = {avg_loss_G:.4f}")

        if epoch % 50 == 0:
            torch.save(G_PAM2HE.state_dict(), f"checkpoints/G_PAM2HE_epoch{epoch}.pth")
            torch.save(G_HE2PAM.state_dict(), f"checkpoints/G_HE2PAM_epoch{epoch}.pth")
            torch.save(D_HE.state_dict(), f"checkpoints/D_HE_epoch{epoch}.pth")
            torch.save(D_PAM.state_dict(), f"checkpoints/D_PAM_epoch{epoch}.pth")
            torch.save(E.state_dict(), f"checkpoints/E_epoch{epoch}.pth")
        # Save best model
        if avg_loss_G < best_loss:
            best_loss = avg_loss_G
            torch.save(G_PAM2HE.state_dict(), f"checkpoints/G_PAM2HE_best.pth")
            torch.save(G_HE2PAM.state_dict(), f"checkpoints/G_HE2PAM_best.pth")
            torch.save(D_HE.state_dict(), f"checkpoints/D_HE_best.pth")
            torch.save(D_PAM.state_dict(), f"checkpoints/D_PAM_best.pth")
            torch.save(E.state_dict(), f"checkpoints/E_best.pth")
            print(f"[✓] Saved best model (epoch {epoch}, loss {best_loss:.4f})")

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = Path(__file__).resolve().parent.parent
    print(root_dir)  # This points to path for the folder Fewshot_staining

    pam_dir = os.path.join(root_dir, "Data/MultiTissueData/pam_images")
    he_dir = os.path.join(root_dir, "Data/MultiTissueData/he_images")

    transform = RandomTransform()
    dataset = UnpairedTissueDataset(pam_dir, he_dir, transform)
    num_tissues = len(dataset.tissues)

    G_PAM2HE = ResNetGenerator(1, 3, embedding_dim=embedding_dim).to(device)
    G_HE2PAM = ResNetGenerator(3, 1, embedding_dim=embedding_dim).to(device)
    D_HE = ResNetDiscriminator(3, embedding_dim=embedding_dim).to(device)
    D_PAM = ResNetDiscriminator(1, embedding_dim=embedding_dim).to(device)
    E = TissueEmbedding(num_tissues, embedding_dim).to(device)

    opt_G = torch.optim.Adam(list(G_PAM2HE.parameters()) + list(G_HE2PAM.parameters()), lr=learning_rate, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(list(D_HE.parameters()) + list(D_PAM.parameters()), lr=learning_rate, betas=(0.5, 0.999))
    opt_E = torch.optim.Adam(E.parameters(), lr=learning_rate)

    if resume and os.path.exists("checkpoints"):
        try:
            
            G_PAM2HE.load_state_dict(torch.load(f"checkpoints/G_PAM2HE_epoch{start_epoch}.pth"))
            G_HE2PAM.load_state_dict(torch.load(f"checkpoints/G_HE2PAM_epoch{start_epoch}.pth"))
            D_HE.load_state_dict(torch.load(f"checkpoints/D_HE_epoch{start_epoch}.pth"))
            D_PAM.load_state_dict(torch.load(f"checkpoints/D_PAM_epoch{start_epoch}.pth"))
            E.load_state_dict(torch.load(f"checkpoints/E_epoch{start_epoch}.pth"))
            print(f"Resuming from epoch {start_epoch}...")
        except Exception as e:
            print("[!] Failed to load checkpoint, starting from scratch.", e)
            start_epoch = 0

    train(G_PAM2HE, G_HE2PAM, D_HE, D_PAM, E,
          opt_G, opt_D, opt_E,
          dataset, start_epoch=start_epoch, num_epochs=5000)