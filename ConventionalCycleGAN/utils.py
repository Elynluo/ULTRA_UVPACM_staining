import os
import random
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.transforms import functional as TF
from torchvision.utils import make_grid
from PIL import Image
from torch.utils.data import Dataset

# -----------------------------------
#           Tissue Embedding
# -----------------------------------
class TissueEmbedding(nn.Module):
    def __init__(self, num_tissues, embedding_dim):
        super(TissueEmbedding, self).__init__()
        self.embedding = nn.Embedding(num_tissues, embedding_dim)

    def forward(self, tissue_idx):
        return self.embedding(tissue_idx)


# -----------------------------------
#     Augmentation Transform
# -----------------------------------
def random_flip_rotate(img):
    if random.random() > 0.5:
        img = TF.hflip(img)
    if random.random() > 0.5:
        img = TF.vflip(img)
    if random.random() > 0.5:
        img = TF.rotate(img, angle=random.choice([0, 90, 180, 270]))
    return img

class RandomTransform:
    def __call__(self, img):
        img = random_flip_rotate(img)
        # img = TF.center_crop(img, (1024, 1024))  # Ensure input size
        i, j, h, w = transforms.RandomCrop.get_params(img, output_size=(512, 512))
        img = TF.crop(img, i, j, h, w)
        img = TF.resize(img, (256, 256))
        img = TF.to_tensor(img)  # Now in [0, 1]
        img = img * 2.0 - 1.0    # Now in [-1, 1]        

        return img

# -----------------------------------
#        Unpaired Dataset
# -----------------------------------
class UnpairedTissueDataset(Dataset):
    def __init__(self, pam_root, he_root, transform=None):
        self.tissues = sorted(os.listdir(pam_root))
        self.tissue_to_idx = {t: i for i, t in enumerate(self.tissues)}
        self.pam_dict = {
            t: [os.path.join(pam_root, t, f) for f in os.listdir(os.path.join(pam_root, t)) if f.endswith(('.jpg', '.png'))]
            for t in self.tissues
        }
        self.he_dict = {
            t: [os.path.join(he_root, t, f) for f in os.listdir(os.path.join(he_root, t)) if f.endswith(('.jpg', '.png'))]
            for t in self.tissues
        }
        self.length = max(len(v) for v in self.pam_dict.values()) * len(self.tissues)
        self.transform = transform

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        tissue = random.choice(self.tissues)
        idx = self.tissue_to_idx[tissue]
        pam_path = random.choice(self.pam_dict[tissue])
        he_path = random.choice(self.he_dict[tissue])
        pam = Image.open(pam_path).convert('L')
        he = Image.open(he_path).convert('RGB')
        if self.transform:
            pam = self.transform(pam)
            he = self.transform(he)
        return pam, he, torch.tensor(idx, dtype=torch.long)
    
# -----------------------------------
#        Few-shot Dataset
# -----------------------------------
class FewShotDataset(Dataset):
    def __init__(self, pam_folder, he_folder, transform=None, new_label_idx=0):
        self.pam_paths = [os.path.join(pam_folder, f) for f in os.listdir(pam_folder) if f.endswith(('.png', '.jpg'))]
        self.he_paths = [os.path.join(he_folder, f) for f in os.listdir(he_folder) if f.endswith(('.png', '.jpg'))]
        self.transform = transform
        self.new_label_idx = new_label_idx
    def __len__(self):
        return max(len(self.pam_paths), len(self.he_paths))

    def __getitem__(self, idx):
        pam_path = random.choice(self.pam_paths)
        he_path = random.choice(self.he_paths)
        pam = Image.open(pam_path).convert('L')
        he = Image.open(he_path).convert('RGB')
        if self.transform:
            pam = self.transform(pam)
            he = self.transform(he)
        return pam, he, torch.tensor(self.new_label_idx, dtype=torch.long)  # <<<<< Fixed label
