from pathlib import Path

from training import train
from utils import FewShotDataset, RandomTransform

MODEL_DIR = Path(__file__).resolve().parent
TISSUE = "intestine"
DATA = MODEL_DIR.parent / "Data" / "NewTissueData" / "fewshot_data" / TISSUE
OUTPUT = MODEL_DIR / "checkpoints_singleTissue" / TISSUE
BATCH_SIZE = 2
NUM_EPOCHS = 5000
LEARNING_RATE = 2e-4
RESUME_EPOCH = None
GPU_INDEX = 0


if __name__ == "__main__":
    dataset = FewShotDataset(DATA / "PAM", DATA / "HE", RandomTransform())
    if not dataset.pam_paths or not dataset.he_paths:
        raise ValueError(f"Missing training images under {DATA}")
    train(dataset, OUTPUT, batch_size=BATCH_SIZE, num_epochs=NUM_EPOCHS,
          learning_rate=LEARNING_RATE, resume_epoch=RESUME_EPOCH,
          gpu_index=GPU_INDEX, tag="SingleTissueLoss")
