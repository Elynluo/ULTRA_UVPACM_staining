from pathlib import Path

from training import train
from utils import UnpairedTissueDataset, RandomTransform

MODEL_DIR = Path(__file__).resolve().parent
DATA = MODEL_DIR.parent / "Data" / "MultiTissueData"
OUTPUT = MODEL_DIR / "checkpoints_mixed"
BATCH_SIZE = 4
NUM_EPOCHS = 5000
LEARNING_RATE = 2e-4
RESUME_EPOCH = None
GPU_INDEX = 0


if __name__ == "__main__":
    dataset = UnpairedTissueDataset(DATA / "pam_images", DATA / "he_images", RandomTransform())
    train(dataset, OUTPUT, batch_size=BATCH_SIZE, num_epochs=NUM_EPOCHS,
          learning_rate=LEARNING_RATE, resume_epoch=RESUME_EPOCH,
          gpu_index=GPU_INDEX, tag="MixedLoss")
