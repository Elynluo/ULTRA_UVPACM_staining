from pathlib import Path

from inference import generate

TISSUE = "intestine"  # intestine, liver
TEST_EPOCH = "best"  # Or a saved epoch number
MODEL_DIR = Path(__file__).resolve().parent
TEST_DIR = MODEL_DIR.parent / "Data" / "NewTissueData" / "test_data" / TISSUE
NUM_TRAINING_SAMPLES = 3
CHECKPOINT_DIR = MODEL_DIR / f"checkpoints_finetune_mixed_{NUM_TRAINING_SAMPLES}" / TISSUE
SAVE_DIR = TEST_DIR / "Fake_HE_MultiTissueUnconditioned"


if __name__ == "__main__":
    generate(TEST_DIR / "PAM", SAVE_DIR, CHECKPOINT_DIR, TEST_EPOCH)
