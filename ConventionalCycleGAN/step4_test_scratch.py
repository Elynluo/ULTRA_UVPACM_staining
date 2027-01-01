from pathlib import Path

from inference import generate

TISSUE = "intestine"
TEST_EPOCH = "best"  # Or a saved epoch number
MODEL_DIR = Path(__file__).resolve().parent
TEST_DIR = MODEL_DIR.parent / "Data" / "NewTissueData" / "test_data" / TISSUE
CHECKPOINT_DIR = MODEL_DIR / "checkpoints_singleTissue" / TISSUE
SAVE_DIR = TEST_DIR / "Fake_HE_SingleTissue"


if __name__ == "__main__":
    generate(TEST_DIR / "PAM", SAVE_DIR, CHECKPOINT_DIR, TEST_EPOCH)
