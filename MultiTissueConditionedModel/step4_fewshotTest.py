from pathlib import Path

from inference import generate
from tissues import DATA, checkpoint_dir


# Edit these settings before running the script.
TISSUE = "intestine"  # intestine, liver
TEST_EPOCH = None  # None loads best, or set a saved epoch number
OUTPUT_DIR = None  # Optional custom output folder


if __name__ == "__main__":
    checkpoint = checkpoint_dir(TISSUE)
    output = DATA / "test_data" / TISSUE / "Fake_HE_MultiTissueConditioned"
    suffix = "best" if TEST_EPOCH is None else f"epoch{TEST_EPOCH}"
    if TEST_EPOCH is not None:
        output /= suffix
    print(f"Loading {suffix} from {checkpoint}")
    generate(TISSUE, checkpoint, Path(OUTPUT_DIR) if OUTPUT_DIR else output, suffix=suffix)
