from pathlib import Path

from inference import generate
from tissues import validate_tissue, BASE, DATA


# Edit these settings before running the script.
TISSUE = "intestine"  # "intestine" or "liver"
OUTPUT_DIR = None  # Optional custom output folder

if __name__ == "__main__":
    validate_tissue(TISSUE)
    output = DATA / "test_data" / TISSUE / "Fake_HE_StyleTransfer"
    generate(TISSUE, BASE, Path(OUTPUT_DIR) if OUTPUT_DIR else output, styles=True)
