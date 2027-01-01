from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "Data" / "NewTissueData"
BASE = ROOT / "checkpoints"


def validate_tissue(tissue):
    if tissue not in ("intestine", "liver"):
        raise ValueError("Set TISSUE to 'intestine' or 'liver'.")


def checkpoint_dir(tissue):
    validate_tissue(tissue)
    return ROOT / f"checkpoints_finetune_3_{tissue}"
