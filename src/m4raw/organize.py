import sys
from pathlib import Path

from src.m4raw.loader import parse_name

# Moves the flat M4Raw folder into one folder per subject: folder/2022061001_T101.h5 -> folder/2022061001/...
# Usage: python -m src.m4raw.organize data/multicoil_train


def organize_by_subject(folder):
    for p in sorted(Path(folder).glob("*.h5")):
        study, _, _ = parse_name(p)
        (p.parent / study).mkdir(exist_ok=True)
        p.rename(p.parent / study / p.name)


if __name__ == "__main__":
    organize_by_subject(sys.argv[1])
