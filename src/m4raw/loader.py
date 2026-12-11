import re
from collections import defaultdict
from pathlib import Path

import h5py
import torch

from src.scan import Scan, Subject

# One M4Raw file = one subject, contrast and repetition: {split}/{study}/{study}_{contrast}{repetition}.h5 (organize.py),
# e.g. 2022061001_T102.h5 = T1, repetition 2. kspace (slices, coils, H, W) complex64, centered, phase encode along W,
# the W edges zero (not acquired). Loaded exactly as stored. The _cc folders (coil_combine.py) load the same way as
# 1-coil scans.


def parse_name(path):
    study, contrast, repetition = re.fullmatch(r"(\d+)_(T1|T2|FLAIR)(\d\d)\.h5", Path(path).name).groups()
    return study, contrast, int(repetition)


def load_file(path):
    with h5py.File(path, "r") as f:
        return torch.from_numpy(f["kspace"][()]), f.attrs["patient_id"]


def load_scan(paths):
    # all repetition files of one study + contrast
    paths = sorted(paths, key=lambda p: parse_name(p)[2])
    study, contrast, _ = parse_name(paths[0])
    assert [parse_name(p)[2] for p in paths] == list(range(1, len(paths) + 1))
    kspaces, patient_ids = zip(*[load_file(p) for p in paths])
    assert len(set(patient_ids)) == 1
    return Scan(kspace=torch.stack(kspaces), study=study, contrast=contrast, patient_id=patient_ids[0])


def load_subject(path):
    groups = defaultdict(list)
    for p in sorted(Path(path).glob("*.h5")):
        groups[parse_name(p)[1]].append(p)
    scans = {contrast: load_scan(ps) for contrast, ps in groups.items()}
    assert len({s.patient_id for s in scans.values()}) == 1
    first = next(iter(scans.values()))
    return Subject(study=first.study, patient_id=first.patient_id, scans=scans)


def load_folder(path):
    # all Scans of all subject folders, in memory
    return [scan for d in sorted(Path(path).iterdir()) for scan in load_subject(d).scans.values()]
