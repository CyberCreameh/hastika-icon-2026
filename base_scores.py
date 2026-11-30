"""Score the archived Task A out-of-fold Hate probabilities on training data."""
import argparse
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="taskA_FINAL_OOF_PACKAGE.npz or its backup ZIP")
    args = parser.parse_args()
    source = args.package
    if source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            members = [n for n in archive.namelist() if Path(n).name == "taskA_FINAL_OOF_PACKAGE.npz"]
            if len(members) != 1:
                raise ValueError("Expected exactly one Task A OOF package in the archive.")
            source = BytesIO(archive.read(members[0]))
    with np.load(source, allow_pickle=False) as package:
        y = package["y"]
        for name in ("w050", "distil", "nb_combined", "nb_char", "nb_word", "champion_nested_meta"):
            predictions = package[name] >= 0.5
            print(f"{name:22s}  {f1_score(y, predictions, average='macro'):.6f}  "
                  f"{accuracy_score(y, predictions):.6f}")


if __name__ == "__main__":
    main()
