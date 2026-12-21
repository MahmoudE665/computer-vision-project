"""Write a manifest CSV for APTOS 2019 or the Kermany chest X-ray download."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Sequence


def aptos_rows(root: Path, min_grade: int = 1) -> list[dict]:
    """APTOS 2019: ``train.csv`` (id_code, diagnosis 0-4) and ``train_images/``.

    ``min_grade`` 1 means any retinopathy is abnormal; 2 means referable disease.
    """
    with (root / "train.csv").open(newline="", encoding="utf-8-sig") as handle:
        return [
            {
                "image": f"train_images/{row['id_code']}.png",
                "label": int(int(row["diagnosis"]) >= min_grade),
                "severity": row["diagnosis"],
            }
            for row in csv.DictReader(handle)
        ]


def cxr_patient_id(name: str, label_folder: str) -> str:
    """Best-effort patient ID from Kermany file names."""
    match = re.match(r"(person\d+)_", name) or re.search(r"(IM-\d+)", name)
    prefix = match.group(1) if match else Path(name).stem
    if name.startswith("NORMAL2"):
        prefix = f"NORMAL2-{prefix}"
    return f"{label_folder}-{prefix}"


def cxr_rows(root: Path) -> list[dict]:
    """Chest X-Ray Pneumonia: ``{train,val,test}/{NORMAL,PNEUMONIA}``.

    The official test folder stays as the test split. The tiny official
    validation folder is pooled with train and split again by patient. A patient
    also found in the test folder is kept out of train and validation.
    """
    rows = []
    for folder in ("train", "val", "test"):
        for label, label_folder in enumerate(("NORMAL", "PNEUMONIA")):
            for path in sorted((root / folder / label_folder).glob("*.jp*g")):
                subtype = "normal"
                if label:
                    subtype = "bacteria" if "bacteria" in path.name else "virus"
                rows.append(
                    {
                        "image": path.relative_to(root).as_posix(),
                        "label": label,
                        "subtype": subtype,
                        "patient_id": cxr_patient_id(path.name, label_folder),
                        "split": "test" if folder == "test" else "",
                    }
                )
    test_patients = {r["patient_id"] for r in rows if r["split"] == "test"}
    return [r for r in rows if r["split"] == "test" or r["patient_id"] not in test_patients]


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("aptos", "cxr"))
    parser.add_argument("root", type=Path, help="folder holding the downloaded data")
    parser.add_argument("--min-grade", type=int, default=1, choices=(1, 2, 3, 4))
    args = parser.parse_args(argv)
    rows = (
        aptos_rows(args.root, args.min_grade) if args.dataset == "aptos" else cxr_rows(args.root)
    )
    if not rows:
        parser.error(f"No images found under {args.root}")
    out = args.root / "manifest.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
