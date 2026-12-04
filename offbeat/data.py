"""Prepare the PTB-XL diagnostic-superclass benchmark.

Reads the 100 Hz PTB-XL release, maps diagnostic SCP statements to the five
superclasses and splits records by ``strat_fold`` (1-8 training, 9 validation,
10 test). For each split the output directory holds ``{split}_signals.npy``
(float32 millivolts, records x 12 leads x 1000 samples) and
``{split}_metadata.npz`` (labels, patient and ECG IDs, age, sex, noise flags).
``normalization.npz`` holds per-lead statistics from the training split only.
"""
import argparse
import ast
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import wfdb

LABELS = ("NORM", "MI", "STTC", "CD", "HYP")
LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
SAMPLE_RATE = 100
SAMPLES = 1000
SPLITS = {"train": tuple(range(1, 9)), "validation": (9,), "test": (10,)}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def age_years(value):
    age = float(value) if value else np.nan
    # PTB-XL uses an age of 300 for records from people over 89.
    return 90.0 if age >= 300 else age


def load_metadata(root):
    """Return ``(records, excluded)`` grouped by split.

    ``records[split]`` lists ``(row, target)`` pairs, where ``target`` is a 0/1 list
    in ``LABELS`` order. ``excluded[split]`` counts records with no diagnostic
    statement that maps to a superclass.
    """
    # Diagnostic SCP statement -> superclass.
    mapping = {
        row[""]: row["diagnostic_class"]
        for row in read_csv(root / "scp_statements.csv")
        if row["diagnostic"] == "1.0" and row["diagnostic_class"] in LABELS
    }
    records = {split: [] for split in SPLITS}
    patient_folds = {}
    excluded = dict.fromkeys(SPLITS, 0)
    for row in read_csv(root / "ptbxl_database.csv"):
        fold = int(row["strat_fold"])
        split = next(name for name, folds in SPLITS.items() if fold in folds)
        patient = int(float(row["patient_id"]))
        # The official folds are patient-disjoint. Fail loudly if that ever breaks.
        if patient_folds.setdefault(patient, fold) != fold:
            raise ValueError(f"Patient {patient} appears in multiple folds")
        # A listed statement counts whatever its likelihood: 0 can mean "unknown".
        codes = ast.literal_eval(row["scp_codes"])
        classes = {mapping[code] for code in codes if code in mapping}
        if not classes:
            excluded[split] += 1
            continue
        records[split].append((row, [int(label in classes) for label in LABELS]))
    return records, excluded


def read_signal(path):
    """Read one record as a (12, 1000) array in millivolts, in ``LEADS`` order."""
    signal, info = wfdb.rdsamp(str(path), return_res=32)
    indices = [tuple(lead.upper() for lead in info["sig_name"]).index(lead) for lead in LEADS]
    if info["fs"] != SAMPLE_RATE or signal.shape != (SAMPLES, len(LEADS)):
        raise ValueError(f"Unexpected sampling rate or waveform shape in {path}")
    if any(info["units"][index].lower() != "mv" for index in indices):
        raise ValueError(f"Expected millivolts in {path}")
    signal = signal[:, indices].T
    if not np.isfinite(signal).all():
        raise ValueError(f"Non-finite waveform in {path}")
    return signal


def prepare(root, output):
    records, excluded = load_metadata(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory or reuse {output}")
    stats = {}
    # Build everything in a staging directory and rename it into place at the end,
    # so an interrupted run never leaves a partial dataset behind.
    with TemporaryDirectory(dir=output.parent) as staging:
        target = Path(staging) / "prepared"
        target.mkdir()
        for split, rows in records.items():
            # Waveforms are written straight to disk rather than held in memory.
            signals = np.lib.format.open_memmap(
                target / f"{split}_signals.npy", mode="w+", dtype=np.float32,
                shape=(len(rows), len(LEADS), SAMPLES),
            )
            labels = np.asarray([target_labels for _, target_labels in rows], dtype=np.float32)
            metadata = [row for row, _ in rows]
            for i, row in enumerate(metadata):
                signals[i] = read_signal(root / row["filename_lr"])
            signals.flush()
            if split == "train":
                # Per-lead statistics pooled over records and time. The variance is
                # E[x^2] - mean^2 in float64, summed chunk by chunk so the memory-mapped
                # split is never loaded whole.
                mean = signals.mean(axis=(0, 2), dtype=np.float64)
                squares = sum(np.square(chunk, dtype=np.float64).sum(axis=(0, 2))
                              for chunk in np.array_split(signals, 64))
                std = np.sqrt(np.maximum(squares / (len(signals) * SAMPLES) - mean**2, 1e-12))
                np.savez(target / "normalization.npz", mean=mean.astype("f"), std=std.astype("f"))
            del signals
            patients = np.asarray([int(float(r["patient_id"])) for r in metadata])
            np.savez(target / f"{split}_metadata.npz", labels=labels, patients=patients,
                     ecg_ids=[int(r["ecg_id"]) for r in metadata],
                     ages=[age_years(r["age"]) for r in metadata],
                     sexes=[int(r["sex"]) if r["sex"] else -1 for r in metadata],
                     noise_flags=[any(r[field].strip() for field in
                                      ("static_noise", "burst_noise", "baseline_drift",
                                       "electrodes_problems")) for r in metadata])
            stats[split] = {
                "records": len(rows), "patients": int(len(np.unique(patients))),
                "excluded_without_diagnostic_superclass": excluded[split],
                "multilabel_records": int((labels.sum(1) > 1).sum()),
                "positives": dict(zip(LABELS, labels.sum(0).astype(int).tolist())),
            }
            print(split, stats[split], flush=True)
        (target / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
        target.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()
    prepare(args.root, args.output)
