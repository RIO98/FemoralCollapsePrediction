"""Leakage-free patient-level K-fold splitter for bilateral hip cohorts.

Groups all samples belonging to the same patient using exact patient IDs
(never substring prefix matching) and asserts zero overlap across train,
validation, and test sets for every fold.
"""

import argparse
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


_SIDE_SUFFIX_RE = re.compile(r"_(?:L|R|left|right)$", re.IGNORECASE)


def extract_patient_id(sample_id: str) -> str:
    """Derive exact patient ID from a sample identifier.

    Strips a single trailing laterality suffix (e.g., ``_L``, ``_R``,
    ``_left``, ``_right``) while keeping the numeric patient token intact so
    ``M_1_L`` and ``M_10_L`` map to distinct patients ``M_1`` and ``M_10``.
    """
    sample_id = str(sample_id).strip()
    if not sample_id:
        raise ValueError("Sample ID must be non-empty.")
    return _SIDE_SUFFIX_RE.sub("", sample_id)


def build_patient_folds(
    sample_ids: Sequence[str],
    patient_ids: Sequence[str] | None = None,
    n_folds: int = 5,
    val_ratio: float = 0.15,
    seed: int = 0,
) -> List[Tuple[List[str], List[str], List[str]]]:
    """Create disjoint patient-level K-fold (train, valid, test) sample lists."""
    import random

    if n_folds < 2:
        raise ValueError("n_folds must be >= 2.")
    if not (0.0 < val_ratio < 0.5):
        raise ValueError("val_ratio must be strictly between 0.0 and 0.5.")

    cleaned_samples = [str(s).strip() for s in sample_ids]
    if len(set(cleaned_samples)) != len(cleaned_samples):
        raise ValueError("Duplicate sample IDs detected.")

    if patient_ids is None:
        cleaned_patients = [extract_patient_id(s) for s in cleaned_samples]
    else:
        if len(patient_ids) != len(cleaned_samples):
            raise ValueError("patient_ids length must match sample_ids length.")
        cleaned_patients = [str(p).strip() for p in patient_ids]

    groups: Dict[str, List[str]] = defaultdict(list)
    for sid, pid in zip(cleaned_samples, cleaned_patients):
        groups[pid].append(sid)

    unique_patients = sorted(groups.keys())
    if len(unique_patients) < n_folds + 1:
        raise ValueError(
            f"Need at least {n_folds + 1} unique patients for {n_folds}-fold split with validation; "
            f"got {len(unique_patients)}."
        )

    rng = random.Random(seed)
    rng.shuffle(unique_patients)

    # Distribute patients across folds as evenly as possible.
    chunks: List[List[str]] = [[] for _ in range(n_folds)]
    for idx, pid in enumerate(unique_patients):
        chunks[idx % n_folds].append(pid)

    folds: List[Tuple[List[str], List[str], List[str]]] = []
    for fold_idx in range(n_folds):
        test_pats = set(chunks[fold_idx])
        remaining = [pid for i, ch in enumerate(chunks) if i != fold_idx for pid in ch]
        rng_fold = random.Random(seed * 1009 + fold_idx)
        rng_fold.shuffle(remaining)

        n_val = max(1, round(len(remaining) * val_ratio))
        val_pats = set(remaining[:n_val])
        train_pats = set(remaining[n_val:])

        # Strict patient-level disjointness checks.
        if not (train_pats.isdisjoint(val_pats) and train_pats.isdisjoint(test_pats) and val_pats.isdisjoint(test_pats)):
            raise AssertionError(f"Patient overlap detected in fold {fold_idx + 1}.")

        train_ids = sorted(sid for pid in train_pats for sid in groups[pid])
        val_ids = sorted(sid for pid in val_pats for sid in groups[pid])
        test_ids = sorted(sid for pid in test_pats for sid in groups[pid])

        # Strict sample-level disjointness checks.
        s_tr, s_va, s_te = set(train_ids), set(val_ids), set(test_ids)
        if not (s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)):
            raise AssertionError(f"Sample overlap detected in fold {fold_idx + 1}.")

        folds.append((train_ids, val_ids, test_ids))

    return folds


def _write_list(path: Path, items: Sequence[str]) -> None:
    path.write_text("\n".join(items) + ("\n" if items else ""), encoding="utf-8")


def main() -> None:
    import pandas as pd

    parser = argparse.ArgumentParser(description="Create leakage-free patient-level K-fold CV splits.")
    parser.add_argument("--tabular_data_path", type=str, required=True, help="Path to clinical Excel (.xlsx) or CSV file.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory where fold1..foldK splits are written.")
    parser.add_argument("--id_col", type=str, default=None, help="Sample ID column name (defaults to index column 0).")
    parser.add_argument("--patient_col", type=str, default=None, help="Optional explicit patient ID column name.")
    parser.add_argument("--n_folds", type=int, default=5, help="Number of cross-validation folds.")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="Fraction of non-test patients used for validation.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducible splitting.")
    args = parser.parse_args()

    src = Path(args.tabular_data_path)
    if src.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(src, index_col=0 if args.id_col is None else None)
    else:
        df = pd.read_csv(src, index_col=0 if args.id_col is None else None)

    sample_ids = df[args.id_col].astype(str).tolist() if args.id_col else df.index.astype(str).tolist()
    patient_ids = df[args.patient_col].astype(str).tolist() if args.patient_col else None

    folds = build_patient_folds(
        sample_ids=sample_ids,
        patient_ids=patient_ids,
        n_folds=args.n_folds,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    out_root = Path(args.output_dir)
    for idx, (train_ids, val_ids, test_ids) in enumerate(folds, start=1):
        fold_dir = out_root / f"fold{idx}"
        os.makedirs(fold_dir, exist_ok=True)
        _write_list(fold_dir / "train.txt", train_ids)
        _write_list(fold_dir / "valid.txt", val_ids)
        _write_list(fold_dir / "test.txt", test_ids)
        print(f"Fold {idx}: train={len(train_ids)}, valid={len(val_ids)}, test={len(test_ids)}")


if __name__ == "__main__":
    main()
