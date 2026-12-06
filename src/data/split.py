"""Групповое разбиение выборки без утечки между диалогами."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.utils.seed import set_seed


def make_group_id(dialog_id: str, text: str) -> str:
    norm = " ".join(text.lower().split())[:200]
    h = hashlib.sha256(norm.encode()).hexdigest()[:16]
    return f"{dialog_id}_{h}"


def assign_splits(df: pd.DataFrame, test_fraction: float = 0.18, seed: int = 42) -> pd.DataFrame:
    set_seed(seed)
    out = df.copy()
    out["group_id"] = [
        make_group_id(d, t) for d, t in zip(out["dialog_id"], out["text"], strict=True)
    ]
    # Одна группа на диалог для split (диалог целиком в одном сплите)
    dialog_intent = out.groupby("dialog_id")["intent"].agg(lambda s: s.mode().iloc[0])
    dialog_group = out["dialog_id"].unique()
    y = [dialog_intent[d] for d in dialog_group]
    groups = list(dialog_group)

    n_splits = max(2, int(round(1 / test_fraction)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(X=groups, y=y, groups=groups))
    test_dialogs = {groups[i] for i in test_idx}
    train_dialogs = {groups[i] for i in train_idx}

    out["split"] = out["dialog_id"].apply(lambda d: "test" if d in test_dialogs else "train")

    train_part = out[out["split"] == "train"]
    tr_ids = train_part["dialog_id"].unique()
    tr_y = train_part.groupby("dialog_id")["intent"].first().reindex(tr_ids).tolist()
    sgkf_dev = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = {}
    for fold, (tr, va) in enumerate(sgkf_dev.split(tr_ids, tr_y, groups=tr_ids)):
        for i in va:
            folds[tr_ids[i]] = fold
    out["fold"] = out.apply(
        lambda row: folds.get(row["dialog_id"], 0) if row["split"] == "train" else -1,
        axis=1,
    )
    return out


def save_split_manifest(df: pd.DataFrame, path: Path, seed: int) -> None:
    manifest = {
        "seed": seed,
        "n_messages": len(df),
        "n_test": int((df["split"] == "test").sum()),
        "n_train": int((df["split"] == "train").sum()),
        "dialog_ids_test": sorted(df.loc[df["split"] == "test", "dialog_id"].unique().tolist()),
    }
    raw = json.dumps(manifest, sort_keys=True).encode()
    manifest["sha256"] = hashlib.sha256(raw).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)