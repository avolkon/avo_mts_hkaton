#!/usr/bin/env python
"""Формирование рабочей выборки, silver-разметка и train/test split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.adapters import iter_raw_chunks, project_root  # noqa: E402
from src.data.silver_label import label_text  # noqa: E402
from src.data.split import assign_splits, save_split_manifest  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def build_context(dialog_df: pd.DataFrame, turn_idx: int, max_turns: int = 3) -> str:
    prior = dialog_df[dialog_df["turn_idx"] < turn_idx].tail(max_turns)
    parts = []
    for _, row in prior.iterrows():
        role = "C" if row["speaker"] == "client" else "A"
        parts.append(f"{role}: {row['text']}")
    return " ".join(parts)


def collect_messages(target: int, supp_quota: int, seed: int) -> pd.DataFrame:
    set_seed(seed)
    rng = pd.Series(range(10_000_000))  # placeholder
    del rng
    import random

    random.seed(seed)
    records: list[dict] = []

    def process_frame(frame: pd.DataFrame, max_dialogs: int | None) -> None:
        frame = frame[frame["text"].str.strip().astype(bool)]
        frame["turn_idx"] = frame.groupby("dialog_id").cumcount()
        dialog_ids = list(frame["dialog_id"].unique())
        if max_dialogs and len(dialog_ids) > max_dialogs:
            random.shuffle(dialog_ids)
            dialog_ids = set(dialog_ids[:max_dialogs])
            frame = frame[frame["dialog_id"].isin(dialog_ids)]
        for did, grp in frame.groupby("dialog_id"):
            grp = grp.sort_values("turn_idx")
            for _, row in grp.iterrows():
                if row["speaker"] != "client":
                    continue
                if len(row["text"].split()) < 2 and not row["text"].strip().startswith("("):
                    continue
                ctx = build_context(grp, int(row["turn_idx"]))
                records.append(
                    {
                        "msg_id": f"{did}_{row['turn_idx']}",
                        "dialog_id": did,
                        "turn_idx": int(row["turn_idx"]),
                        "speaker": row["speaker"],
                        "timestamp": row["timestamp"],
                        "text": row["text"],
                        "context": ctx,
                        "source_file": row["source_file"],
                    }
                )

    for chunk in iter_raw_chunks("SUPP"):
        process_frame(chunk, max_dialogs=None)
    supp_count = len(records)
    supp_take = min(supp_quota, supp_count)
    if supp_count > supp_take:
        records = random.sample(records, supp_take)

    main_target = max(0, target - len(records))
    main_buf: list[dict] = []
    mapping = __import__("src.data.adapters", fromlist=["load_mapping"]).load_mapping()
    main_path = project_root() / "data" / mapping["raw_files"]["MAIN"]
    # Первые ~900k строк: диалоги в файле сгруппированы по conversation_id
    main_frame = pd.read_csv(
        main_path,
        dtype=str,
        keep_default_na=False,
        nrows=900_000,
    ).rename(columns={"conversation_id": "dialog_id", "date_time": "timestamp"})
    main_frame["source_file"] = "MAIN"
    main_frame = main_frame[main_frame["text"].str.strip().astype(bool)]
    main_frame["turn_idx"] = main_frame.groupby("dialog_id").cumcount()
    dialog_ids = list(main_frame["dialog_id"].unique())
    random.shuffle(dialog_ids)
    for did in dialog_ids:
        if len(main_buf) >= main_target:
            break
        grp = main_frame[main_frame["dialog_id"] == did].sort_values("turn_idx")
        for _, row in grp.iterrows():
            if row["speaker"] != "client":
                continue
            if len(row["text"].split()) < 2:
                continue
            ctx = build_context(grp, int(row["turn_idx"]))
            main_buf.append(
                {
                    "msg_id": f"{did}_{row['turn_idx']}",
                    "dialog_id": did,
                    "turn_idx": int(row["turn_idx"]),
                    "speaker": row["speaker"],
                    "timestamp": row["timestamp"],
                    "text": row["text"],
                    "context": ctx,
                    "source_file": row["source_file"],
                }
            )

    if len(main_buf) > main_target:
        main_buf = random.sample(main_buf, main_target)
    records.extend(main_buf)
    return pd.DataFrame(records)


def apply_silver_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    labels = [label_text(t, c) for t, c in zip(df["text"], df["context"], strict=True)]
    out["intent"] = [l.intent for l in labels]
    out["sub_intent"] = [l.sub_intent for l in labels]
    out["sentiment"] = [l.sentiment for l in labels]
    out["urgency"] = [l.urgency for l in labels]
    out["entities"] = [l.entities for l in labels]
    out["label_source"] = [l.label_source for l in labels]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config()
    seed = int(cfg["SEED"])
    target = args.target or int(cfg["SAMPLE_SIZE"])

    print(f"Collecting ~{target} client messages (seed={seed})...")
    df = collect_messages(target=target, supp_quota=400, seed=seed)
    df = apply_silver_labels(df)
    test_frac = float(cfg["TEST_FRACTION"])
    df = assign_splits(df, test_fraction=test_frac, seed=seed)

    interim = project_root() / "data" / "interim"
    splits = project_root() / "data" / "splits"
    interim.mkdir(parents=True, exist_ok=True)
    splits.mkdir(parents=True, exist_ok=True)

    df.to_parquet(interim / "messages.parquet", index=False)
    df[df["split"] == "train"].to_parquet(interim / "train.parquet", index=False)
    df[df["split"] == "test"].to_parquet(interim / "test.parquet", index=False)

    test_labels = df[df["split"] == "test"][
        ["msg_id", "intent", "sub_intent", "sentiment", "urgency", "entities", "label_source"]
    ]
    test_labels.to_parquet(splits / "test_labels.parquet", index=False)
    save_split_manifest(df, splits / "split_manifest.json", seed)

    print(
        f"Done: {len(df)} messages, "
        f"train={(df['split']=='train').sum()}, test={(df['split']=='test').sum()}"
    )
    print(f"Intent distribution:\n{df['intent'].value_counts()}")


if __name__ == "__main__":
    main()