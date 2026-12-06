"""Адаптер CSV-корпуса к канонической схеме сообщений."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_mapping() -> dict:
    path = project_root() / "configs" / "data_mapping.yaml"
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def iter_raw_chunks(
    source_file: str,
    chunksize: int = 100_000,
) -> pd.DataFrame:
    mapping = load_mapping()
    root = project_root()
    fname = mapping["raw_files"][source_file]
    path = root / "data" / fname
    for chunk in pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        chunksize=chunksize,
    ):
        chunk = chunk.rename(
            columns={
                "conversation_id": "dialog_id",
                "date_time": "timestamp",
            }
        )
        chunk["source_file"] = source_file
        yield chunk


def load_canonical_sample(paths: list[Path] | None = None) -> pd.DataFrame:
    if paths:
        frames = [pd.read_parquet(p) for p in paths]
        return pd.concat(frames, ignore_index=True)
    interim = project_root() / "data" / "interim" / "messages.parquet"
    if interim.exists():
        return pd.read_parquet(interim)
    raise FileNotFoundError("Run scripts/prepare_data.py first")