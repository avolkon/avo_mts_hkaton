import pandas as pd


def test_no_dialog_leakage_between_splits():
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    df = pd.read_parquet(root / "data" / "interim" / "messages.parquet")
    tr = set(df.loc[df["split"] == "train", "dialog_id"])
    te = set(df.loc[df["split"] == "test", "dialog_id"])
    assert tr.isdisjoint(te)