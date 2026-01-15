import pandas as pd
import os

def load_csv(filepath: str) -> pd.DataFrame:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    if not filepath.lower().endswith(".csv"):
        raise ValueError("Only CSV files are supported")

    df = pd.read_csv(filepath)
    return df