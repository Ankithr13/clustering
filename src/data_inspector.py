import pandas as pd

def inspect_dataset(df: pd.DataFrame) -> pd.DataFrame:
    numeric_df = df.select_dtypes(include=["int64", "float64"])

    if numeric_df.shape[1] < 2:
        raise ValueError(
            "At least two numeric columns are required for clustering."
        )

    return numeric_df