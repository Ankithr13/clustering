from sklearn.preprocessing import StandardScaler
import pandas as pd

def preprocess_data(df: pd.DataFrame):
    df = df.dropna()
    scaler = StandardScaler()
    return scaler.fit_transform(df)
