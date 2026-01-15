import sys
from data_loader import load_csv
from data_inspector import inspect_dataset
from preprocessing import preprocess_data
from feature_engineering import engineer_features
from clustering import run_kmeans
from visualization import visualize_clusters

def main():
    if len(sys.argv) < 2:
        print("Usage: python src/main.py <path_to_csv>")
        sys.exit(1)

    filepath = sys.argv[1]

    df = load_csv(filepath)
    numeric_df = inspect_dataset(df)
    engineered_df = engineer_features(numeric_df)
    processed_data = preprocess_data(engineered_df)
    labels = run_kmeans(processed_data)
    visualize_clusters(processed_data, labels)

if __name__ == "__main__":
    main()