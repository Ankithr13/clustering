import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def visualize_clusters(data, labels):
    if data.shape[1] > 2:
        pca = PCA(n_components=2)
        data = pca.fit_transform(data)

    plt.figure(figsize=(8, 6))
    plt.scatter(data[:, 0], data[:, 1], c=labels, cmap="viridis")
    plt.title("Customer Segmentation using K-Means")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.colorbar(label="Cluster")
    plt.show()