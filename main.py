import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)
import seaborn as sns


# read data
df = pd.read_csv('features_30_sec.csv')
X = df.drop(columns=['filename', 'length', 'label'])
y = df['label']


# split data with stratification
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)


# scaling and reduction
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)


# PCA
pca = PCA(n_components=0.95, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_val_pca = pca.transform(X_val_scaled)
X_test_pca = pca.transform(X_test_scaled)


# k-means clustering
kmeans = KMeans(n_clusters=10, random_state=42, n_init=10)
kmeans.fit(X_train_pca)
train_clusters = kmeans.labels_
centroids = kmeans.cluster_centers_
wcss = kmeans.inertia_ # within cluster sum of centroids


val_clusters = kmeans.predict(X_val_pca) # returns nearest cluster's id
test_clusters = kmeans.predict(X_test_pca)


# validation

k_values = [10, 15, 20, 30, 40, 50, 75, 100, 150]
val_accuracies = []
val_f1s = []
best_val_acc = -1.0
best_k = 10
best_model = None
best_cluster_to_label = None

for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    train_clusters = kmeans.fit_predict(X_train_pca) # fit predict returns all assignments

    cluster_to_label = {}
    for c in range(k):
        labels_in_c = y_train[train_clusters == c]
        if len(labels_in_c) > 0:
            cluster_to_label[c] = Counter(labels_in_c).most_common(1)[0][0]

    # predict and convert cluster ids to labels
    val_clusters = kmeans.predict(X_val_pca)
    fallback_label = y_train.mode()[0]
    y_val_pred = [cluster_to_label.get(c, fallback_label) for c in val_clusters]

    # evaluate score on validation set
    acc = accuracy_score(y_val, y_val_pred)
    f1 = f1_score(y_val, y_val_pred, average='macro', zero_division=0)
    val_accuracies.append(acc)
    val_f1s.append(f1)

    print(f"k={k:3d} | Val Acc: {acc:.4f} | Val Macro-F1: {f1:.4f}")

    if acc > best_val_acc:
        best_val_acc = acc
        best_k = k
        best_model = kmeans
        best_cluster_to_label = cluster_to_label



# print(f"\nBest k = {best_k} with Validation Accuracy = {best_val_acc:.4f}")

# # 1. Plot the validation tuning curve (justifies why you picked best_k)
# plt.figure(figsize=(8, 4))
# plt.plot(k_values, val_accuracies, marker="o", label="Val Accuracy")
# plt.plot(k_values, val_f1s, marker="s", label="Val Macro-F1")
# plt.axvline(best_k, color="red", linestyle="--", label=f"Best k={best_k}")
# plt.xlabel("Number of Clusters (k)")
# plt.ylabel("Score")
# plt.title("K-Means Validation Performance vs. k")
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.show()

# # 2. Final single evaluation on the untouched test set
# test_clusters = best_model.predict(X_test_pca)
# y_test_pred = [best_cluster_to_label.get(c, fallback_label) for c in test_clusters]

# print(f"Final Test Accuracy:  {accuracy_score(y_test, y_test_pred):.4f}")
# print(f"Final Test Precision: {precision_score(y_test, y_test_pred, average='macro', zero_division=0):.4f}")
# print(f"Final Test Recall:    {recall_score(y_test, y_test_pred, average='macro', zero_division=0):.4f}")
# print(f"Final Test Macro-F1:  {f1_score(y_test, y_test_pred, average='macro', zero_division=0):.4f}")
# print("\nClassification Report (Test Set):")
# print(classification_report(y_test, y_test_pred, zero_division=0))

# # 3. Confusion Matrix heatmap on the test set
# cm_test = confusion_matrix(y_test, y_test_pred)
# plt.figure(figsize=(10, 8))
# sns.heatmap(
#     cm_test,
#     annot=True,
#     fmt="d",
#     cmap="Blues",
#     xticklabels=sorted(y_train.unique()),
#     yticklabels=sorted(y_train.unique()),
# )
# plt.xlabel("Predicted Genre")
# plt.ylabel("True Genre")
# plt.title(f"K-Means Confusion Matrix (Test Set, k={best_k})")
# plt.tight_layout()
# plt.show()


nn = NearestNeighbors(n_neighbors=5).fit(X_train_pca)
distances, _ = nn.kneighbors(X_train_pca)
k_dist = np.sort(distances[:, -1])

eps_values = np.linspace(k_dist.min() * 1.1, np.percentile(k_dist, 95), 10)
min_samples_values = [3, 5, 7, 10]

for ms in min_samples_values:
    for eps in eps_values:
        dbscan = DBSCAN(eps=eps, min_samples=ms)
        train_clusters = dbscan.fit_predict(X_val_pca)

        if dbscan.core_sample_indices_ == 0:
            continue

        cluster_to_label = {}
        for c in set(train_clusters): # we iterate over the set because we don't know k beforehand
            if c == -1:
                continue

            labels_in_c = y_train[train_clusters == c]
            if len(labels_in_c) > 0:
                cluster_to_label[c] = Counter(labels_in_c).most_common(1)[0][0]

        knn = KNeighborsClassifier(n_neighbors=1)
        knn.fit(dbscan.components_, train_clusters[dbscan.core_sample_indices_])

        val_clusters = knn.predict(X_val_pca)
        y_val_pred = [cluster_to_label.get(c, fallback_label) for c in val_clusters]


        acc = accuracy_score(y_val, y_val_pred)
        f1 = f1_score(y_val, y_val_pred, average="macro", zero_division=0)
        n_clusters = len(cluster_to_label)
        noise_ratio = np.mean(train_clusters == -1)

        print(f"ms={ms:2d} | eps={eps:.2f} | clusters={n_clusters:2d} | noise={noise_ratio:.1%} | Val Acc: {acc:.4f} | Macro-F1: {f1:.4f}")

        if acc > best_val_acc:
            best_val_acc = acc
            best_params = (eps, ms)
            best_predictor = knn
            best_cluster_to_label = cluster_to_label


print(f"\nBest DBSCAN: eps={best_params[0]:.2f}, min_samples={best_params[1]} | Val Acc={best_val_acc:.4f}")