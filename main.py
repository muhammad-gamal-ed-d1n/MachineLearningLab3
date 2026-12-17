import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.linear_model import LogisticRegression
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
import os


# create folder for report plots
os.makedirs('plots', exist_ok=True)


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


print(f"\nBest k = {best_k} with Validation Accuracy = {best_val_acc:.4f}")

# 1. Plot the validation tuning curve (justifies why you picked best_k)
plt.figure(figsize=(8, 4))
plt.plot(k_values, val_accuracies, marker="o", label="Val Accuracy")
plt.plot(k_values, val_f1s, marker="s", label="Val Macro-F1")
plt.axvline(best_k, color="red", linestyle="--", label=f"Best k={best_k}")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Score")
plt.title("K-Means Validation Performance vs. k")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("plots/01_kmeans_val_curve.png", dpi=300)
plt.close()

# 2. Final single evaluation on the untouched test set
test_clusters = best_model.predict(X_test_pca)
y_test_pred = [best_cluster_to_label.get(c, fallback_label) for c in test_clusters]

# store kmeans metrics for final comparison plot
km_test_acc = accuracy_score(y_test, y_test_pred)
km_test_prec = precision_score(y_test, y_test_pred, average='macro', zero_division=0)
km_test_rec = recall_score(y_test, y_test_pred, average='macro', zero_division=0)
km_test_f1 = f1_score(y_test, y_test_pred, average='macro', zero_division=0)

print(f"Final Test Accuracy:  {km_test_acc:.4f}")
print(f"Final Test Precision: {km_test_prec:.4f}")
print(f"Final Test Recall:    {km_test_rec:.4f}")
print(f"Final Test Macro-F1:  {km_test_f1:.4f}")
print("\nClassification Report (Test Set):")
print(classification_report(y_test, y_test_pred, zero_division=0))

# 3. Confusion Matrix heatmap on the test set
cm_test = confusion_matrix(y_test, y_test_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm_test,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=sorted(y_train.unique()),
    yticklabels=sorted(y_train.unique()),
)
plt.xlabel("Predicted Genre")
plt.ylabel("True Genre")
plt.title(f"K-Means Confusion Matrix (Test Set, k={best_k})")
plt.tight_layout()
plt.savefig("plots/02_kmeans_confusion_matrix.png", dpi=300)
plt.close()


nn = NearestNeighbors(n_neighbors=5).fit(X_train_pca)
distances, _ = nn.kneighbors(X_train_pca)
k_dist = np.sort(distances[:, -1])

# save k-distance plot
plt.figure(figsize=(8, 4))
plt.plot(k_dist)
plt.axhline(np.percentile(k_dist, 95), color="red", linestyle="--", label="95th percentile")
plt.xlabel("Training Points (sorted)")
plt.ylabel("Distance to 5th Nearest Neighbor")
plt.title("DBSCAN k-Distance Plot (k=5)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("plots/03_dbscan_k_distance.png", dpi=300)
plt.close()

eps_values = np.linspace(k_dist.min() * 1.1, np.percentile(k_dist, 95), 10)
min_samples_values = [3, 5, 7, 10]

# grid to store dbscan val accuracies for heatmap
dbscan_acc_grid = np.full((len(min_samples_values), len(eps_values)), np.nan)

best_val_acc = -1.0
best_params = None
best_predictor = None
best_cluster_to_label = None

for i, ms in enumerate(min_samples_values):
    for j, eps in enumerate(eps_values):
        dbscan = DBSCAN(eps=eps, min_samples=ms)
        train_clusters = dbscan.fit_predict(X_train_pca)

        if len(dbscan.core_sample_indices_) == 0:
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
        dbscan_acc_grid[i, j] = acc

        print(f"ms={ms:2d} | eps={eps:.2f} | clusters={n_clusters:2d} | noise={noise_ratio:.1%} | Val Acc: {acc:.4f} | Macro-F1: {f1:.4f}")

        if acc > best_val_acc:
            best_val_acc = acc
            best_params = (eps, ms)
            best_predictor = knn
            best_cluster_to_label = cluster_to_label


print(f"\nBest DBSCAN: eps={best_params[0]:.2f}, min_samples={best_params[1]} | Val Acc={best_val_acc:.4f}")

# save dbscan validation heatmap
plt.figure(figsize=(10, 5))
sns.heatmap(
    dbscan_acc_grid,
    annot=True,
    fmt=".3f",
    cmap="YlGnBu",
    xticklabels=[f"{e:.2f}" for e in eps_values],
    yticklabels=min_samples_values,
)
plt.xlabel("eps")
plt.ylabel("min_samples")
plt.title("DBSCAN Validation Accuracy Grid Search")
plt.tight_layout()
plt.savefig("plots/04_dbscan_val_heatmap.png", dpi=300)
plt.close()

# final dbscan test evaluation
dbscan_test_clusters = best_predictor.predict(X_test_pca)
y_test_pred_dbscan = [best_cluster_to_label.get(c, fallback_label) for c in dbscan_test_clusters]

db_test_acc = accuracy_score(y_test, y_test_pred_dbscan)
db_test_prec = precision_score(y_test, y_test_pred_dbscan, average='macro', zero_division=0)
db_test_rec = recall_score(y_test, y_test_pred_dbscan, average='macro', zero_division=0)
db_test_f1 = f1_score(y_test, y_test_pred_dbscan, average='macro', zero_division=0)

print(f"\nDBSCAN Final Test Accuracy:  {db_test_acc:.4f}")
print(f"DBSCAN Final Test Precision: {db_test_prec:.4f}")
print(f"DBSCAN Final Test Recall:    {db_test_rec:.4f}")
print(f"DBSCAN Final Test Macro-F1:  {db_test_f1:.4f}")
print("\nClassification Report (DBSCAN Test Set):")
print(classification_report(y_test, y_test_pred_dbscan, zero_division=0))

# save dbscan confusion matrix
cm_dbscan = confusion_matrix(y_test, y_test_pred_dbscan)
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm_dbscan,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=sorted(y_train.unique()),
    yticklabels=sorted(y_train.unique()),
)
plt.xlabel("Predicted Genre")
plt.ylabel("True Genre")
plt.title(f"DBSCAN Confusion Matrix (Test Set, eps={best_params[0]:.2f}, ms={best_params[1]})")
plt.tight_layout()
plt.savefig("plots/05_dbscan_confusion_matrix.png", dpi=300)
plt.close()


# softmax regression (multinomial logistic regression)
softmax = LogisticRegression(max_iter=1000, random_state=42)
softmax.fit(X_train_scaled, y_train)

# final softmax test evaluation
y_test_pred_sm = softmax.predict(X_test_scaled)

sm_test_acc = accuracy_score(y_test, y_test_pred_sm)
sm_test_prec = precision_score(y_test, y_test_pred_sm, average='macro', zero_division=0)
sm_test_rec = recall_score(y_test, y_test_pred_sm, average='macro', zero_division=0)
sm_test_f1 = f1_score(y_test, y_test_pred_sm, average='macro', zero_division=0)

print(f"\nSoftmax Regression Final Test Accuracy:  {sm_test_acc:.4f}")
print(f"Softmax Regression Final Test Precision: {sm_test_prec:.4f}")
print(f"Softmax Regression Final Test Recall:    {sm_test_rec:.4f}")
print(f"Softmax Regression Final Test Macro-F1:  {sm_test_f1:.4f}")
print("\nClassification Report (Softmax Regression Test Set):")
print(classification_report(y_test, y_test_pred_sm, zero_division=0))

# save softmax confusion matrix
cm_sm = confusion_matrix(y_test, y_test_pred_sm)
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm_sm,
    annot=True,
    fmt="d",
    cmap="Oranges",
    xticklabels=sorted(y_train.unique()),
    yticklabels=sorted(y_train.unique()),
)
plt.xlabel("Predicted Genre")
plt.ylabel("True Genre")
plt.title("Softmax Regression Confusion Matrix (Test Set)")
plt.tight_layout()
plt.savefig("plots/06_softmax_confusion_matrix.png", dpi=300)
plt.close()


# save clustering comparison bar chart (kmeans vs dbscan)
metrics = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
kmeans_scores = [km_test_acc, km_test_prec, km_test_rec, km_test_f1]
dbscan_scores = [db_test_acc, db_test_prec, db_test_rec, db_test_f1]
sm_scores = [sm_test_acc, sm_test_prec, sm_test_rec, sm_test_f1]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(8, 5))
bars1 = plt.bar(x - width / 2, kmeans_scores, width, label=f"K-Means (k={best_k})")
bars2 = plt.bar(x + width / 2, dbscan_scores, width, label=f"DBSCAN (eps={best_params[0]:.2f}, ms={best_params[1]})")

for bars in (bars1, bars2):
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.01,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

plt.xticks(x, metrics)
plt.ylim(0, min(1.0, max(kmeans_scores + dbscan_scores) + 0.15))
plt.ylabel("Test Set Score")
plt.title("K-Means vs. DBSCAN Test Comparison")
plt.legend()
plt.grid(axis="y", alpha=0.4)
plt.tight_layout()
plt.savefig("plots/07_clustering_comparison_bar.png", dpi=300)
plt.close()


# save all models comparison bar chart (softmax vs kmeans vs dbscan)
width = 0.25

plt.figure(figsize=(9, 5))
bars_sm = plt.bar(x - width, sm_scores, width, label="Softmax Regression")
bars_km = plt.bar(x, kmeans_scores, width, label=f"K-Means (k={best_k})")
bars_db = plt.bar(x + width, dbscan_scores, width, label=f"DBSCAN (eps={best_params[0]:.2f}, ms={best_params[1]})")

for bars in (bars_sm, bars_km, bars_db):
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.01,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

plt.xticks(x, metrics)
plt.ylim(0, min(1.0, max(sm_scores + kmeans_scores + dbscan_scores) + 0.15))
plt.ylabel("Test Set Score")
plt.title("Classification vs. Clustering Test Comparison")
plt.legend()
plt.grid(axis="y", alpha=0.4)
plt.tight_layout()
plt.savefig("plots/08_all_models_comparison_bar.png", dpi=300)
plt.close()


# sample inference test on first 5 test clips
print("\nSample Inference Test:")
for idx in range(5):
    true_label = y_test.iloc[idx]
    sm_pred = y_test_pred_sm[idx]
    km_pred = y_test_pred[idx]
    db_pred = y_test_pred_dbscan[idx]
    print(f"Sample {idx} | True: {true_label:9s} | Softmax: {sm_pred:9s} | K-Means: {km_pred:9s} | DBSCAN: {db_pred:9s}")