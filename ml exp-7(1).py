print("SIVASAKTHI S 24BAD112")
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import zipfile
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

zip_path = r"C:\Users\priya\Downloads\archive (30).zip"

with zipfile.ZipFile(zip_path) as z:
    df = pd.read_csv(z.open("Mall_Customers.csv"))

df = df.dropna()

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

inertia = []
K = range(1, 11)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure()
plt.plot(K, inertia, marker='o')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.show()

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

df['Cluster'] = clusters

sil_score = silhouette_score(X_scaled, clusters)
print("\nSilhouette Score:", sil_score)

print("\nCluster-wise Data Points:\n")

for i in range(5):
    print(f"\n===== Cluster {i} =====")
    cluster_data = df[df['Cluster'] == i]
    print(cluster_data[['Annual Income (k$)', 'Spending Score (1-100)']].head(10))
    print(f"Total points in Cluster {i}: {len(cluster_data)}")

print("\nCluster Interpretation:\n")

for i in range(5):
    cluster_data = df[df['Cluster'] == i]
    avg_income = cluster_data['Annual Income (k$)'].mean()
    avg_spending = cluster_data['Spending Score (1-100)'].mean()

    print(f"Cluster {i}:")
    print(f"Average Income = {avg_income:.2f}")
    print(f"Average Spending Score = {avg_spending:.2f}")

    if avg_income > 70 and avg_spending > 70:
        print("Segment: High Income - High Spending\n")
    elif avg_income > 70 and avg_spending < 40:
        print("Segment: High Income - Low Spending\n")
    elif avg_income < 40 and avg_spending > 60:
        print("Segment: Low Income - High Spending\n")
    else:
        print("Segment: Average / Low Customers\n")

plt.figure()

for cluster in range(5):
    plt.scatter(
        X_scaled[clusters == cluster, 0],
        X_scaled[clusters == cluster, 1],
        label=f'Cluster {cluster}'
    )

    x_mean = X_scaled[clusters == cluster, 0].mean()
    y_mean = X_scaled[clusters == cluster, 1].mean()
    plt.text(x_mean, y_mean, str(cluster), fontsize=12, fontweight='bold')

plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=200,
    marker='X',
    label='Centroids'
)

plt.xlabel('Annual Income (scaled)')
plt.ylabel('Spending Score (scaled)')
plt.title('K-Means Clusters with Cluster Numbers')
plt.legend()
plt.show()

cluster_summary = df.groupby('Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean()
print("\nCluster Summary:\n")
print(cluster_summary)
