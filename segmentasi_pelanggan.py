import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# Load the dataset
df = pd.read_csv('Ecommerce_Customer_Data.csv')

# 1. Data Overview
print("Data Overview:")
print(df.info())
print(df.describe())

# 2. Data Exploration: Visualize the data
sns.scatterplot(x='TotalPurchases', y='VisitFrequency', data=df)
plt.title('Total Purchases vs Visit Frequency')
plt.show()

# 3. Feature Scaling using StandardScaler
scaler = StandardScaler()
df_scaled = df[['TotalPurchases', 'VisitFrequency']]  # Only scale the relevant columns
df_scaled = scaler.fit_transform(df_scaled)

# 4. K-Means Clustering: Trying different values of K
# Model 1: K=3
kmeans_3 = KMeans(n_clusters=3, init='k-means++', random_state=42)
kmeans_3.fit(df_scaled)
df['Cluster_K3'] = kmeans_3.labels_

# Model 2: K=4
kmeans_4 = KMeans(n_clusters=4, init='k-means++', random_state=42)
kmeans_4.fit(df_scaled)
df['Cluster_K4'] = kmeans_4.labels_

# Model 3: K=5 (Recommended in the report)
kmeans_5 = KMeans(n_clusters=5, init='k-means++', random_state=42)
kmeans_5.fit(df_scaled)
df['Cluster_K5'] = kmeans_5.labels_

# 5. Evaluate using Silhouette Score
sil_score_3 = silhouette_score(df_scaled, kmeans_3.labels_)
sil_score_4 = silhouette_score(df_scaled, kmeans_4.labels_)
sil_score_5 = silhouette_score(df_scaled, kmeans_5.labels_)

print(f"Silhouette Score for K=3: {sil_score_3:.3f}")
print(f"Silhouette Score for K=4: {sil_score_4:.3f}")
print(f"Silhouette Score for K=5: {sil_score_5:.3f}")

# 6. Visualize the K=5 Clusters after scaling
sns.scatterplot(x=df_scaled[:, 0], y=df_scaled[:, 1], hue=df['Cluster_K5'], palette='viridis')
plt.title('K-Means Clustering with K=5 (Scaled Data)')
plt.xlabel('Scaled Total Purchases')
plt.ylabel('Scaled Visit Frequency')
plt.show()
