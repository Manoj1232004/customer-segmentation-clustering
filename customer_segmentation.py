"""
Customer Segmentation using Machine Learning
Simple Academic Project Implementation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
import warnings
warnings.filterwarnings('ignore')

print("Customer Segmentation Project")
print("=" * 50)

# Generate sample customer data
np.random.seed(42)
n = 500

# Create three distinct customer segments
segment1 = pd.DataFrame({
    'Age': np.random.randint(20, 35, n//3),
    'Annual_Income': np.random.randint(20000, 45000, n//3),
    'Spending_Score': np.random.randint(60, 95, n//3),
    'Purchase_Frequency': np.random.randint(15, 30, n//3)
})

segment2 = pd.DataFrame({
    'Age': np.random.randint(35, 55, n//3),
    'Annual_Income': np.random.randint(45000, 80000, n//3),
    'Spending_Score': np.random.randint(40, 70, n//3),
    'Purchase_Frequency': np.random.randint(8, 18, n//3)
})

segment3 = pd.DataFrame({
    'Age': np.random.randint(25, 45, n//3 + n%3),
    'Annual_Income': np.random.randint(70000, 120000, n//3 + n%3),
    'Spending_Score': np.random.randint(35, 65, n//3 + n%3),
    'Purchase_Frequency': np.random.randint(5, 15, n//3 + n%3)
})

data = pd.concat([segment1, segment2, segment3], ignore_index=True)

print(f"\nDataset: {data.shape[0]} customers, {data.shape[1]} features")
print("\nSample data:")
print(data.head(10))

# Basic Statistics
print("\n1. Exploratory Data Analysis")
print("\nStatistical Summary:")
print(data.describe())

# Visualizations
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Age distribution
axes[0, 0].hist(data['Age'], bins=20, color='skyblue', edgecolor='black')
axes[0, 0].set_title('Age Distribution')
axes[0, 0].set_xlabel('Age')
axes[0, 0].set_ylabel('Frequency')

# Income distribution
axes[0, 1].hist(data['Annual_Income'], bins=20, color='lightgreen', edgecolor='black')
axes[0, 1].set_title('Annual Income Distribution')
axes[0, 1].set_xlabel('Annual Income')
axes[0, 1].set_ylabel('Frequency')

# Spending Score distribution
axes[1, 0].hist(data['Spending_Score'], bins=20, color='coral', edgecolor='black')
axes[1, 0].set_title('Spending Score Distribution')
axes[1, 0].set_xlabel('Spending Score')
axes[1, 0].set_ylabel('Frequency')

# Purchase Frequency distribution
axes[1, 1].hist(data['Purchase_Frequency'], bins=20, color='gold', edgecolor='black')
axes[1, 1].set_title('Purchase Frequency Distribution')
axes[1, 1].set_xlabel('Purchase Frequency')
axes[1, 1].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig('eda_plots.png')
print("✓ Saved EDA plots")

# Scatter plots
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.scatter(data['Annual_Income'], data['Spending_Score'], alpha=0.6, color='blue')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Income vs Spending Score')

plt.subplot(1, 3, 2)
plt.scatter(data['Age'], data['Spending_Score'], alpha=0.6, color='green')
plt.xlabel('Age')
plt.ylabel('Spending Score')
plt.title('Age vs Spending Score')

plt.subplot(1, 3, 3)
plt.scatter(data['Annual_Income'], data['Purchase_Frequency'], alpha=0.6, color='red')
plt.xlabel('Annual Income')
plt.ylabel('Purchase Frequency')
plt.title('Income vs Purchase Frequency')

plt.tight_layout()
plt.savefig('scatter_plots.png')
print("✓ Saved scatter plots")

# Correlation
plt.figure(figsize=(8, 6))
corr = data.corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.savefig('correlation_matrix.png')
print("✓ Saved correlation matrix")

# Data Preprocessing
print("\n2. Data Preprocessing")
X = data.copy()

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"✓ Scaled {X_scaled.shape[1]} features")

# Elbow Method to find optimal K
print("\n3. Finding Optimal Number of Clusters (Elbow Method)")
inertias = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    print(f"K={k}: Inertia={kmeans.inertia_:.2f}")

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia (Within-Cluster Sum of Squares)')
plt.title('Elbow Method')
plt.grid(True, alpha=0.3)

# Silhouette Score
silhouette_scores = []
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    silhouette_scores.append(score)

plt.subplot(1, 2, 2)
plt.plot(K_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Analysis')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('elbow_silhouette.png')
print("✓ Saved elbow and silhouette plots")

# Choose optimal K (highest silhouette score)
optimal_k = K_range[np.argmax(silhouette_scores)]
print(f"\nOptimal number of clusters: {optimal_k}")

# K-Means Clustering with optimal K
print(f"\n4. K-Means Clustering (K={optimal_k})")
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
data['Cluster'] = kmeans.fit_predict(X_scaled)

print(f"✓ Clustering complete")
print(f"\nCluster Distribution:")
print(data['Cluster'].value_counts().sort_index())

# Cluster Centers
centers = scaler.inverse_transform(kmeans.cluster_centers_)
centers_df = pd.DataFrame(centers, columns=X.columns)
centers_df.index = [f'Cluster {i}' for i in range(optimal_k)]
print(f"\nCluster Centers:")
print(centers_df)

# Evaluation Metrics
silhouette = silhouette_score(X_scaled, data['Cluster'])
davies_bouldin = davies_bouldin_score(X_scaled, data['Cluster'])
print(f"\nClustering Performance:")
print(f"  Silhouette Score: {silhouette:.3f} (higher is better, range: -1 to 1)")
print(f"  Davies-Bouldin Score: {davies_bouldin:.3f} (lower is better)")

# Cluster Analysis
print("\n5. Cluster Analysis")
for cluster_id in range(optimal_k):
    cluster_data = data[data['Cluster'] == cluster_id]
    print(f"\nCluster {cluster_id} ({len(cluster_data)} customers):")
    print(f"  Avg Age: {cluster_data['Age'].mean():.1f}")
    print(f"  Avg Income: ${cluster_data['Annual_Income'].mean():,.0f}")
    print(f"  Avg Spending Score: {cluster_data['Spending_Score'].mean():.1f}")
    print(f"  Avg Purchase Frequency: {cluster_data['Purchase_Frequency'].mean():.1f}")

# Visualization with PCA
print("\n6. Visualizing Clusters (using PCA)")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print(f"PCA Explained Variance: {pca.explained_variance_ratio_.sum():.2%}")

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
colors = ['red', 'blue', 'green', 'orange', 'purple']
for i in range(optimal_k):
    cluster_points = X_pca[data['Cluster'] == i]
    plt.scatter(cluster_points[:, 0], cluster_points[:, 1],
                c=colors[i], label=f'Cluster {i}', alpha=0.6, edgecolor='black')

centers_pca = pca.transform(kmeans.cluster_centers_)
plt.scatter(centers_pca[:, 0], centers_pca[:, 1],
            c='black', marker='X', s=300, edgecolor='white', linewidth=2,
            label='Centroids')

plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
plt.title('Customer Segments (PCA Visualization)')
plt.legend()
plt.grid(True, alpha=0.3)

# 3D visualization using top 3 features
plt.subplot(1, 2, 2)
for i in range(optimal_k):
    cluster_points = data[data['Cluster'] == i]
    plt.scatter(cluster_points['Annual_Income'], cluster_points['Spending_Score'],
                c=colors[i], label=f'Cluster {i}', alpha=0.6, edgecolor='black', s=50)

plt.scatter(centers_df['Annual_Income'], centers_df['Spending_Score'],
            c='black', marker='X', s=300, edgecolor='white', linewidth=2,
            label='Centroids')

plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Customer Segments (Income vs Spending)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('cluster_visualization.png')
print("✓ Saved cluster visualizations")

# Cluster Profiles
plt.figure(figsize=(12, 8))
for idx, feature in enumerate(X.columns):
    plt.subplot(2, 2, idx+1)
    data.boxplot(column=feature, by='Cluster', ax=plt.gca())
    plt.title(f'{feature} by Cluster')
    plt.suptitle('')  # Remove default title
    plt.xlabel('Cluster')

plt.tight_layout()
plt.savefig('cluster_profiles.png')
print("✓ Saved cluster profiles")

# Save results
data.to_csv('customer_segments.csv', index=False)
centers_df.to_csv('cluster_centers.csv')
print("\n✓ Saved customer segments and cluster centers")

# Business Insights
print("\n7. Business Insights & Recommendations")
for i in range(optimal_k):
    cluster_data = data[data['Cluster'] == i]
    avg_income = cluster_data['Annual_Income'].mean()
    avg_spending = cluster_data['Spending_Score'].mean()
    avg_freq = cluster_data['Purchase_Frequency'].mean()

    print(f"\nCluster {i}:")
    if avg_income > 70000 and avg_spending > 60:
        print("  → High-value customers: Premium products, loyalty programs")
    elif avg_income < 40000 and avg_spending > 70:
        print("  → Budget-conscious frequent buyers: Discounts, value deals")
    elif avg_income > 70000 and avg_spending < 45:
        print("  → High-income low spenders: Target marketing, engagement campaigns")
    else:
        print("  → Mid-tier customers: Balanced product mix, seasonal offers")

print("\n" + "=" * 50)
print("Project Complete!")
print("=" * 50)
