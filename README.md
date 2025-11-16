# PBL-16: Customer Segmentation (Clustering)

## Project Overview
Segment customers into distinct groups based on purchasing behavior for targeted marketing strategies.

## Dataset
**Source**: Customer purchase data from retail platforms
For demo purposes, synthetic data with 3 natural segments is generated.

## Features
- **Age**: Customer age
- **Annual_Income**: Yearly income in dollars
- **Spending_Score**: Score assigned based on spending behavior (0-100)
- **Purchase_Frequency**: Number of purchases per month

## Algorithm Used
**K-Means Clustering** with optimal K selection using:
- Elbow Method (Inertia)
- Silhouette Analysis

## How to Run

### Requirements
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Execute
```bash
python customer_segmentation.py
```

## Output Files
- `eda_plots.png` - Feature distributions
- `scatter_plots.png` - Relationship between features
- `correlation_matrix.png` - Feature correlations
- `elbow_silhouette.png` - Optimal K selection plots
- `cluster_visualization.png` - Customer segments visualization
- `cluster_profiles.png` - Feature distributions by cluster
- `customer_segments.csv` - Customers with assigned clusters
- `cluster_centers.csv` - Centroid coordinates for each cluster

## Evaluation Metrics
- **Silhouette Score**: Measures how similar objects are to their own cluster (range: -1 to 1, higher is better)
- **Davies-Bouldin Score**: Average similarity ratio of each cluster (lower is better)
- **Inertia**: Within-cluster sum of squares (lower is better)

## Typical Customer Segments Identified

### Cluster Profiles (Example)
1. **Young Budget Shoppers**: Low income, high spending frequency
2. **Mid-tier Balanced**: Average income and spending
3. **High-value Customers**: High income, moderate to high spending

## Business Applications
- **Targeted Marketing**: Tailor campaigns for each segment
- **Product Recommendations**: Customize offerings based on cluster preferences
- **Resource Allocation**: Focus efforts on high-value segments
- **Customer Retention**: Develop segment-specific loyalty programs

## Key Insights
- Income and spending patterns reveal distinct customer groups
- PCA helps visualize high-dimensional customer data
- Cluster analysis enables data-driven marketing decisions
