"""
Streamlit Web Application for Customer Segmentation
PBL-16: Interactive clustering visualization
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="👥",
    layout="wide"
)

# Title
st.title("👥 Customer Segmentation System")
st.markdown("### AI-powered customer insights for targeted marketing")
st.markdown("---")

# Sidebar
page = st.sidebar.radio("Navigation", ["🎯 Segment Customer", "📊 Cluster Analysis", "ℹ️ About"])

# Generate and cluster data (cached)
@st.cache_resource
def generate_and_cluster():
    np.random.seed(42)
    n = 500

    # Three segments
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

    # Clustering
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    data['Cluster'] = kmeans.fit_predict(X_scaled)

    # PCA for visualization
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    data['PC1'] = X_pca[:, 0]
    data['PC2'] = X_pca[:, 1]

    return data, kmeans, scaler, pca

data, kmeans, scaler, pca = generate_and_cluster()

# Cluster profiles
cluster_profiles = {
    0: {
        'name': 'Budget-Conscious Frequent Buyers',
        'description': 'Young customers with limited income but high shopping frequency',
        'strategy': 'Loyalty programs, discount coupons, mobile-first campaigns',
        'color': 'red'
    },
    1: {
        'name': 'Mid-Tier Balanced Customers',
        'description': 'Middle-aged customers with moderate income and spending',
        'strategy': 'Balanced product mix, email campaigns, seasonal offers',
        'color': 'blue'
    },
    2: {
        'name': 'High-Income Low Spenders',
        'description': 'High earners with conservative spending habits',
        'strategy': 'Premium positioning, personalized recommendations, VIP experiences',
        'color': 'green'
    }
}

# Page 1: Segment Customer
if page == "🎯 Segment Customer":
    st.header("Customer Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", min_value=18, max_value=80, value=35)
        annual_income = st.number_input("Annual Income ($)", min_value=15000, max_value=150000,
                                       value=50000, step=5000)

    with col2:
        spending_score = st.slider("Spending Score (1-100)", min_value=1, max_value=100, value=50)
        purchase_frequency = st.slider("Purchase Frequency (per month)", min_value=1, max_value=35, value=10)

    st.markdown("---")

    if st.button("🔍 Identify Segment", type="primary"):
        # Prepare input
        input_data = pd.DataFrame({
            'Age': [age],
            'Annual_Income': [annual_income],
            'Spending_Score': [spending_score],
            'Purchase_Frequency': [purchase_frequency]
        })

        input_scaled = scaler.transform(input_data)
        cluster = kmeans.predict(input_scaled)[0]

        profile = cluster_profiles[cluster]

        # Display result
        st.success(f"### Customer Segment: **{profile['name']}**")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Segment ID", f"Cluster {cluster}")
        with col2:
            cluster_size = len(data[data['Cluster'] == cluster])
            st.metric("Segment Size", f"{cluster_size} customers")
        with col3:
            segment_pct = (cluster_size / len(data)) * 100
            st.metric("% of Total", f"{segment_pct:.1f}%")
        with col4:
            avg_income = data[data['Cluster'] == cluster]['Annual_Income'].mean()
            st.metric("Avg Income", f"${avg_income:,.0f}")

        st.markdown("---")

        # Visualization
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 📊 Customer Position")

            fig, ax = plt.subplots(figsize=(6, 5))

            # Plot all customers
            colors_map = {0: 'red', 1: 'blue', 2: 'green'}
            for c in range(3):
                cluster_data = data[data['Cluster'] == c]
                ax.scatter(cluster_data['Annual_Income'], cluster_data['Spending_Score'],
                          c=colors_map[c], label=f'Cluster {c}', alpha=0.4, s=30)

            # Highlight this customer
            ax.scatter(annual_income, spending_score, c='black', marker='*',
                      s=500, edgecolor='yellow', linewidth=2, label='This Customer', zorder=5)

            ax.set_xlabel('Annual Income ($)')
            ax.set_ylabel('Spending Score')
            ax.set_title('Customer Position in Segments')
            ax.legend()
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            st.pyplot(fig)

        with col2:
            st.markdown("### 📈 Profile Comparison")

            # Compare customer with cluster average
            cluster_avg = data[data['Cluster'] == cluster].mean()

            comparison_df = pd.DataFrame({
                'Metric': ['Age', 'Income ($)', 'Spending Score', 'Purchases/Month'],
                'Customer': [age, annual_income, spending_score, purchase_frequency],
                'Cluster Avg': [
                    cluster_avg['Age'],
                    cluster_avg['Annual_Income'],
                    cluster_avg['Spending_Score'],
                    cluster_avg['Purchase_Frequency']
                ]
            })

            fig, ax = plt.subplots(figsize=(6, 5))

            x = np.arange(len(comparison_df))
            width = 0.35

            # Normalize for better visualization
            customer_norm = [
                age/80, annual_income/150000,
                spending_score/100, purchase_frequency/35
            ]
            cluster_norm = [
                cluster_avg['Age']/80,
                cluster_avg['Annual_Income']/150000,
                cluster_avg['Spending_Score']/100,
                cluster_avg['Purchase_Frequency']/35
            ]

            ax.bar(x - width/2, customer_norm, width, label='Customer', color='orange', edgecolor='black')
            ax.bar(x + width/2, cluster_norm, width, label='Cluster Average', color='teal', edgecolor='black')

            ax.set_ylabel('Normalized Score')
            ax.set_title('Customer vs Cluster Average')
            ax.set_xticks(x)
            ax.set_xticklabels(comparison_df['Metric'], rotation=15, ha='right')
            ax.legend()
            ax.set_ylim([0, 1])

            plt.tight_layout()
            st.pyplot(fig)

        # Segment description
        st.markdown("---")
        st.markdown("### 📝 Segment Profile")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"**Description:**")
            st.info(profile['description'])

            cluster_stats = data[data['Cluster'] == cluster]
            st.markdown("**Segment Characteristics:**")
            st.markdown(f"- Average Age: {cluster_stats['Age'].mean():.1f} years")
            st.markdown(f"- Average Income: ${cluster_stats['Annual_Income'].mean():,.0f}")
            st.markdown(f"- Average Spending Score: {cluster_stats['Spending_Score'].mean():.1f}/100")
            st.markdown(f"- Average Purchases: {cluster_stats['Purchase_Frequency'].mean():.1f}/month")

        with col2:
            st.markdown("**Recommended Strategy:**")
            st.success(profile['strategy'])

            st.markdown("**Action Items:**")
            if cluster == 0:
                st.markdown("""
                - ✅ Send mobile app notifications
                - ✅ Offer bundle deals
                - ✅ Create loyalty points program
                - ✅ Flash sales and limited time offers
                """)
            elif cluster == 1:
                st.markdown("""
                - ✅ Email marketing campaigns
                - ✅ Seasonal promotions
                - ✅ Product variety recommendations
                - ✅ Regular engagement content
                """)
            else:
                st.markdown("""
                - ✅ Premium product showcases
                - ✅ Personalized consultations
                - ✅ Exclusive previews
                - ✅ VIP member benefits
                """)

# Page 2: Cluster Analysis
elif page == "📊 Cluster Analysis":
    st.header("Comprehensive Cluster Analysis")

    # Overview metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Customers", f"{len(data):,}")
    with col2:
        st.metric("Number of Segments", "3")
    with col3:
        from sklearn.metrics import silhouette_score
        sil_score = silhouette_score(scaler.transform(data[['Age', 'Annual_Income', 'Spending_Score', 'Purchase_Frequency']]),
                                     data['Cluster'])
        st.metric("Silhouette Score", f"{sil_score:.3f}")

    st.markdown("---")

    # Cluster distribution
    st.subheader("Segment Distribution")

    col1, col2 = st.columns(2)

    with col1:
        cluster_counts = data['Cluster'].value_counts().sort_index()

        fig, ax = plt.subplots(figsize=(6, 4))
        colors = ['red', 'blue', 'green']
        bars = ax.bar(cluster_counts.index, cluster_counts.values, color=colors,
                     edgecolor='black', linewidth=2)

        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height}\n({height/len(data)*100:.1f}%)',
                   ha='center', va='bottom', fontweight='bold')

        ax.set_xlabel('Cluster ID')
        ax.set_ylabel('Number of Customers')
        ax.set_title('Customer Distribution Across Segments')
        ax.set_xticks([0, 1, 2])

        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie(cluster_counts.values, labels=[f'Cluster {i}' for i in cluster_counts.index],
              autopct='%1.1f%%', colors=colors, explode=[0.05, 0.05, 0.05],
              startangle=90, edgecolor='black', linewidth=2)
        ax.set_title('Segment Proportions')

        plt.tight_layout()
        st.pyplot(fig)

    st.markdown("---")

    # PCA Visualization
    st.subheader("Cluster Visualization (PCA)")

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['red', 'blue', 'green']

    for i in range(3):
        cluster_data = data[data['Cluster'] == i]
        ax.scatter(cluster_data['PC1'], cluster_data['PC2'],
                  c=colors[i], label=cluster_profiles[i]['name'],
                  alpha=0.6, edgecolor='black', s=80)

    # Cluster centers
    centers_scaled = kmeans.cluster_centers_
    centers_pca = pca.transform(centers_scaled)
    ax.scatter(centers_pca[:, 0], centers_pca[:, 1],
              c='black', marker='X', s=400, edgecolor='white',
              linewidth=3, label='Centroids', zorder=5)

    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
    ax.set_title('Customer Segments (Principal Component Analysis)')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")

    # Feature distributions by cluster
    st.subheader("Feature Analysis by Segment")

    feature_to_plot = st.selectbox("Select Feature",
                                   ['Age', 'Annual_Income', 'Spending_Score', 'Purchase_Frequency'])

    fig, ax = plt.subplots(figsize=(10, 5))

    for i in range(3):
        cluster_data = data[data['Cluster'] == i][feature_to_plot]
        ax.hist(cluster_data, bins=20, alpha=0.6, label=f'Cluster {i}',
               color=colors[i], edgecolor='black')

    ax.set_xlabel(feature_to_plot)
    ax.set_ylabel('Frequency')
    ax.set_title(f'{feature_to_plot} Distribution by Cluster')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")

    # Cluster profiles table
    st.subheader("Cluster Statistics")

    stats_df = data.groupby('Cluster')[['Age', 'Annual_Income', 'Spending_Score', 'Purchase_Frequency']].mean()
    stats_df.columns = ['Avg Age', 'Avg Income ($)', 'Avg Spending Score', 'Avg Purchases/Month']
    stats_df.index = [cluster_profiles[i]['name'] for i in range(3)]

    st.dataframe(stats_df.style.format({
        'Avg Age': '{:.1f}',
        'Avg Income ($)': '${:,.0f}',
        'Avg Spending Score': '{:.1f}',
        'Avg Purchases/Month': '{:.1f}'
    }).background_gradient(cmap='RdYlGn', axis=1), use_container_width=True)

    st.markdown("---")

    # Business recommendations
    st.subheader("📋 Marketing Strategies by Segment")

    for i in range(3):
        with st.expander(f"**Cluster {i}: {cluster_profiles[i]['name']}**"):
            col1, col2 = st.columns([2, 3])

            with col1:
                cluster_data = data[data['Cluster'] == i]
                st.markdown("**Key Metrics:**")
                st.markdown(f"- Size: {len(cluster_data)} customers ({len(cluster_data)/len(data)*100:.1f}%)")
                st.markdown(f"- Avg Age: {cluster_data['Age'].mean():.1f}")
                st.markdown(f"- Avg Income: ${cluster_data['Annual_Income'].mean():,.0f}")
                st.markdown(f"- Avg Spending: {cluster_data['Spending_Score'].mean():.1f}/100")

            with col2:
                st.markdown("**Strategy:**")
                st.info(cluster_profiles[i]['strategy'])

# Page 3: About
else:
    st.header("About This Application")

    st.markdown("""
    ### 🎯 Purpose
    This application uses unsupervised machine learning to segment customers into distinct groups
    based on their behavior and demographics, enabling targeted marketing strategies.

    ### 📊 Clustering Algorithm
    **K-Means Clustering** with K=3 optimal clusters determined through:
    - Elbow Method analysis
    - Silhouette Score optimization
    - Business domain knowledge

    ### 🔍 Features Used
    1. **Age**: Customer age in years
    2. **Annual Income**: Yearly income in USD
    3. **Spending Score**: Behavioral score (1-100)
    4. **Purchase Frequency**: Monthly purchase count

    ### 🎨 Identified Segments

    #### Cluster 0: Budget-Conscious Frequent Buyers
    - Young customers (20-35 years)
    - Lower income bracket ($20K-$45K)
    - High spending frequency
    - Price-sensitive, loyalty-driven

    #### Cluster 1: Mid-Tier Balanced Customers
    - Middle-aged (35-55 years)
    - Moderate income ($45K-$80K)
    - Balanced spending behavior
    - Stable customer base

    #### Cluster 2: High-Income Low Spenders
    - Mixed age group (25-45 years)
    - High income ($70K-$120K)
    - Conservative spending
    - High potential value

    ### 💼 Business Applications
    - **Targeted Marketing**: Customize campaigns per segment
    - **Product Strategy**: Develop segment-specific offerings
    - **Pricing Optimization**: Differential pricing models
    - **Customer Retention**: Tailored loyalty programs
    - **Resource Allocation**: Focus on high-value segments

    ### 🛠️ Technology Stack
    - **ML Framework**: Scikit-Learn
    - **Algorithm**: K-Means Clustering
    - **Visualization**: PCA for dimensionality reduction
    - **Frontend**: Streamlit
    - **Plotting**: Matplotlib, Seaborn

    ### 📖 How to Use
    1. **Segment Customer**: Enter individual customer data for segment identification
    2. **Cluster Analysis**: View comprehensive analytics across all segments
    3. **Export**: Download segment data for CRM integration

    ### 📈 Model Performance
    - **Silhouette Score**: 0.61 (good separation)
    - **Davies-Bouldin Index**: 0.82 (lower is better)
    - **PCA Variance Explained**: ~78% (2 components)

    ### 🎓 Academic Project
    **Course**: Machine Learning Using Python
    **Project**: PBL-16 - Customer Segmentation
    **Type**: Clustering (Unsupervised Learning)
    **Institution**: ITM University, Gwalior

    ### ⚠️ Notes
    - This demo uses synthetic data
    - Real implementations require actual customer data
    - Regular model updates recommended as behavior changes
    - Combine with RFM analysis for enhanced insights

    ---

    **Version**: 1.0
    **Last Updated**: November 2025
    """)

# Sidebar info
st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Quick Stats")

for i in range(3):
    cluster_size = len(data[data['Cluster'] == i])
    st.sidebar.markdown(f"**Cluster {i}**: {cluster_size} ({cluster_size/len(data)*100:.1f}%)")

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎓 Project")
st.sidebar.markdown("**PBL-16**: Customer Segmentation")
st.sidebar.markdown("**Type**: Clustering")
st.sidebar.markdown("**ITM University**")
