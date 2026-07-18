import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
import os

# Set professional styling for all plots
sns.set_theme(style="whitegrid", font_scale=1.2)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14

def prepare_dataset():
    print("Fetching Breast Cancer Wisconsin Dataset...")
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    df['diagnosis'] = df['target'].map({0: 'malignant', 1: 'benign'})
    
    dataset_path = 'breast_cancer_dataset.csv'
    try:
        df.to_csv(dataset_path, index=False)
    except PermissionError:
        print(f"Could not overwrite {dataset_path}. Proceeding with visualizations...")
    return df

def perform_visualization(df):
    print("\n--- Generating Professional Visualizations ---")
    if not os.path.exists('visualizations'):
        os.makedirs('visualizations')

    # Plot 1: Count of Malignant vs Benign
    plt.figure(figsize=(8, 6), dpi=300)
    ax = sns.countplot(data=df, x='diagnosis', hue='diagnosis', palette=['#ff6b6b', '#4ecdc4'], legend=False)
    plt.title('Distribution of Tumor Diagnoses', pad=20, fontweight='bold')
    plt.xlabel('Diagnosis Type')
    plt.ylabel('Patient Count')
    sns.despine(left=True)
    # Add count labels on top of bars
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=12, fontweight='bold', color='gray', xytext=(0, 5), textcoords='offset points')
    plt.tight_layout()
    plt.savefig('visualizations/01_diagnosis_distribution.png', bbox_inches='tight')
    plt.close()

    # Plot 2: Violin Plot of Mean Radius by Diagnosis
    plt.figure(figsize=(10, 6), dpi=300)
    sns.violinplot(data=df, x='diagnosis', y='mean radius', hue='diagnosis', palette=['#ff6b6b', '#4ecdc4'], split=False, inner="quartile", legend=False)
    plt.title('Morphological Comparison: Cell Radius by Diagnosis', pad=20, fontweight='bold')
    plt.xlabel('Diagnosis Type')
    plt.ylabel('Mean Radius (um)')
    sns.despine(left=True)
    plt.tight_layout()
    plt.savefig('visualizations/02_mean_radius_violin.png', bbox_inches='tight')
    plt.close()

    # Plot 3: Correlation Heatmap of top 10 features
    plt.figure(figsize=(12, 10), dpi=300)
    numeric_df = df.drop(columns=['diagnosis', 'target'])
    cols_to_plot = numeric_df.columns[:10] 
    corr = numeric_df[cols_to_plot].corr()
    
    # Custom diverging palette
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(corr, annot=True, cmap=cmap, fmt=".2f", linewidths=.5, cbar_kws={"shrink": .8})
    plt.title('Feature Correlation Matrix (Top 10 Measurements)', pad=20, fontweight='bold')
    plt.tight_layout()
    plt.savefig('visualizations/03_correlation_heatmap.png', bbox_inches='tight')
    plt.close()
    print("Visualizations saved successfully!")

if __name__ == "__main__":
    df = prepare_dataset()
    perform_visualization(df)
