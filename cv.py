import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier
import shap
from sklearn.cluster import FeatureAgglomeration
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

# Load dataset with COMMA separator
df = pd.read_csv('qsar-biodeg.csv', sep=',')

# Show shape and target distribution
print("Dataset Shape:", df.shape)
print("\nOriginal Class values:", df['Class'].unique())
print("\nOriginal Target Distribution:")
print(df['Class'].value_counts().sort_index())
print("\nOriginal Target Distribution (%):")
print(df['Class'].value_counts(normalize=True).sort_index() * 100)

# Prepare data
X = df.drop('Class', axis=1)
y = df['Class']

# Convert y from [1, 2] to [0, 1] for XGBoost compatibility
y_binary = y - 1  # Convert1->0, 2->1
print(f"\n✓ Converted target from {sorted(y.unique())} to {sorted(y_binary.unique())} for modeling")

print(f"\nFeatures: {X.shape[1]}")
print(f"Feature names: {list(X.columns)}")

# Storage for results
results = []

#============================================
# 1. Random Forest Feature Importance
#============================================
print("\n" + "="*50)
print("1. Random Forest Feature Selection")
print("="*50)

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X, y_binary)
rf_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

top6_rf = rf_importance['feature'].head(6).tolist()
print(f"Top 6 features: {top6_rf}")

# Cross-validation
cv_score_rf = cross_val_score(rf, X[top6_rf], y_binary, cv=5, scoring='accuracy').mean()
print(f"CV Score (top 6): {cv_score_rf:.4f}")

#============================================
# 2. XGBoost Feature Importance
#============================================
print("\n" + "="*50)
print("2. XGBoost Feature Selection")
print("="*50)

xgb = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss', n_jobs=-1)
xgb.fit(X, y_binary)
xgb_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': xgb.feature_importances_
}).sort_values('importance', ascending=False)

top6_xgb = xgb_importance['feature'].head(6).tolist()
print(f"Top 6 features: {top6_xgb}")

# Cross-validation
cv_score_xgb = cross_val_score(xgb, X[top6_xgb], y_binary, cv=5, scoring='accuracy').mean()
print(f"CV Score (top 6): {cv_score_xgb:.4f}")

#============================================
# 3. RF-SHAP Feature Selection
#============================================
print("\n" + "="*50)
print("3. RF-SHAP Feature Selection")
print("="*50)

# Random sample of100 instances
sample_indices = np.random.RandomState(42).choice(len(X), 100, replace=False)
X_sample = X.iloc[sample_indices]

rf_shap = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_shap.fit(X, y_binary)

explainer_rf = shap.TreeExplainer(rf_shap)
shap_values_rf = explainer_rf.shap_values(X_sample)

# Handle SHAP values based on version and output format
print(f"SHAP values type: {type(shap_values_rf)}")
if isinstance(shap_values_rf, list):
    print(f"SHAP values is a list with {len(shap_values_rf)} elements")
    shap_array = np.array(shap_values_rf[1])
    print(f"Selected class1, shape: {shap_array.shape}")
else:
    shap_array = np.array(shap_values_rf)
    print(f"SHAP values shape: {shap_array.shape}")

# Calculate mean absolute SHAP values
if len(shap_array.shape) == 2:
    shap_mean = np.abs(shap_array).mean(axis=0)
elif len(shap_array.shape) == 3:
    shap_mean = np.abs(shap_array).mean(axis=(0, 2))
else:
    shap_mean = np.abs(shap_array)

print(f"SHAP mean shape after processing: {shap_mean.shape}")
print(f"Number of features in X: {X.shape[1]}")
print(f"Length of shap_mean: {len(shap_mean)}")

# Ensure dimensions match
if len(shap_mean) != len(X.columns):
    print(f"WARNING: Dimension mismatch! Recalculating...")
    if isinstance(shap_values_rf, list):
        shap_array = np.array(shap_values_rf[1])
    else:
        shap_array = np.array(shap_values_rf)
    
    shap_abs = np.abs(shap_array)
    
    for i, dim in enumerate(shap_abs.shape):
        if dim == X.shape[1]:
            print(f"Feature dimension found at axis {i} with size {dim}")
            axes_to_average = tuple(j for j in range(len(shap_abs.shape)) if j != i)
            shap_mean = shap_abs.mean(axis=axes_to_average)
            break

print(f"Final SHAP mean shape: {shap_mean.shape}")

shap_importance_rf = pd.DataFrame({
    'feature': list(X.columns),
    'importance': list(shap_mean)
}).sort_values('importance', ascending=False)

top6_rf_shap = shap_importance_rf['feature'].head(6).tolist()
print(f"Top 6 features: {top6_rf_shap}")

# Cross-validation
cv_score_rf_shap = cross_val_score(rf_shap, X[top6_rf_shap], y_binary, cv=5, scoring='accuracy').mean()
print(f"CV Score (top 6): {cv_score_rf_shap:.4f}")

#============================================
# 4. XGB-SHAP Feature Selection
#============================================
print("\n" + "="*50)
print("4. XGB-SHAP Feature Selection")
print("="*50)

xgb_shap = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss', n_jobs=-1)
xgb_shap.fit(X, y_binary)

explainer_xgb = shap.TreeExplainer(xgb_shap)
shap_values_xgb = explainer_xgb.shap_values(X_sample)

# Handle XGBoost SHAP values
print(f"XGB SHAP values type: {type(shap_values_xgb)}")
shap_array_xgb = np.array(shap_values_xgb)
print(f"XGB SHAP values shape: {shap_array_xgb.shape}")

# Calculate mean absolute SHAP values
if len(shap_array_xgb.shape) == 2:
    shap_mean_xgb = np.abs(shap_array_xgb).mean(axis=0)
elif len(shap_array_xgb.shape) == 3:
    shap_mean_xgb = np.abs(shap_array_xgb).mean(axis=(0, 2))
else:
    shap_mean_xgb = np.abs(shap_array_xgb)

print(f"XGB SHAP mean shape: {shap_mean_xgb.shape}")
print(f"XGB SHAP mean length: {len(shap_mean_xgb)}")

# Ensure dimensions match
if len(shap_mean_xgb) != len(X.columns):
    print(f"WARNING: XGB dimension mismatch! Recalculating...")
    shap_abs_xgb = np.abs(shap_array_xgb)
    for i, dim in enumerate(shap_abs_xgb.shape):
        if dim == X.shape[1]:
            print(f"Feature dimension found at axis {i} with size {dim}")
            axes_to_average = tuple(j for j in range(len(shap_abs_xgb.shape)) if j != i)
            shap_mean_xgb = shap_abs_xgb.mean(axis=axes_to_average)
            break

print(f"Final XGB SHAP mean shape: {shap_mean_xgb.shape}")

shap_importance_xgb = pd.DataFrame({
    'feature': list(X.columns),
    'importance': list(shap_mean_xgb)
}).sort_values('importance', ascending=False)

top6_xgb_shap = shap_importance_xgb['feature'].head(6).tolist()
print(f"Top 6 features: {top6_xgb_shap}")

# Cross-validation
cv_score_xgb_shap = cross_val_score(xgb_shap, X[top6_xgb_shap], y_binary, cv=5, scoring='accuracy').mean()
print(f"CV Score (top 6): {cv_score_xgb_shap:.4f}")

#============================================
# 5. Feature Agglomeration (FA) -6 clusters, select top features across all clusters
#============================================
print("\n" + "="*50)
print("5. Feature Agglomeration - 6 Clusters, Select Top Features Across All Clusters")
print("="*50)

# Create exactly 6 clusters
n_clusters = 6
print(f"Creating {n_clusters} clusters from {X.shape[1]} features")

fa = FeatureAgglomeration(n_clusters=n_clusters, linkage='average')
fa.fit(X)

# Get feature clusters
feature_clusters = pd.DataFrame({
    'feature': X.columns,
    'cluster': fa.labels_
})

print(f"\nCluster assignments:")
for cluster_id in range(n_clusters):
    cluster_features = feature_clusters[feature_clusters['cluster'] == cluster_id]['feature'].tolist()
    print(f"Cluster {cluster_id}: {len(cluster_features)} features - {cluster_features}")

# Calculate variance for each feature
feature_variance = X.var()

# Add variance to the cluster dataframe
feature_clusters['variance'] = feature_clusters['feature'].map(feature_variance)

print("\nAll features with their cluster and variance:")
print(feature_clusters.sort_values('variance', ascending=False).head(20))

# Select top 6 features across all clusters based on variance
# Sort by variance and take top 6
top6_fa = feature_clusters.nlargest(6, 'variance')['feature'].tolist()

print(f"\nTop 6 features across all {n_clusters} clusters (by variance): {top6_fa}")
print("\nTheir cluster assignments:")
for feat in top6_fa:
    cluster_id = feature_clusters[feature_clusters['feature'] == feat]['cluster'].values[0]
    variance = feature_clusters[feature_clusters['feature'] == feat]['variance'].values[0]
    print(f"{feat}: Cluster {cluster_id}, Variance {variance:.4f}")

# Cross-validation
rf_fa = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
cv_score_fa = cross_val_score(rf_fa, X[top6_fa], y_binary, cv=5, scoring='accuracy').mean()
print(f"\nCV Score (top 6): {cv_score_fa:.4f}")

#============================================
# 6. Highly Variable Gene Selection (HVGS)
#============================================
print("\n" + "="*50)
print("6. Highly Variable Gene Selection (HVGS)")
print("="*50)

# Calculate variance for each feature
feature_variance_hvgs = X.var().sort_values(ascending=False)
top6_hvgs = feature_variance_hvgs.head(6).index.tolist()

print(f"Top 6 features: {top6_hvgs}")

# Cross-validation
rf_hvgs = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
cv_score_hvgs = cross_val_score(rf_hvgs, X[top6_hvgs], y_binary, cv=5, scoring='accuracy').mean()
print(f"CV Score (top 6): {cv_score_hvgs:.4f}")

#============================================
# 7. Spearman Correlation
#============================================
print("\n" + "="*50)
print("7. Spearman Correlation")
print("="*50)

# Calculate Spearman correlation with target (using original y with 1,2)
spearman_scores = []
for col in X.columns:
    corr, _ = spearmanr(X[col], y)
    spearman_scores.append(abs(corr))

spearman_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': spearman_scores
}).sort_values('importance', ascending=False)

top6_spearman = spearman_importance['feature'].head(6).tolist()
print(f"Top 6 features: {top6_spearman}")

# Cross-validation
rf_spearman = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
cv_score_spearman = cross_val_score(rf_spearman, X[top6_spearman], y_binary, cv=5, scoring='accuracy').mean()
print(f"CV Score (top 6): {cv_score_spearman:.4f}")

#============================================
# Store results for top 6 features
#============================================
results.append({
    'Method': 'RF',
    'CV6': f'{cv_score_rf:.4f}',
    'Top6_Features': ', '.join(top6_rf)
})

results.append({
    'Method': 'XGBoost',
    'CV6': f'{cv_score_xgb:.4f}',
    'Top6_Features': ', '.join(top6_xgb)
})

results.append({
    'Method': 'RF-SHAP',
    'CV6': f'{cv_score_rf_shap:.4f}',
    'Top6_Features': ', '.join(top6_rf_shap)
})

results.append({
    'Method': 'XGB-SHAP',
    'CV6': f'{cv_score_xgb_shap:.4f}',
    'Top6_Features': ', '.join(top6_xgb_shap)
})

results.append({
    'Method': 'FA',
    'CV6': f'{cv_score_fa:.4f}',
    'Top6_Features': ', '.join(top6_fa)
})

results.append({
    'Method': 'HVGS',
    'CV6': f'{cv_score_hvgs:.4f}',
    'Top6_Features': ', '.join(top6_hvgs)
})

results.append({
    'Method': 'Spearman',
    'CV6': f'{cv_score_spearman:.4f}',
    'Top6_Features': ', '.join(top6_spearman)
})

#============================================
# Find the highest feature across all methods
#============================================
print("\n" + "="*50)
print("Finding Most Frequently Selected Feature")
print("="*50)

all_top6_features = (top6_rf + top6_xgb + top6_rf_shap + top6_xgb_shap + 
                     top6_fa + top6_hvgs + top6_spearman)
feature_counts = pd.Series(all_top6_features).value_counts()
print("\nFeature selection frequency:")
print(feature_counts.head(10))

# Remove the most frequently selected feature
highest_feature = feature_counts.index[0]
print(f"\nHighest feature to remove: {highest_feature}")

# Create reduced dataset
X_reduced = X.drop(columns=[highest_feature])
print(f"Reduced dataset shape: {X_reduced.shape}")

#============================================
# Re-select top 5 features from reduced dataset
#============================================
print("\n" + "="*50)
print("RE-SELECTING TOP 5 FEATURES FROM REDUCED DATASET")
print("="*50)

# Function to safely process SHAP values
def process_shap_values(shap_vals, n_features):
    """Process SHAP values to get correct shape"""
    if isinstance(shap_vals, list):
        shap_array = np.array(shap_vals[1])
    else:
        shap_array = np.array(shap_vals)
    
    shap_abs = np.abs(shap_array)
    
    # Find feature dimension
    for i, dim in enumerate(shap_abs.shape):
        if dim == n_features:
            axes_to_average = tuple(j for j in range(len(shap_abs.shape)) if j != i)
            if axes_to_average:
                return shap_abs.mean(axis=axes_to_average)
            else:
                return shap_abs
    
    # Default: assume features are in last dimension
    if len(shap_abs.shape) == 2:
        return shap_abs.mean(axis=0)
    else:
        return shap_abs.mean(axis=tuple(range(len(shap_abs.shape)-1)))

# 1. RF on reduced dataset
print("\n1. RF on Reduced Dataset")
rf_reduced = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_reduced.fit(X_reduced, y_binary)
rf_importance_reduced = pd.DataFrame({
    'feature': X_reduced.columns,
    'importance': rf_reduced.feature_importances_
}).sort_values('importance', ascending=False)
top5_rf = rf_importance_reduced['feature'].head(5).tolist()
print(f"Top 5 features: {top5_rf}")

# 2. XGBoost on reduced dataset
print("\n2. XGBoost on Reduced Dataset")
xgb_reduced = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss', n_jobs=-1)
xgb_reduced.fit(X_reduced, y_binary)
xgb_importance_reduced = pd.DataFrame({
    'feature': X_reduced.columns,
    'importance': xgb_reduced.feature_importances_
}).sort_values('importance', ascending=False)
top5_xgb = xgb_importance_reduced['feature'].head(5).tolist()
print(f"Top 5 features: {top5_xgb}")

# 3. RF-SHAP on reduced dataset
print("\n3. RF-SHAP on Reduced Dataset")
X_reduced_sample = X_reduced.iloc[sample_indices]
rf_shap_reduced = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_shap_reduced.fit(X_reduced, y_binary)
explainer_rf_reduced = shap.TreeExplainer(rf_shap_reduced)
shap_values_rf_reduced = explainer_rf_reduced.shap_values(X_reduced_sample)

shap_mean_reduced = process_shap_values(shap_values_rf_reduced, X_reduced.shape[1])

shap_importance_rf_reduced = pd.DataFrame({
    'feature': list(X_reduced.columns),
    'importance': list(shap_mean_reduced)
}).sort_values('importance', ascending=False)
top5_rf_shap = shap_importance_rf_reduced['feature'].head(5).tolist()
print(f"Top 5 features: {top5_rf_shap}")

# 4. XGB-SHAP on reduced dataset
print("\n4. XGB-SHAP on Reduced Dataset")
xgb_shap_reduced = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss', n_jobs=-1)
xgb_shap_reduced.fit(X_reduced, y_binary)
explainer_xgb_reduced = shap.TreeExplainer(xgb_shap_reduced)
shap_values_xgb_reduced = explainer_xgb_reduced.shap_values(X_reduced_sample)

shap_mean_xgb_reduced = process_shap_values(shap_values_xgb_reduced, X_reduced.shape[1])

shap_importance_xgb_reduced = pd.DataFrame({
    'feature': list(X_reduced.columns),
    'importance': list(shap_mean_xgb_reduced)
}).sort_values('importance', ascending=False)
top5_xgb_shap = shap_importance_xgb_reduced['feature'].head(5).tolist()
print(f"Top 5 features: {top5_xgb_shap}")

# 5. FA - Remove V30 (highest in top6_fa) and re-select top 5
print("\n5. FA on Reduced Dataset (Removing V30)")
highest_fa = top6_fa[0]  # Get the highest feature from top6_fa
print(f"Removing highest FA feature: {highest_fa}")
X_reduced_fa = X.drop(columns=[highest_fa])
print(f"FA reduced dataset shape: {X_reduced_fa.shape}")

fa_reduced = FeatureAgglomeration(n_clusters=5, linkage='average')
fa_reduced.fit(X_reduced_fa)

feature_clusters_reduced_fa = pd.DataFrame({
    'feature': X_reduced_fa.columns,
    'cluster': fa_reduced.labels_
})

feature_variance_reduced_fa = X_reduced_fa.var()
feature_clusters_reduced_fa['variance'] = feature_clusters_reduced_fa['feature'].map(feature_variance_reduced_fa)

top5_fa = feature_clusters_reduced_fa.nlargest(5, 'variance')['feature'].tolist()
print(f"Top 5 features: {top5_fa}")

# 6. HVGS - Remove V30 (highest in top6_hvgs) and re-select top 5
print("\n6. HVGS on Reduced Dataset (Removing V30)")
highest_hvgs = top6_hvgs[0]  # Get the highest feature from top6_hvgs
print(f"Removing highest HVGS feature: {highest_hvgs}")
X_reduced_hvgs = X.drop(columns=[highest_hvgs])
print(f"HVGS reduced dataset shape: {X_reduced_hvgs.shape}")

feature_variance_hvgs_reduced = X_reduced_hvgs.var().sort_values(ascending=False)
top5_hvgs = feature_variance_hvgs_reduced.head(5).index.tolist()
print(f"Top 5 features: {top5_hvgs}")

# 7. Spearman on reduced dataset
print("\n7. Spearman on Reduced Dataset")
spearman_scores_reduced = []
for col in X_reduced.columns:
    corr, _ = spearmanr(X_reduced[col], y)
    spearman_scores_reduced.append(abs(corr))
spearman_importance_reduced = pd.DataFrame({
    'feature': X_reduced.columns,
    'importance': spearman_scores_reduced
}).sort_values('importance', ascending=False)
top5_spearman = spearman_importance_reduced['feature'].head(5).tolist()
print(f"Top 5 features: {top5_spearman}")

#============================================
# Add top 5 features to results
#============================================
results[0]['Top5_Features'] = ', '.join(top5_rf)
results[1]['Top5_Features'] = ', '.join(top5_xgb)
results[2]['Top5_Features'] = ', '.join(top5_rf_shap)
results[3]['Top5_Features'] = ', '.join(top5_xgb_shap)
results[4]['Top5_Features'] = ', '.join(top5_fa)
results[5]['Top5_Features'] = ', '.join(top5_hvgs)
results[6]['Top5_Features'] = ', '.join(top5_spearman)

#============================================
# Create summary table and save
#============================================
print("\n" + "="*50)
print("SUMMARY TABLE")
print("="*50)

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# Save to CSV
results_df.to_csv('result.csv', index=False)
print("\nResults saved to 'result.csv'")
