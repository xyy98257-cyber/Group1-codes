# -*- coding: utf-8 -*-
"""
Created on Fri Oct 24 00:39:03 2025

@author: Xy
"""


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from xgboost import XGBRegressor
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings('ignore')


url = "data subset2.csv"
df = pd.read_csv(url)
print(df.head())

# Read data
file_path = r"data subset2.csv"
data = pd.read_csv(file_path)

print("Data shape:", data.shape)
print("Column names:", data.columns.tolist())

# Use new variable combination
selected_columns = {
    'gini': 'Gini index (World Bank estimate) - SI.POV.GINI',
    'gdp': 'GDP (current US$) - NY.GDP.MKTP.CD',
    'savings': 'Gross savings (% of GDP) - NY.GNS.ICTR.ZS',
    'income': 'Income Classification (World Bank Definition)',
    'renewable': 'Renewable energy consumption (% of total final energy consumption) - EG.FEC.RNEW.ZS',
    'as1': 'Adjusted savings: particulate emission damage (% of GNI) - NY.ADJ.DPEM.GN.ZS',
    'as2':'Adjusted savings: carbon dioxide damage (% of GNI) - NY.ADJ.DCO2.GN.ZS'
}

# Check if new variables exist
print("\nChecking new variables:")
for key, col in selected_columns.items():
    exists = col in data.columns
    print(f"{key}: {col} - {'Exists' if exists else 'Missing'}")

# Data preprocessing
data_clean = data[list(selected_columns.values())].dropna()
print(f"\nCleaned data size: {len(data_clean)}")
print(f"Original data size: {len(data)}")
print(f"Removed missing rows: {len(data) - len(data_clean)}")

# Encode categorical variable
le = LabelEncoder()
data_clean['INCOME_LEVEL_encoded'] = le.fit_transform(data_clean[selected_columns['income']])
print("Income level encoding mapping:", dict(zip(le.classes_, le.transform(le.classes_))))

# Prepare features and target variable
feature_columns = [
    selected_columns['gini'],
    selected_columns['gdp'], 
    selected_columns['savings'],
    selected_columns['as1'],
    selected_columns['as2'],
    'INCOME_LEVEL_encoded'
]

X = data_clean[feature_columns]
y = data_clean[selected_columns['renewable']]

print(f"\nFeature matrix shape: {X.shape}")
print(f"Target variable shape: {y.shape}")

import os
import tempfile
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV, train_test_split

# Set global plot style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context('talk')  # 'paper', 'notebook', 'talk', or 'poster'
sns.set_palette('Set2')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['axes.facecolor'] = '#FAFAFA'
plt.rcParams['axes.edgecolor'] = '#CCCCCC'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

# -------------------------------
# 1. Set a safe temporary folder
# -------------------------------
ascii_temp = r"D:\temp_joblib"  # must exist or will be created
os.makedirs(ascii_temp, exist_ok=True)
os.environ['JOBLIB_TEMP_FOLDER'] = ascii_temp

# Check feature correlations
plt.figure(figsize=(10, 8))
correlation_matrix = X.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
            square=True, fmt='.2f')
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.show()

# Split train and test sets (NO STANDARDIZATION)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {X_train.shape}")
print(f"Test set size: {X_test.shape}")

# 1. Decision Tree Regression
print("\n" + "="*50)
print("Decision Tree Regression")
print("="*50)
dt_param_grid = {
    'max_depth': [3, 5, 7, 10, 15],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

dt_model = DecisionTreeRegressor(random_state=42)
dt_grid = GridSearchCV(dt_model, dt_param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
dt_grid.fit(X_train, y_train)

print(f"Best parameters: {dt_grid.best_params_}")
print(f"Best cross-validation score (MSE): {-dt_grid.best_score_:.4f}")

dt_best = dt_grid.best_estimator_
y_pred_dt = dt_best.predict(X_test)

# 2. Random Forest Regression
print("\n" + "="*50)
print("Random Forest Regression")
print("="*50)
rf_param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

rf_model = RandomForestRegressor(random_state=42)
rf_grid = GridSearchCV(rf_model, rf_param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
rf_grid.fit(X_train, y_train)

print(f"Best parameters: {rf_grid.best_params_}")
print(f"Best cross-validation score (MSE): {-rf_grid.best_score_:.4f}")

rf_best = rf_grid.best_estimator_
y_pred_rf = rf_best.predict(X_test)

# 3. XGBoost Regression
print("\n" + "="*50)
print("XGBoost Regression")
print("="*50)
xgb_param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.2],
    'subsample': [0.8, 0.9, 1.0]
}

xgb_model = XGBRegressor(random_state=42)
xgb_grid = GridSearchCV(xgb_model, xgb_param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
xgb_grid.fit(X_train, y_train)

print(f"Best parameters: {xgb_grid.best_params_}")
print(f"Best cross-validation score (MSE): {-xgb_grid.best_score_:.4f}")

xgb_best = xgb_grid.best_estimator_
y_pred_xgb = xgb_best.predict(X_test)



# 4. Deep Forest Regression
print("\n" + "="*50)
print("Deep Forest Regression")
print("="*50)
try:
    from deepforest import CascadeForestRegressor
    
    df_model = CascadeForestRegressor(random_state=42, n_jobs=-1)
    print("Training deep forest model, this may take some time...")
    df_model.fit(X_train, y_train)
    y_pred_df = df_model.predict(X_test)
    
    # Ensure predictions are 1-dimensional
    if y_pred_df.ndim > 1:
        y_pred_df = y_pred_df.flatten()
    
    df_available = True
    print("Deep forest model training completed!")
except ImportError:
    print("deep-forest library not installed, skipping deep forest model")
    print("Please install using: pip install deep-forest")
    df_available = False
except Exception as e:
    print(f"Error training deep forest: {e}")
    df_available = False

# Evaluate models
def evaluate_model(y_true, y_pred, model_name):
    # Ensure y_pred is 1-dimensional
    if y_pred.ndim > 1:
        y_pred = y_pred.flatten()
    
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    print(f"{model_name} Evaluation Results:")
    print(f"  MSE: {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  R²: {r2:.4f}")
    print()
    
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R2': r2}

# Evaluate all models
print("\n" + "="*50)
print("Model Performance Evaluation")
print("="*50)

results = {}
results['Decision Tree'] = evaluate_model(y_test, y_pred_dt, "Decision Tree")
results['Random Forest'] = evaluate_model(y_test, y_pred_rf, "Random Forest")
results['XGBoost'] = evaluate_model(y_test, y_pred_xgb, "XGBoost")

if df_available:
    results['Deep Forest'] = evaluate_model(y_test, y_pred_df, "Deep Forest")

# Visualization results

# Ensure all predictions are 1-dimensional
y_pred_dt_flat = y_pred_dt.flatten() if y_pred_dt.ndim > 1 else y_pred_dt
y_pred_rf_flat = y_pred_rf.flatten() if y_pred_rf.ndim > 1 else y_pred_rf
y_pred_xgb_flat = y_pred_xgb.flatten() if y_pred_xgb.ndim > 1 else y_pred_xgb

# ===================================================
# 1. Predicted vs Actual Values
# ===================================================
plt.figure(figsize=(8, 6))
plt.scatter(y_test.values, y_pred_dt_flat, alpha=0.5, label='Decision Tree', color='blue')
plt.scatter(y_test.values, y_pred_rf_flat, alpha=0.5, label='Random Forest', color='orange')
plt.scatter(y_test.values, y_pred_xgb_flat, alpha=0.5, label='XGBoost', color='grey')

if df_available:
    y_pred_df_flat = y_pred_df.flatten() if y_pred_df.ndim > 1 else y_pred_df
    plt.scatter(y_test.values, y_pred_df_flat, alpha=0.5, label='Deep Forest', color='#4ECDC4')

plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.title('Predicted vs Actual Values')
plt.legend()
plt.show()

# ===================================================
# 2. Residual Plot
# ===================================================
plt.figure(figsize=(8, 6))
residuals_dt = y_test.values - y_pred_dt_flat
residuals_rf = y_test.values - y_pred_rf_flat
residuals_xgb = y_test.values - y_pred_xgb_flat

plt.scatter(y_pred_dt_flat, residuals_dt, alpha=0.5, label='Decision Tree', color='blue')
plt.scatter(y_pred_rf_flat, residuals_rf, alpha=0.5, label='Random Forest', color='orange')
plt.scatter(y_pred_xgb_flat, residuals_xgb, alpha=0.5, label='XGBoost', color='grey')

if df_available:
    residuals_df = y_test.values - y_pred_df_flat
    plt.scatter(y_pred_df_flat, residuals_df, alpha=0.5, label='Deep Forest', color='#4ECDC4')

plt.axhline(y=0, color='k', linestyle='--')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.legend()
plt.show()

# ===================================================
# 3. Model Performance Comparison - RMSE
# ===================================================
plt.figure(figsize=(8, 6))
models = list(results.keys())
rmse_scores = [results[model]['RMSE'] for model in models]

colors_bar = ['lightblue','#4ECDC4','lightgrey','#FF6B6B'][:len(models)]
bars = plt.bar(models, rmse_scores, color=colors_bar)
plt.ylabel('RMSE')
plt.title('Model RMSE Comparison')
plt.xticks(rotation=45)

# Add value labels on bars
for bar, score in zip(bars, rmse_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
             f'{score:.4f}', ha='center', va='bottom')

plt.show()

# 4. Model Performance Comparison - R²
r2_scores = [results[model]['R2'] for model in models]

bars = plt.bar(models, r2_scores, color=colors_bar)
plt.ylabel('R² Score')
plt.title('Model R² Comparison')
plt.xticks(rotation=45)

# Add value labels on bars
for bar, score in zip(bars, r2_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{score:.4f}', ha='center', va='bottom')

# Find best model
best_model = min(results, key=lambda x: results[x]['RMSE'])
print(f"\nBest Model: {best_model}")
print(f"Best RMSE: {results[best_model]['RMSE']:.4f}")
print(f"Best R²: {results[best_model]['R2']:.4f}")

# Model ranking
print("\nModel Ranking (by RMSE):")
sorted_models = sorted(results.items(), key=lambda x: x[1]['RMSE'])
for i, (model, metrics) in enumerate(sorted_models, 1):
    print(f"{i}. {model}: RMSE = {metrics['RMSE']:.4f}, R² = {metrics['R2']:.4f}")

plt.tight_layout()
plt.show()


# Overfitting test
# Compare Train vs Test Scores
from deepforest import CascadeForestRegressor

model = CascadeForestRegressor(random_state=42)
model.fit(X_train, y_train) 

from sklearn.metrics import mean_squared_error, r2_score
# Predict on train and test sets
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

# Compute metrics
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)
train_mse = mean_squared_error(y_train, y_pred_train)
test_mse = mean_squared_error(y_test, y_pred_test)

print(f"R² (Train): {train_r2:.4f}")
print(f"R² (Test):  {test_r2:.4f}")
print(f"MSE (Train): {train_mse:.4f}")
print(f"MSE (Test):  {test_mse:.4f}")


# ============================================================================
# Feature Importance Analysis
# ============================================================================

print("\n" + "="*60)
print("Feature Importance Analysis")
print("="*60)

# Create feature names list
feature_names = ['Gini Index',  'GDP', 'Gross savings', 'Income Classification','AS1','AS2']

# 1. Random Forest Feature Importance
print("\n1. Random Forest Feature Importance:")
rf_importance = rf_best.feature_importances_
for name, importance in zip(feature_names, rf_importance):
    print(f"  {name}: {importance:.4f}")

# 2. XGBoost Feature Importance
print("\n2. XGBoost Feature Importance:")
xgb_importance = xgb_best.feature_importances_
for name, importance in zip(feature_names, xgb_importance):
    print(f"  {name}: {importance:.4f}")

# 3. Deep Forest Feature Importance
if df_available:
    print("\n3. Deep Forest Feature Importance:")
    try:
        if hasattr(df_model, 'feature_importances_'):
            df_importance = df_model.feature_importances_
            for name, importance in zip(feature_names, df_importance):
                print(f"  {name}: {importance:.4f}")
        else:
            print("  Deep forest model doesn't provide feature importance directly, using permutation importance")
            
            n_samples = min(100, len(X_test))
            indices = np.random.choice(len(X_test), n_samples, replace=False)
            X_test_sample = X_test.iloc[indices] if hasattr(X_test, 'iloc') else X_test[indices]
            y_test_sample = y_test.iloc[indices] if hasattr(y_test, 'iloc') else y_test[indices]
            
            perm_importance = permutation_importance(
                df_model, X_test_sample, y_test_sample, 
                n_repeats=10, random_state=42, n_jobs=-1
            )
            df_importance = perm_importance.importances_mean
            for name, importance in zip(feature_names, df_importance):
                print(f"  {name}: {importance:.4f}")
                
    except Exception as e:
        print(f"  Error calculating deep forest feature importance: {e}")
        df_importance = np.array([1/6.1/6,1/6,1/6.1/6,1/6])  # Equal distribution as fallback
        
# =====================================================
# Create Feature Importance Visualizations
# =====================================================

plt.figure(figsize=(45, 15))
plt.rc('font', size=10)

# 1. Random Forest Feature Importance
plt.subplot(1, 3, 1)
sorted_idx_rf = np.argsort(rf_importance)
colors_rf = sns.color_palette("Blues_r", len(feature_names))
plt.barh(range(len(feature_names)), rf_importance[sorted_idx_rf], color=colors_rf)
plt.yticks(range(len(feature_names)), np.array(feature_names)[sorted_idx_rf])
plt.xlabel('Feature Importance')
plt.title('Random Forest Feature Importance')

for i, v in enumerate(rf_importance[sorted_idx_rf]):
    plt.text(v + 0.005, i, f'{v:.3f}', va='center')

# 2. XGBoost Feature Importance
plt.subplot(1, 3, 2)
sorted_idx_xgb = np.argsort(xgb_importance)
colors_xgb = sns.color_palette("Reds_r", len(feature_names))
plt.barh(range(len(feature_names)), xgb_importance[sorted_idx_xgb], color=colors_xgb)
plt.yticks(range(len(feature_names)), np.array(feature_names)[sorted_idx_xgb])
plt.xlabel('Feature Importance')
plt.title('XGBoost Feature Importance')

for i, v in enumerate(xgb_importance[sorted_idx_xgb]):
    plt.text(v + 0.005, i, f'{v:.3f}', va='center')

# 3. Deep Forest Feature Importance (if available)
if df_available:
    plt.subplot(1, 3, 3)
    sorted_idx_df = np.argsort(df_importance)
    colors_df = sns.color_palette("Greens_r", len(feature_names))
    plt.barh(range(len(feature_names)), df_importance[sorted_idx_df], color=colors_df)
    plt.yticks(range(len(feature_names)), np.array(feature_names)[sorted_idx_df])
    plt.xlabel('Feature Importance')
    plt.title('Deep Forest Feature Importance')

    for i, v in enumerate(df_importance[sorted_idx_df]):
        plt.text(v + 0.005, i, f'{v:.3f}', va='center')

plt.tight_layout()
plt.show()

# =====================================================
# 4. Separate Figure for Feature Importance Comparison
# =====================================================

plt.figure(figsize=(15, 8))
x = np.arange(len(feature_names))
width = 0.25

plt.bar(x - width, rf_importance, width, label='Random Forest', color='skyblue', alpha=0.8)
plt.bar(x, xgb_importance, width, label='XGBoost', color='lightcoral', alpha=0.8)
if df_available:
    plt.bar(x + width, df_importance, width, label='Deep Forest', color='lightgreen', alpha=0.8)

plt.xlabel('Features')
plt.ylabel('Importance')
plt.title('Feature Importance Comparison Across Models')
plt.xticks(x, feature_names, rotation=45)
plt.legend()
plt.tight_layout()
plt.show()

# 5. Feature Importance Heatmap
importance_data = {
    'Random Forest': rf_importance,
    'XGBoost': xgb_importance
}
if df_available:
    importance_data['Deep Forest'] = df_importance

importance_df = pd.DataFrame(importance_data, index=feature_names)
sns.heatmap(importance_df, annot=True, cmap='YlOrRd', fmt='.3f', 
            cbar_kws={'label': 'Feature Importance'})
plt.title('Feature Importance Heatmap')

plt.figure(figsize=(12, 9))
sns.heatmap(
    importance_df,
    annot=True,
    fmt='.3f',
    cmap='coolwarm',
    linewidths=0.4,
    linecolor='white',
    cbar_kws={'label': 'Feature Importance'},
    annot_kws={'size': 11, 'weight': 'bold', 'color': 'black'}
)
plt.title('Feature Importance Heatmap Across Models', fontsize=18, fontweight='bold', pad=15)
plt.xlabel('Model', fontsize=14)
plt.ylabel('Feature', fontsize=14)
plt.xticks(rotation=0, fontsize=12)
plt.yticks(rotation=0, fontsize=12)
plt.tight_layout()
plt.show()


# 6. Cumulative Feature Importance
models_to_plot = ['Random Forest', 'XGBoost']
if df_available:
    models_to_plot.append('Deep Forest')

for i, model in enumerate(models_to_plot):
    if model == 'Random Forest':
        importances = rf_importance
    elif model == 'XGBoost':
        importances = xgb_importance
    elif model == 'Deep Forest':
        importances = df_importance
    
    # Sort by importance
    sorted_indices = np.argsort(importances)[::-1]
    sorted_importances = importances[sorted_indices]
    sorted_features = np.array(feature_names)[sorted_indices]
    
    # Calculate cumulative importance
    cumulative_importance = np.cumsum(sorted_importances)
    
    plt.plot(range(1, len(feature_names) + 1), cumulative_importance, 
             marker='o', label=model, linewidth=2)

plt.axhline(y=0.8, color='red', linestyle='--', alpha=0.7, label='80% Threshold')
plt.axhline(y=0.9, color='orange', linestyle='--', alpha=0.7, label='90% Threshold')
plt.axhline(y=0.95, color='green', linestyle='--', alpha=0.7, label='95% Threshold')

plt.xlabel('Number of Features')
plt.ylabel('Cumulative Importance')
plt.title('Cumulative Feature Importance')
plt.xticks(range(1, len(feature_names) + 1))
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# Feature Importance Analysis Summary
print("\n" + "="*60)
print("Feature Importance Analysis Summary")
print("="*60)

# Find most important feature in each model
rf_most_important = feature_names[np.argmax(rf_importance)]
xgb_most_important = feature_names[np.argmax(xgb_importance)]

print(f"\nMost important feature in Random Forest: {rf_most_important} (Importance: {np.max(rf_importance):.4f})")
print(f"Most important feature in XGBoost: {xgb_most_important} (Importance: {np.max(xgb_importance):.4f})")

if df_available:
    df_most_important = feature_names[np.argmax(df_importance)]
    print(f"Most important feature in Deep Forest: {df_most_important} (Importance: {np.max(df_importance):.4f})")


# Analyze feature importance consistency
print("\nFeature Importance Consistency Analysis:")
all_importances = [rf_importance, xgb_importance]
if df_available:
    all_importances.append(df_importance)

# Calculate average rank for each feature
rankings = []
for importance in all_importances:
    ranks = np.argsort(np.argsort(importance)) + 1  # Rank starting from 1
    rankings.append(ranks)

avg_ranks = np.mean(rankings, axis=0)
print("Average rank for each feature:")
for name, avg_rank in zip(feature_names, avg_ranks):
    print(f"  {name}: {avg_rank:.2f}")

# Find the most consistently important feature
most_consistent = feature_names[np.argmin(avg_ranks)]
print(f"\nMost consistently important feature: {most_consistent} (Average rank: {np.min(avg_ranks):.2f})")


# Create feature importance ranking heatmap
plt.figure(figsize=(12, 11))
ranking_data = []
model_names = ['Random Forest', 'XGBoost']
if df_available:
    model_names.append('Deep Forest')

for i, model in enumerate(model_names):
    if model == 'Random Forest':
        importance = rf_importance
    elif model == 'XGBoost':
        importance = xgb_importance
    elif model == 'Deep Forest':
        importance = df_importance
    
    # Get rankings (1 means most important)
    ranks = len(feature_names) - np.argsort(np.argsort(importance))
    ranking_data.append(ranks)

ranking_df = pd.DataFrame(ranking_data, index=model_names, columns=feature_names)
sns.heatmap(ranking_df, annot=True, cmap='Blues_r', fmt='d')
cbar_kws={'label': 'Rank (1=Most Important)'}
plt.title('Feature Ranking Heatmap Across Models\n(Smaller numbers indicate higher rank/more importance)')
plt.tight_layout()
plt.show()

print("\nModel training and feature importance analysis with new feature combination completed!")


