#!/usr/bin/env python3
"""
Customer Churn Prediction Analysis with Multiple Random Seeds

This script performs comprehensive customer churn prediction analysis using Random Forest 
and XGBoost algorithms with different data resampling techniques (Original, SMOTE, SMOTEENN).

USAGE MODES:
1. Fast Mode (default): Uses pre-calculated hyperparameters from CSV file
   - Run: python churn_analysis.py
   - Or in code: run_with_precalculated_params()
   - Or in code: main(use_precalculated_params=True)

2. Full Cross-Validation Mode: Performs hyperparameter tuning via cross-validation
   - In code: run_with_cross_validation()
   - Or in code: main(use_precalculated_params=False)

CONFIGURATION:
- By default, the script uses pre-calculated hyperparameters from 'results/best_hyperparameters.csv'
- If the CSV file is not found, it automatically falls back to cross-validation
- The script tests multiple random seeds for robust evaluation

OUTPUT:
- Visualizations saved to 'visualizations/' folder
- Results and hyperparameters saved to 'results/' folder
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os
import ast
import shutil
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN
from scipy.stats import chi2_contingency
from scipy import stats

# Create visualizations folder
PLOTS_DIR = "visualizations"
if not os.path.exists(PLOTS_DIR):
    os.makedirs(PLOTS_DIR)

# Create results folder for CSV files
RESULTS_DIR = "results"
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

# Configuration functions for easy usage
def run_with_precalculated_params():
    """Run analysis using pre-calculated hyperparameters (fast mode)"""
    main(use_precalculated_params=True)

def run_with_cross_validation():
    """Run analysis using cross-validation for hyperparameter tuning (slow mode)"""
    main(use_precalculated_params=False)

def load_data(filepath='data/bank_churn.csv'):
    """Load and return the dataset"""
    print("Loading data...")
    df = pd.read_csv(filepath)
    print(f"Data loaded successfully. Shape: {df.shape}")
    return df

def perform_eda(df):
    """Perform basic Exploratory Data Analysis"""
    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    print("Missing values:\n", df.isnull().sum())
    print("\nData types:")
    df.info()
    print("\nSummary statistics for numerical columns:\n", df.describe())
    print("\nSummary statistics for categorical columns:\n", df.describe(include='object'))
    
    # Distribution of Churn
    plt.figure(figsize=(6, 4))
    sns.countplot(x='churn', data=df)
    plt.title('Distribution of Churn')
    plt.savefig(f'{PLOTS_DIR}/01_churn_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Numerical features histograms
    df[['age', 'credit_score', 'balance', 'estimated_salary']].hist(figsize=(10, 8))
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/02_numerical_features_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Categorical features
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sns.countplot(x='country', data=df)
    plt.title('Distribution of Country')
    plt.subplot(1, 2, 2)
    sns.countplot(x='gender', data=df)
    plt.title('Distribution of Gender')
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/03_categorical_features_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("EDA visualizations saved to visualizations folder")

def prepare_data(df, random_state=42):
    """Prepare data by encoding categorical variables and splitting"""
    print("\n" + "="*60)
    print("DATA PREPARATION")
    print("="*60)
    
    X = df.drop('churn', axis=1)
    y = df['churn']
    
    # Apply one-hot encoding to categorical variables
    X = pd.get_dummies(X, columns=['country', 'gender'], drop_first=True)
    
    # Split the data into train/test BEFORE applying oversampling
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
    
    print(f"Original dataset shape: {X.shape}")
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test, X

def apply_resampling(X_train, y_train, random_state=42):
    """Apply SMOTE and SMOTEENN resampling techniques"""
    print("\n" + "="*60)
    print("APPLYING RESAMPLING TECHNIQUES")
    print("="*60)
    
    # Apply SMOTE
    smote = SMOTE(random_state=random_state)
    X_smote_train, y_smote_train = smote.fit_resample(X_train, y_train)
    
    # Apply SMOTEENN
    smote_enn = SMOTEENN(random_state=random_state)
    X_smoteen_train, y_smoteen_train = smote_enn.fit_resample(X_train, y_train)
    
    print(f"Original training set shape: {X_train.shape}")
    print(f"SMOTE oversampled training set shape: {X_smote_train.shape}")
    print(f"SMOTEENN oversampled training set shape: {X_smoteen_train.shape}")
    
    # Visualize dataset sizes
    dataset_sizes = {
        'Original Train': X_train.shape[0],
        'SMOTE Train': X_smote_train.shape[0], 
        'SMOTEENN Train': X_smoteen_train.shape[0]
    }
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(dataset_sizes.keys(), dataset_sizes.values(), 
                   color=['#1f77b4', '#ff7f0e', '#2ca02c'], alpha=0.8)
    plt.title('Dataset Size Comparison: Original vs SMOTE vs SMOTEENN', fontsize=14, fontweight='bold')
    plt.ylabel('Number of Samples', fontsize=12)
    plt.xlabel('Dataset Type', fontsize=12)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 50,
                 f'{int(height):,}', ha='center', va='bottom', fontweight='bold')
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/04_dataset_size_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Visualize class distributions
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original distribution
    original_counts = y_train.value_counts().sort_index()
    axes[0].pie(original_counts.values, labels=['No Churn', 'Churn'], autopct='%1.1f%%', 
                colors=['lightblue', 'lightcoral'], startangle=90)
    axes[0].set_title('Original Training Data\nClass Distribution')
    
    # SMOTE distribution  
    smote_counts = pd.Series(y_smote_train).value_counts().sort_index()
    axes[1].pie(smote_counts.values, labels=['No Churn', 'Churn'], autopct='%1.1f%%',
                colors=['lightblue', 'lightcoral'], startangle=90)
    axes[1].set_title('SMOTE Training Data\nClass Distribution')
    
    # SMOTEENN distribution
    smoteen_counts = pd.Series(y_smoteen_train).value_counts().sort_index()
    axes[2].pie(smoteen_counts.values, labels=['No Churn', 'Churn'], autopct='%1.1f%%',
                colors=['lightblue', 'lightcoral'], startangle=90)
    axes[2].set_title('SMOTEENN Training Data\nClass Distribution')
    
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/05_class_distribution_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return X_smote_train, y_smote_train, X_smoteen_train, y_smoteen_train

def perform_chi_square_tests(df):
    """Perform Chi-square tests on categorical features"""
    print("\n" + "="*60)
    print("CHI-SQUARE TESTS")
    print("="*60)
    
    categorical_cols = ['country', 'gender', 'credit_card', 'active_member']
    
    for col in categorical_cols:
        contingency_table = pd.crosstab(df[col], df['churn'])
        chi2, p, dof, expected = chi2_contingency(contingency_table)
        print(f"Chi-square test for {col} vs Churn:")
        print(f"  Chi-square statistic: {chi2:.4f}")
        print(f"  P-value: {p:.4f}")
        print(f"  Degrees of freedom: {dof}")
        if p < 0.05:
            print(f"  Result: There is a significant association between {col} and Churn (p < 0.05).")
        else:
            print(f"  Result: There is no significant association between {col} and Churn (p >= 0.05).")
        print("-" * 30)

def perform_grid_search(model, param_grid, X_train_data, y_train_data, dataset_name):
    """Perform grid search for hyperparameter tuning"""
    print(f"\nTuning {model.__class__.__name__} on {dataset_name} dataset...")
    start_time = time.time()
    
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=5,
        scoring='f1',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train_data, y_train_data)
    
    end_time = time.time()
    print(f"Best parameters for {model.__class__.__name__} on {dataset_name}: {grid_search.best_params_}")
    print(f"Best CV F1-score: {grid_search.best_score_:.4f}")
    print(f"Time taken: {end_time - start_time:.2f} seconds")
    
    return grid_search.best_estimator_, grid_search.best_params_

def load_precalculated_hyperparameters(csv_path=None):
    """Load pre-calculated hyperparameters - using hardcoded optimized values"""
    print("Using pre-calculated hyperparameters (hardcoded optimized values)...")
    
    # Hardcoded optimized hyperparameters from previous grid search results
    hyperparameters = {
        'rf_original': {'max_depth': 20, 'min_samples_leaf': 2, 'min_samples_split': 2, 'n_estimators': 50},
        'rf_smote': {'max_depth': 20, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 500},
        'rf_smoteen': {'max_depth': 15, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 250},
        'xgb_original': {'colsample_bytree': 1.0, 'learning_rate': 0.2, 'max_depth': 3, 'subsample': 0.9},
        'xgb_smote': {'colsample_bytree': 0.8, 'learning_rate': 0.2, 'max_depth': 20, 'subsample': 0.8},
        'xgb_smoteen': {'colsample_bytree': 0.8, 'learning_rate': 0.25, 'max_depth': 10, 'subsample': 0.8}
    }
    
    print("Successfully loaded pre-calculated hyperparameters:")
    for key, params in hyperparameters.items():
        print(f"  {key}: {params}")
    
    return hyperparameters

def hyperparameter_tuning(X_train, y_train, X_smote_train, y_smote_train, X_smoteen_train, y_smoteen_train, 
                         max_params=None, random_state=42, use_precalculated=True, precalc_csv_path=None):
    """Perform hyperparameter tuning for all models or use pre-calculated parameters"""
    print("\n" + "="*60)
    print("HYPERPARAMETER TUNING")
    print("="*60)
    
    # Try to use pre-calculated hyperparameters if flag is set
    if use_precalculated:
        precalc_params = load_precalculated_hyperparameters(precalc_csv_path)
        
        if precalc_params is not None:
            print("Using pre-calculated hyperparameters...")
            
            # Create models with pre-calculated parameters
            models = {}
            
            # Random Forest models
            if 'rf_original' in precalc_params:
                models['rf_original'] = RandomForestClassifier(random_state=random_state, **precalc_params['rf_original'])
                print(f"RF Original: {precalc_params['rf_original']}")
            
            if 'rf_smote' in precalc_params:
                models['rf_smote'] = RandomForestClassifier(random_state=random_state, **precalc_params['rf_smote'])
                print(f"RF SMOTE: {precalc_params['rf_smote']}")
            
            if 'rf_smoteen' in precalc_params:
                models['rf_smoteen'] = RandomForestClassifier(random_state=random_state, **precalc_params['rf_smoteen'])
                print(f"RF SMOTEENN: {precalc_params['rf_smoteen']}")
            
            # XGBoost models
            if 'xgb_original' in precalc_params:
                models['xgb_original'] = XGBClassifier(eval_metric='logloss', 
                                                     random_state=random_state, **precalc_params['xgb_original'])
                print(f"XGB Original: {precalc_params['xgb_original']}")
            
            if 'xgb_smote' in precalc_params:
                models['xgb_smote'] = XGBClassifier(eval_metric='logloss', 
                                                  random_state=random_state, **precalc_params['xgb_smote'])
                print(f"XGB SMOTE: {precalc_params['xgb_smote']}")
            
            if 'xgb_smoteen' in precalc_params:
                models['xgb_smoteen'] = XGBClassifier(eval_metric='logloss', 
                                                    random_state=random_state, **precalc_params['xgb_smoteen'])
                print(f"XGB SMOTEENN: {precalc_params['xgb_smoteen']}")
            
            # Train the models with their respective datasets
            print("\nTraining models with pre-calculated hyperparameters...")
            
            if 'rf_original' in models:
                models['rf_original'].fit(X_train, y_train)
                print("✓ Random Forest (Original) trained")
            
            if 'rf_smote' in models:
                models['rf_smote'].fit(X_smote_train, y_smote_train)
                print("✓ Random Forest (SMOTE) trained")
            
            if 'rf_smoteen' in models:
                models['rf_smoteen'].fit(X_smoteen_train, y_smoteen_train)
                print("✓ Random Forest (SMOTEENN) trained")
            
            if 'xgb_original' in models:
                models['xgb_original'].fit(X_train, y_train)
                print("✓ XGBoost (Original) trained")
            
            if 'xgb_smote' in models:
                models['xgb_smote'].fit(X_smote_train, y_smote_train)
                print("✓ XGBoost (SMOTE) trained")
            
            if 'xgb_smoteen' in models:
                models['xgb_smoteen'].fit(X_smoteen_train, y_smoteen_train)
                print("✓ XGBoost (SMOTEENN) trained")
            
            print("All models trained successfully with pre-calculated hyperparameters!")
            return models
        else:
            print("Pre-calculated hyperparameters not available. Proceeding with cross-validation...")
    
    # Fallback to original cross-validation approach
    print("Performing hyperparameter tuning via cross-validation...")
    
    # Define parameter grids
    rf_param_grid = {
        'max_depth': [1, 2, 3, 4, 5, 6, 8, 10, 15, 20],
        'n_estimators': [50, 100, 150, 200, 250, 300, 350, 400, 450, 500],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4, 6, 8, 10]
    }
    
    xgb_param_grid = {
        'max_depth': [1, 2, 3, 4, 5, 6, 8, 10, 15, 20],
        'learning_rate': [0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0]
    }
    if max_params:
        # Limit the number of parameters if max_params is specified
        rf_param_grid = {k: v[:max_params] for k, v in rf_param_grid.items()}
        xgb_param_grid = {k: v[:max_params] for k, v in xgb_param_grid.items()}
    print("Starting hyperparameter tuning...")
    print("This may take several minutes to complete...")
    
    # Random Forest tuning
    print("\nRANDOM FOREST HYPERPARAMETER TUNING")
    print("="*60)
    
    rf_original_best, rf_original_params = perform_grid_search(
        RandomForestClassifier(random_state=random_state), rf_param_grid, X_train, y_train, "Original"
    )
    
    rf_smote_best, rf_smote_params = perform_grid_search(
        RandomForestClassifier(random_state=random_state), rf_param_grid, X_smote_train, y_smote_train, "SMOTE"
    )
    
    rf_smoteen_best, rf_smoteen_params = perform_grid_search(
        RandomForestClassifier(random_state=random_state), rf_param_grid, X_smoteen_train, y_smoteen_train, "SMOTEENN"
    )
    
    # XGBoost tuning
    print("\nXGBOOST HYPERPARAMETER TUNING")
    print("="*60)
    
    xgb_original_best, xgb_original_params = perform_grid_search(
        XGBClassifier(eval_metric='logloss', random_state=random_state), 
        xgb_param_grid, X_train, y_train, "Original"
    )
    
    xgb_smote_best, xgb_smote_params = perform_grid_search(
        XGBClassifier(eval_metric='logloss', random_state=random_state), 
        xgb_param_grid, X_smote_train, y_smote_train, "SMOTE"
    )
    
    xgb_smoteen_best, xgb_smoteen_params = perform_grid_search(
        XGBClassifier(eval_metric='logloss', random_state=random_state), 
        xgb_param_grid, X_smoteen_train, y_smoteen_train, "SMOTEENN"
    )
    
    # Save best parameters summary
    best_params_summary = {
        'Model': ['Random Forest', 'Random Forest', 'Random Forest', 'XGBoost', 'XGBoost', 'XGBoost'],
        'Dataset': ['Original', 'SMOTE', 'SMOTEENN', 'Original', 'SMOTE', 'SMOTEENN'],
        'Best Parameters': [
            str(rf_original_params),
            str(rf_smote_params), 
            str(rf_smoteen_params),
            str(xgb_original_params),
            str(xgb_smote_params),
            str(xgb_smoteen_params)
        ]
    }
    
    params_df = pd.DataFrame(best_params_summary)
    params_df.to_csv(f'{RESULTS_DIR}/best_hyperparameters.csv', index=False)
    print(f"\nBest parameters saved to '{RESULTS_DIR}/best_hyperparameters.csv'")
    
    return {
        'rf_original': rf_original_best,
        'rf_smote': rf_smote_best,
        'rf_smoteen': rf_smoteen_best,
        'xgb_original': xgb_original_best,
        'xgb_smote': xgb_smote_best,
        'xgb_smoteen': xgb_smoteen_best
    }

def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate a model and return metrics"""
    y_pred = model.predict(X_test)
    
    conf_matrix = confusion_matrix(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nPerformance metrics for {model_name}:")
    print("Confusion Matrix:\n", conf_matrix)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    
    return {
        'predictions': y_pred,
        'confusion_matrix': conf_matrix,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

def create_individual_model_visualization(conf_matrix, accuracy, precision, recall, f1, model_name, save_name):
    """Create individual model performance visualization"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Confusion Matrix
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', ax=ax1,
                xticklabels=['No Churn', 'Churn'], yticklabels=['No Churn', 'Churn'])
    ax1.set_title(f'{model_name}\nConfusion Matrix', fontweight='bold')
    ax1.set_xlabel('Predicted')
    ax1.set_ylabel('Actual')
    
    # Performance Metrics Bar Chart
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    values = [accuracy, precision, recall, f1]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    bars = ax2.bar(metrics, values, color=colors, alpha=0.8)
    ax2.set_title(f'{model_name}\nPerformance Metrics', fontweight='bold')
    ax2.set_ylabel('Score')
    ax2.set_ylim(0, 1)
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                 f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    plt.close()

def copy_general_visualizations_to_seed(seed):
    """Copy general visualizations to seed-specific folder"""
    import shutil
    
    seed_dir = f"{PLOTS_DIR}/seed_{seed}"
    
    # List of general visualizations to copy (only basic EDA, not resampling-specific)
    general_viz_files = [
        '01_churn_distribution.png',
        '02_numerical_features_distribution.png', 
        '03_categorical_features_distribution.png'
        # Note: 04_dataset_size_comparison.png and 05_class_distribution_comparison.png 
        # will be generated individually for each seed
    ]
    
    # Copy general visualizations if they exist
    for viz_file in general_viz_files:
        source_path = f"{PLOTS_DIR}/{viz_file}"
        dest_path = f"{seed_dir}/{viz_file}"
        
        if os.path.exists(source_path):
            shutil.copy2(source_path, dest_path)
            print(f"  Copied {viz_file} to seed_{seed} folder")

def create_seed_specific_resampling_visualizations(X_train, y_train, X_smote_train, y_smote_train, X_smoteen_train, y_smoteen_train, seed):
    """Create seed-specific resampling comparison visualizations"""
    seed_dir = f"{PLOTS_DIR}/seed_{seed}"
    
    # Visualize dataset sizes for this specific seed
    dataset_sizes = {
        'Original Train': X_train.shape[0],
        'SMOTE Train': X_smote_train.shape[0], 
        'SMOTEENN Train': X_smoteen_train.shape[0]
    }
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(dataset_sizes.keys(), dataset_sizes.values(), 
                   color=['#1f77b4', '#ff7f0e', '#2ca02c'], alpha=0.8)
    plt.title(f'Dataset Size Comparison (Seed {seed}): Original vs SMOTE vs SMOTEENN', fontsize=14, fontweight='bold')
    plt.ylabel('Number of Samples', fontsize=12)
    plt.xlabel('Dataset Type', fontsize=12)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 50,
                 f'{int(height):,}', ha='center', va='bottom', fontweight='bold')
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{seed_dir}/04_dataset_size_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Visualize class distributions for this specific seed
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original distribution
    original_counts = y_train.value_counts().sort_index()
    axes[0].pie(original_counts.values, labels=['No Churn', 'Churn'], autopct='%1.1f%%', 
                colors=['lightblue', 'lightcoral'], startangle=90)
    axes[0].set_title(f'Original Training Data (Seed {seed})\nClass Distribution')
    
    # SMOTE distribution  
    smote_counts = pd.Series(y_smote_train).value_counts().sort_index()
    axes[1].pie(smote_counts.values, labels=['No Churn', 'Churn'], autopct='%1.1f%%',
                colors=['lightblue', 'lightcoral'], startangle=90)
    axes[1].set_title(f'SMOTE Training Data (Seed {seed})\nClass Distribution')
    
    # SMOTEENN distribution
    smoteen_counts = pd.Series(y_smoteen_train).value_counts().sort_index()
    axes[2].pie(smoteen_counts.values, labels=['No Churn', 'Churn'], autopct='%1.1f%%',
                colors=['lightblue', 'lightcoral'], startangle=90)
    axes[2].set_title(f'SMOTEENN Training Data (Seed {seed})\nClass Distribution')
    
    plt.tight_layout()
    plt.savefig(f'{seed_dir}/05_class_distribution_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Created seed-specific resampling visualizations for seed {seed}")

def create_seed_specific_visualizations(results, seed, X_train, y_train, X_smote_train, y_smote_train, X_smoteen_train, y_smoteen_train):
    """Create comprehensive visualizations for a specific seed"""
    print(f"\nCreating visualizations for seed {seed}...")
    
    # Create seed-specific directory
    seed_dir = f"{PLOTS_DIR}/seed_{seed}"
    if not os.path.exists(seed_dir):
        os.makedirs(seed_dir)
    
    # Copy general EDA visualizations to this seed folder (only basic EDA, not resampling-specific)
    copy_general_visualizations_to_seed(seed)
    
    # Create seed-specific resampling visualizations
    create_seed_specific_resampling_visualizations(X_train, y_train, X_smote_train, y_smote_train, X_smoteen_train, y_smoteen_train, seed)
    
    # Individual model visualizations for this seed (numbered starting from 06)
    model_names = [
        ('rf_original', 'Random Forest - Original Data'),
        ('rf_smote', 'Random Forest - SMOTE Data'),
        ('rf_smoteen', 'Random Forest - SMOTEENN Data'),
        ('xgb_original', 'XGBoost - Original Data'),
        ('xgb_smote', 'XGBoost - SMOTE Data'),
        ('xgb_smoteen', 'XGBoost - SMOTEENN Data')
    ]
    
    # Create individual model visualizations
    for i, (model_key, model_name) in enumerate(model_names, 6):  # Start from 06
        result = results[model_key]
        create_individual_model_visualization(
            result['confusion_matrix'],
            result['accuracy'],
            result['precision'],
            result['recall'],
            result['f1_score'],
            f"{model_name} (Seed {seed})",
            f"{seed_dir}/{i:02d}_{model_key}_performance.png"
        )
    
    # Overall performance comparison for this seed
    performance_metrics = {
        'RF - Original': {
            'Precision': results['rf_original']['precision'],
            'Recall': results['rf_original']['recall'],
            'F1-score': results['rf_original']['f1_score']
        },
        'RF - SMOTE': {
            'Precision': results['rf_smote']['precision'],
            'Recall': results['rf_smote']['recall'],
            'F1-score': results['rf_smote']['f1_score']
        },
        'RF - SMOTEENN': {
            'Precision': results['rf_smoteen']['precision'],
            'Recall': results['rf_smoteen']['recall'],
            'F1-score': results['rf_smoteen']['f1_score']
        },
        'XGB - Original': {
            'Precision': results['xgb_original']['precision'],
            'Recall': results['xgb_original']['recall'],
            'F1-score': results['xgb_original']['f1_score']
        },
        'XGB - SMOTE': {
            'Precision': results['xgb_smote']['precision'],
            'Recall': results['xgb_smote']['recall'],
            'F1-score': results['xgb_smote']['f1_score']
        },
        'XGB - SMOTEENN': {
            'Precision': results['xgb_smoteen']['precision'],
            'Recall': results['xgb_smoteen']['recall'],
            'F1-score': results['xgb_smoteen']['f1_score']
        }
    }
    
    metrics_df = pd.DataFrame.from_dict(performance_metrics, orient='index')
    
    plt.figure(figsize=(14, 7))
    metrics_df.plot(kind='bar', ax=plt.gca())
    plt.title(f'Model Performance Comparison (Seed {seed})', fontweight='bold', fontsize=14)
    plt.ylabel('Score')
    plt.xticks(rotation=45, ha='right')
    plt.legend(title='Metric')
    plt.tight_layout()
    plt.savefig(f'{seed_dir}/12_overall_performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Confusion matrices comparison for this seed
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    confusion_matrices = {
        'Random Forest - Original': results['rf_original']['confusion_matrix'],
        'Random Forest - SMOTE': results['rf_smote']['confusion_matrix'],
        'Random Forest - SMOTEENN': results['rf_smoteen']['confusion_matrix'],
        'XGBoost - Original': results['xgb_original']['confusion_matrix'],
        'XGBoost - SMOTE': results['xgb_smote']['confusion_matrix'],
        'XGBoost - SMOTEENN': results['xgb_smoteen']['confusion_matrix']
    }
    
    for idx, (title, cm) in enumerate(confusion_matrices.items()):
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                    xticklabels=['No Churn', 'Churn'], yticklabels=['No Churn', 'Churn'])
        axes[idx].set_title(f'{title}', fontweight='bold')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('Actual')
    
    plt.suptitle(f'Confusion Matrices Comparison (Seed {seed})', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{seed_dir}/13_confusion_matrices_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Algorithm comparison for this seed
    rf_comparison_data = {
        'Original': [results['rf_original']['accuracy'], results['rf_original']['precision'], 
                    results['rf_original']['recall'], results['rf_original']['f1_score']],
        'SMOTE': [results['rf_smote']['accuracy'], results['rf_smote']['precision'], 
                 results['rf_smote']['recall'], results['rf_smote']['f1_score']],
        'SMOTEENN': [results['rf_smoteen']['accuracy'], results['rf_smoteen']['precision'], 
                    results['rf_smoteen']['recall'], results['rf_smoteen']['f1_score']]
    }
    
    xgb_comparison_data = {
        'Original': [results['xgb_original']['accuracy'], results['xgb_original']['precision'], 
                    results['xgb_original']['recall'], results['xgb_original']['f1_score']],
        'SMOTE': [results['xgb_smote']['accuracy'], results['xgb_smote']['precision'], 
                 results['xgb_smote']['recall'], results['xgb_smote']['f1_score']],
        'SMOTEENN': [results['xgb_smoteen']['accuracy'], results['xgb_smoteen']['precision'], 
                    results['xgb_smoteen']['recall'], results['xgb_smoteen']['f1_score']]
    }
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 7))
    metrics_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    x = np.arange(len(metrics_labels))
    width = 0.25
    
    # Random Forest comparison
    bars1_rf = ax1.bar(x - width, rf_comparison_data['Original'], width, label='Original', alpha=0.8, color='#1f77b4')
    bars2_rf = ax1.bar(x, rf_comparison_data['SMOTE'], width, label='SMOTE', alpha=0.8, color='#ff7f0e')
    bars3_rf = ax1.bar(x + width, rf_comparison_data['SMOTEENN'], width, label='SMOTEENN', alpha=0.8, color='#2ca02c')
    
    ax1.set_xlabel('Metrics', fontweight='bold')
    ax1.set_ylabel('Score', fontweight='bold')
    ax1.set_title(f'Random Forest Performance (Seed {seed})\nOriginal vs SMOTE vs SMOTEENN', fontweight='bold', fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_labels)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim(0, 1)
    
    # Add value labels for Random Forest
    for bars in [bars1_rf, bars2_rf, bars3_rf]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # XGBoost comparison
    bars1_xgb = ax2.bar(x - width, xgb_comparison_data['Original'], width, label='Original', alpha=0.8, color='#1f77b4')
    bars2_xgb = ax2.bar(x, xgb_comparison_data['SMOTE'], width, label='SMOTE', alpha=0.8, color='#ff7f0e')
    bars3_xgb = ax2.bar(x + width, xgb_comparison_data['SMOTEENN'], width, label='SMOTEENN', alpha=0.8, color='#2ca02c')
    
    ax2.set_xlabel('Metrics', fontweight='bold')
    ax2.set_ylabel('Score', fontweight='bold')
    ax2.set_title(f'XGBoost Performance (Seed {seed})\nOriginal vs SMOTE vs SMOTEENN', fontweight='bold', fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics_labels)
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_ylim(0, 1)
    
    # Add value labels for XGBoost
    for bars in [bars1_xgb, bars2_xgb, bars3_xgb]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{seed_dir}/14_algorithm_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Seed {seed} visualizations saved to {seed_dir}/")
    print(f"  Total images in seed_{seed} folder: 19 (3 basic EDA + 2 seed-specific resampling + 6 individual + 3 seed summary + 5 multi-seed enhanced summary)")

def evaluate_all_models(models, X_test, y_test):
    """Evaluate all models and create visualizations"""
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    results = {}
    
    # Evaluate each model
    model_names = [
        ('rf_original', 'Random Forest - Original Data'),
        ('rf_smote', 'Random Forest - SMOTE Data'),
        ('rf_smoteen', 'Random Forest - SMOTEENN Data'),
        ('xgb_original', 'XGBoost - Original Data'),
        ('xgb_smote', 'XGBoost - SMOTE Data'),
        ('xgb_smoteen', 'XGBoost - SMOTEENN Data')
    ]
    
    for i, (model_key, model_name) in enumerate(model_names):
        results[model_key] = evaluate_model(models[model_key], X_test, y_test, model_name)
        
        # Create individual visualization
        save_name = f"{PLOTS_DIR}/{i+6:02d}_{model_key}_performance.png"
        create_individual_model_visualization(
            results[model_key]['confusion_matrix'],
            results[model_key]['accuracy'],
            results[model_key]['precision'],
            results[model_key]['recall'],
            results[model_key]['f1_score'],
            model_name,
            save_name
        )
    
    return results

def create_comprehensive_visualizations(results):
    """Create comprehensive comparison visualizations"""
    print("\n" + "="*60)
    print("CREATING COMPREHENSIVE VISUALIZATIONS")
    print("="*60)
    
    # Overall performance comparison
    performance_metrics = {
        'Random Forest - Original': {
            'Precision': results['rf_original']['precision'],
            'Recall': results['rf_original']['recall'],
            'F1-score': results['rf_original']['f1_score']
        },
        'Random Forest - SMOTE': {
            'Precision': results['rf_smote']['precision'],
            'Recall': results['rf_smote']['recall'],
            'F1-score': results['rf_smote']['f1_score']
        },
        'Random Forest - SMOTEENN': {
            'Precision': results['rf_smoteen']['precision'],
            'Recall': results['rf_smoteen']['recall'],
            'F1-score': results['rf_smoteen']['f1_score']
        },
        'XGBoost - Original': {
            'Precision': results['xgb_original']['precision'],
            'Recall': results['xgb_original']['recall'],
            'F1-score': results['xgb_original']['f1_score']
        },
        'XGBoost - SMOTE': {
            'Precision': results['xgb_smote']['precision'],
            'Recall': results['xgb_smote']['recall'],
            'F1-score': results['xgb_smote']['f1_score']
        },
        'XGBoost - SMOTEENN': {
            'Precision': results['xgb_smoteen']['precision'],
            'Recall': results['xgb_smoteen']['recall'],
            'F1-score': results['xgb_smoteen']['f1_score']
        }
    }
    
    metrics_df = pd.DataFrame.from_dict(performance_metrics, orient='index')
    
    plt.figure(figsize=(14, 7))
    metrics_df.plot(kind='bar', ax=plt.gca())
    plt.title('Model Performance Comparison')
    plt.ylabel('Score')
    plt.xticks(rotation=45, ha='right')
    plt.legend(title='Metric')
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/12_overall_performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Confusion matrices comparison
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    confusion_matrices = {
        'Random Forest - Original': results['rf_original']['confusion_matrix'],
        'Random Forest - SMOTE': results['rf_smote']['confusion_matrix'],
        'Random Forest - SMOTEENN': results['rf_smoteen']['confusion_matrix'],
        'XGBoost - Original': results['xgb_original']['confusion_matrix'],
        'XGBoost - SMOTE': results['xgb_smote']['confusion_matrix'],
        'XGBoost - SMOTEENN': results['xgb_smoteen']['confusion_matrix']
    }
    
    for i, (title, matrix) in enumerate(confusion_matrices.items()):
        sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues', ax=axes[i])
        axes[i].set_title(title)
        axes[i].set_xlabel('Predicted')
        axes[i].set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/13_confusion_matrices_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Algorithm comparison across datasets
    rf_comparison_data = {
        'Original': [results['rf_original']['accuracy'], results['rf_original']['precision'], 
                     results['rf_original']['recall'], results['rf_original']['f1_score']],
        'SMOTE': [results['rf_smote']['accuracy'], results['rf_smote']['precision'], 
                  results['rf_smote']['recall'], results['rf_smote']['f1_score']],
        'SMOTEENN': [results['rf_smoteen']['accuracy'], results['rf_smoteen']['precision'], 
                     results['rf_smoteen']['recall'], results['rf_smoteen']['f1_score']]
    }
    
    xgb_comparison_data = {
        'Original': [results['xgb_original']['accuracy'], results['xgb_original']['precision'], 
                     results['xgb_original']['recall'], results['xgb_original']['f1_score']],
        'SMOTE': [results['xgb_smote']['accuracy'], results['xgb_smote']['precision'], 
                  results['xgb_smote']['recall'], results['xgb_smote']['f1_score']],
        'SMOTEENN': [results['xgb_smoteen']['accuracy'], results['xgb_smoteen']['precision'], 
                     results['xgb_smoteen']['recall'], results['xgb_smoteen']['f1_score']]
    }
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 7))
    metrics_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    x = np.arange(len(metrics_labels))
    width = 0.25
    
    # Random Forest comparison
    bars1_rf = ax1.bar(x - width, rf_comparison_data['Original'], width, label='Original', alpha=0.8, color='#1f77b4')
    bars2_rf = ax1.bar(x, rf_comparison_data['SMOTE'], width, label='SMOTE', alpha=0.8, color='#ff7f0e')
    bars3_rf = ax1.bar(x + width, rf_comparison_data['SMOTEENN'], width, label='SMOTEENN', alpha=0.8, color='#2ca02c')
    
    ax1.set_xlabel('Metrics', fontweight='bold')
    ax1.set_ylabel('Score', fontweight='bold')
    ax1.set_title('Random Forest Performance Comparison\nOriginal vs SMOTE vs SMOTEENN', fontweight='bold', fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_labels)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim(0, 1)
    
    # Add value labels for Random Forest
    for bars in [bars1_rf, bars2_rf, bars3_rf]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # XGBoost comparison
    bars1_xgb = ax2.bar(x - width, xgb_comparison_data['Original'], width, label='Original', alpha=0.8, color='#1f77b4')
    bars2_xgb = ax2.bar(x, xgb_comparison_data['SMOTE'], width, label='SMOTE', alpha=0.8, color='#ff7f0e')
    bars3_xgb = ax2.bar(x + width, xgb_comparison_data['SMOTEENN'], width, label='SMOTEENN', alpha=0.8, color='#2ca02c')
    
    ax2.set_xlabel('Metrics', fontweight='bold')
    ax2.set_ylabel('Score', fontweight='bold')
    ax2.set_title('XGBoost Performance Comparison\nOriginal vs SMOTE vs SMOTEENN', fontweight='bold', fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics_labels)
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_ylim(0, 1)
    
    # Add value labels for XGBoost
    for bars in [bars1_xgb, bars2_xgb, bars3_xgb]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/14_algorithm_comparison_across_datasets.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Best performers comparison
    best_performers = {
        'RF + SMOTEENN': [results['rf_smoteen']['accuracy'], results['rf_smoteen']['precision'], 
                          results['rf_smoteen']['recall'], results['rf_smoteen']['f1_score']],
        'XGB + SMOTEENN': [results['xgb_smoteen']['accuracy'], results['xgb_smoteen']['precision'], 
                           results['xgb_smoteen']['recall'], results['xgb_smoteen']['f1_score']]
    }
    
    x_final = np.arange(len(metrics_labels))
    width_final = 0.35
    
    plt.figure(figsize=(12, 7))
    bars1 = plt.bar(x_final - width_final/2, best_performers['RF + SMOTEENN'], width_final, 
                   label='Random Forest + SMOTEENN', alpha=0.8, color='#2ca02c')
    bars2 = plt.bar(x_final + width_final/2, best_performers['XGB + SMOTEENN'], width_final, 
                   label='XGBoost + SMOTEENN', alpha=0.8, color='#d62728')
    
    plt.xlabel('Metrics', fontweight='bold', fontsize=12)
    plt.ylabel('Score', fontweight='bold', fontsize=12)
    plt.title('Best Algorithm Comparison\nRandom Forest vs XGBoost (Both with SMOTEENN)', 
             fontweight='bold', fontsize=14)
    plt.xticks(x_final, metrics_labels)
    plt.legend(fontsize=11)
    plt.grid(axis='y', alpha=0.3)
    plt.ylim(0, 1)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/15_best_performers_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("All visualizations saved to visualizations folder")

def save_results_summary(results):
    """Save a comprehensive results summary"""
    summary_data = []
    
    for model_key, model_results in results.items():
        model_name = model_key.replace('_', ' ').title()
        summary_data.append({
            'Model': model_name,
            'Accuracy': model_results['accuracy'],
            'Precision': model_results['precision'],
            'Recall': model_results['recall'],
            'F1_Score': model_results['f1_score']
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(f'{RESULTS_DIR}/model_performance_results.csv', index=False)
    print(f"\nModel performance results saved to '{RESULTS_DIR}/model_performance_results.csv'")

def create_comprehensive_visualizations_multi_seed(all_results, random_seeds):
    """Create comprehensive visualizations for multi-seed results with confidence intervals"""
    print("\n" + "="*60)
    print("CREATING MULTI-SEED VISUALIZATIONS")
    print("="*60)
    
    # Convert results to DataFrame for easier analysis
    results_df = pd.DataFrame(all_results)
    
    # Plot 1: Performance variation across seeds with confidence intervals
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    
    for i, metric in enumerate(metrics):
        ax = axes[i//2, i%2]
        
        for model_name in results_df['model'].unique():
            model_data = results_df[results_df['model'] == model_name]
            seeds = model_data['Random_Seed']
            values = model_data[metric]
            
            # Plot line with markers
            ax.plot(seeds, values, marker='o', label=model_name, linewidth=2, markersize=4)
            
            # Add mean line and confidence band
            mean_val = values.mean()
            std_val = values.std()
            ax.axhline(y=mean_val, linestyle='--', alpha=0.5, 
                      color=ax.lines[-1].get_color(), linewidth=1)
            
            # Add ±1 std deviation band
            ax.fill_between([seeds.min(), seeds.max()], 
                          [mean_val - std_val] * 2, [mean_val + std_val] * 2,
                          alpha=0.1, color=ax.lines[-1].get_color())
        
        ax.set_xlabel('Random Seed')
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_title(f'{metric.replace("_", " ").title()} Across Different Random Seeds\n(Dashed line = Mean, Shaded area = ±1 SD)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Rotate x-axis labels for better readability
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/16_performance_across_seeds.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Enhanced box plots with statistical annotations
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    for i, metric in enumerate(metrics):
        ax = axes[i//2, i%2]
        metric_data = []
        labels = []
        cv_values = []
        
        for model_name in results_df['model'].unique():
            model_data = results_df[results_df['model'] == model_name][metric]
            metric_data.append(model_data)
            
            # Calculate coefficient of variation
            cv = (model_data.std() / model_data.mean()) * 100
            cv_values.append(cv)
            labels.append(f"{model_name}\n(CV: {cv:.1f}%)")
        
        bp = ax.boxplot(metric_data, tick_labels=labels, patch_artist=True)
        
        # Color boxes based on stability (lower CV = greener)
        colors = plt.cm.RdYlGn_r([cv/max(cv_values) for cv in cv_values])
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_title(f'{metric.replace("_", " ").title()} Distribution Across Seeds\n(Colors: Green=More Stable, Red=Less Stable)')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/17_performance_distribution_boxplots.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 3: Enhanced heatmap with confidence intervals
    pivot_table = results_df.groupby('model')[metrics].agg(['mean', 'std']).round(4)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    # Mean performance heatmap
    mean_data = pivot_table.xs('mean', level=1, axis=1)
    sns.heatmap(mean_data, annot=True, cmap='YlOrRd', fmt='.3f', ax=ax1, 
                cbar_kws={'label': 'Mean Performance'})
    ax1.set_title('Mean Performance Metrics Across All Seeds')
    ax1.set_ylabel('Model')
    ax1.set_xlabel('Metrics')
    
    # Standard deviation heatmap (stability)
    std_data = pivot_table.xs('std', level=1, axis=1)
    sns.heatmap(std_data, annot=True, cmap='RdYlGn_r', fmt='.3f', ax=ax2,
                cbar_kws={'label': 'Standard Deviation (Lower = More Stable)'})
    ax2.set_title('Performance Stability (Standard Deviation)\nAcross All Seeds')
    ax2.set_ylabel('Model')
    ax2.set_xlabel('Metrics')
    
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/18_mean_performance_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 4: New - Confidence Interval Visualization
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    from scipy import stats
    confidence_level = 0.95
    alpha = 1 - confidence_level
    
    for i, metric in enumerate(metrics):
        ax = axes[i//2, i%2]
        
        models = []
        means = []
        ci_lowers = []
        ci_uppers = []
        
        for model_name in results_df['model'].unique():
            model_data = results_df[results_df['model'] == model_name][metric]
            n = len(model_data)
            mean_val = model_data.mean()
            std_val = model_data.std()
            
            # Calculate 95% confidence interval
            t_critical = stats.t.ppf(1 - alpha/2, df=n-1)
            margin_error = t_critical * (std_val / np.sqrt(n))
            
            models.append(model_name)
            means.append(mean_val)
            ci_lowers.append(mean_val - margin_error)
            ci_uppers.append(mean_val + margin_error)
        
        # Create error bar plot
        y_pos = np.arange(len(models))
        errors = [[mean - lower for mean, lower in zip(means, ci_lowers)],
                 [upper - mean for mean, upper in zip(means, ci_uppers)]]
        
        bars = ax.barh(y_pos, means, xerr=errors, capsize=5, alpha=0.7, 
                      color=plt.cm.Set3(np.arange(len(models))))
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(models)
        ax.set_xlabel(f'{metric.replace("_", " ").title()}')
        ax.set_title(f'{metric.replace("_", " ").title()} with 95% Confidence Intervals')
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add value labels
        for j, (bar, mean_val, ci_lower, ci_upper) in enumerate(zip(bars, means, ci_lowers, ci_uppers)):
            ax.text(mean_val, j, f'{mean_val:.3f}\n[{ci_lower:.3f}, {ci_upper:.3f}]',
                   ha='center', va='center', fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/19_confidence_intervals.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 5: New - Stability Analysis Dashboard
    plt.figure(figsize=(16, 10))
    
    # Calculate stability metrics
    stability_data = []
    for model_name in results_df['model'].unique():
        model_results = results_df[results_df['model'] == model_name]
        
        cv_values = []
        for metric in metrics:
            values = model_results[metric]
            cv = (values.std() / values.mean()) * 100
            cv_values.append(cv)
        
        avg_cv = np.mean(cv_values)
        avg_performance = np.mean([model_results[metric].mean() for metric in metrics])
        
        stability_data.append({
            'model': model_name,
            'avg_cv': avg_cv,
            'avg_performance': avg_performance
        })
    
    stability_df = pd.DataFrame(stability_data)
    
    # Create scatter plot: Performance vs Stability
    plt.scatter(stability_df['avg_cv'], stability_df['avg_performance'], 
               s=200, alpha=0.7, c=range(len(stability_df)), cmap='viridis')
    
    # Add model labels
    for _, row in stability_df.iterrows():
        plt.annotate(row['model'], (row['avg_cv'], row['avg_performance']),
                    xytext=(5, 5), textcoords='offset points', fontsize=10)
    
    plt.xlabel('Average Coefficient of Variation (%) - Lower is More Stable')
    plt.ylabel('Average Performance - Higher is Better')
    plt.title('Model Performance vs Stability Analysis\n(Top-Left Quadrant = Best: High Performance + High Stability)')
    plt.grid(True, alpha=0.3)
    
    # Add quadrant lines
    plt.axvline(x=stability_df['avg_cv'].median(), color='red', linestyle='--', alpha=0.5)
    plt.axhline(y=stability_df['avg_performance'].median(), color='red', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/20_stability_analysis_dashboard.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Enhanced multi-seed visualizations saved to visualizations folder")
    print("New visualizations include:")
    print("- Confidence intervals (Plot 19)")
    print("- Stability analysis dashboard (Plot 20)")

def copy_multi_seed_visualizations_to_all_seeds(random_seeds):
    """Copy multi-seed summary visualizations to all seed folders"""
    import shutil
    
    print("\nCopying multi-seed summary visualizations to all seed folders...")
    
    # List of multi-seed summary visualizations to copy (including new enhanced plots)
    multi_seed_viz_files = [
        '16_performance_across_seeds.png',
        '17_performance_distribution_boxplots.png',
        '18_mean_performance_heatmap.png',
        '19_confidence_intervals.png',
        '20_stability_analysis_dashboard.png'
    ]
    
    for seed in random_seeds:
        seed_dir = f"{PLOTS_DIR}/seed_{seed}"
        
        for viz_file in multi_seed_viz_files:
            source_path = f"{PLOTS_DIR}/{viz_file}"
            dest_path = f"{seed_dir}/{viz_file}"
            
            if os.path.exists(source_path):
                shutil.copy2(source_path, dest_path)
                print(f"  Copied {viz_file} to seed_{seed} folder")

def save_results_summary_multi_seed(all_results, random_seeds):
    """Save comprehensive summary of multi-seed results with confidence intervals and stability analysis"""
    print("\n" + "="*60)
    print("SAVING MULTI-SEED RESULTS SUMMARY")
    print("="*60)
    
    # Save detailed results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(f'{RESULTS_DIR}/model_performance_multi_seed.csv', index=False)
    print(f"Detailed multi-seed results saved to '{RESULTS_DIR}/model_performance_multi_seed.csv'")
    
    # Calculate and save statistical summary with confidence intervals
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    summary_stats = []
    
    # Calculate confidence intervals (95% CI using t-distribution)
    from scipy import stats
    confidence_level = 0.95
    alpha = 1 - confidence_level
    
    for model_name in results_df['model'].unique():
        model_data = results_df[results_df['model'] == model_name]
        
        for metric in metrics:
            values = model_data[metric]
            n = len(values)
            mean_val = values.mean()
            std_val = values.std()
            
            # Calculate 95% confidence interval
            t_critical = stats.t.ppf(1 - alpha/2, df=n-1)
            margin_error = t_critical * (std_val / np.sqrt(n))
            ci_lower = mean_val - margin_error
            ci_upper = mean_val + margin_error
            
            # Coefficient of variation for stability analysis
            cv = (std_val / mean_val) * 100 if mean_val != 0 else 0
            
            summary_stats.append({
                'Model': model_name,
                'Metric': metric,
                'Mean': mean_val,
                'Std': std_val,
                'Min': values.min(),
                'Max': values.max(),
                'Range': values.max() - values.min(),
                'CI_Lower_95': ci_lower,
                'CI_Upper_95': ci_upper,
                'Margin_Error': margin_error,
                'CV_Percent': cv,
                'Sample_Size': n
            })
    
    summary_df = pd.DataFrame(summary_stats)
    summary_df.to_csv(f'{RESULTS_DIR}/seed_comparison_summary.csv', index=False)
    print(f"Statistical summary saved to '{RESULTS_DIR}/seed_comparison_summary.csv'")
    
    # Create stability ranking
    stability_analysis = []
    for model_name in results_df['model'].unique():
        model_stats = summary_df[summary_df['Model'] == model_name]
        
        # Average coefficient of variation across all metrics (lower is better)
        avg_cv = model_stats['CV_Percent'].mean()
        
        # Average standard deviation across all metrics (lower is better)
        avg_std = model_stats['Std'].mean()
        
        # Average mean performance across all metrics (higher is better)
        avg_performance = model_stats['Mean'].mean()
        
        stability_analysis.append({
            'Model': model_name,
            'Avg_Performance': avg_performance,
            'Avg_Std': avg_std,
            'Avg_CV_Percent': avg_cv,
            'Stability_Score': avg_performance / (avg_cv + 1)  # Higher is better
        })
    
    stability_df = pd.DataFrame(stability_analysis)
    stability_df = stability_df.sort_values('Stability_Score', ascending=False)
    stability_df.to_csv(f'{RESULTS_DIR}/model_stability_ranking.csv', index=False)
    print(f"Model stability ranking saved to '{RESULTS_DIR}/model_stability_ranking.csv'")
    
    # Print enhanced summary to console
    print("\nDETAILED SUMMARY STATISTICS ACROSS SEEDS:")
    print("="*70)
    for model_name in results_df['model'].unique():
        print(f"\n{model_name.upper()}:")
        print("-" * 50)
        model_stats = summary_df[summary_df['Model'] == model_name]
        for _, row in model_stats.iterrows():
            print(f"  {row['Metric'].capitalize()}:")
            print(f"    Mean: {row['Mean']:.4f} ± {row['Std']:.4f}")
            print(f"    95% CI: [{row['CI_Lower_95']:.4f}, {row['CI_Upper_95']:.4f}]")
            print(f"    Range: {row['Range']:.4f} (Min: {row['Min']:.4f}, Max: {row['Max']:.4f})")
            print(f"    Stability (CV): {row['CV_Percent']:.2f}%")
    
    print("\n" + "="*70)
    print("MODEL STABILITY RANKING (Higher Stability Score = More Robust):")
    print("="*70)
    for idx, row in stability_df.iterrows():
        print(f"{idx+1}. {row['Model']}")
        print(f"   Avg Performance: {row['Avg_Performance']:.4f}")
        print(f"   Avg Std Dev: {row['Avg_Std']:.4f}")
        print(f"   Avg CV: {row['Avg_CV_Percent']:.2f}%")
        print(f"   Stability Score: {row['Stability_Score']:.4f}")
        print("")
    
    # Identify most stable models
    print("RECOMMENDATIONS:")
    print("="*70)
    most_stable = stability_df.iloc[0]
    print(f"Most Stable Model: {most_stable['Model']}")
    print(f"  - Combines good performance ({most_stable['Avg_Performance']:.4f}) with low variability ({most_stable['Avg_CV_Percent']:.2f}% CV)")
    
    # Find model with lowest CV for each metric
    print("\nMost Stable by Metric:")
    for metric in metrics:
        metric_data = summary_df[summary_df['Metric'] == metric].sort_values('CV_Percent')
        best_model = metric_data.iloc[0]
        print(f"  {metric.capitalize()}: {best_model['Model']} (CV: {best_model['CV_Percent']:.2f}%)")
    
    print("\nNote: CV (Coefficient of Variation) = (Std Dev / Mean) × 100%")
    print("Lower CV indicates more stable/robust performance across different random seeds.")

def run_analysis_with_seed(df, seed, use_precalculated=True):
    """Run complete analysis with a specific random seed"""
    print(f"\n{'='*80}")
    print(f"RUNNING ANALYSIS WITH RANDOM SEED: {seed}")
    print(f"{'='*80}")
    
    # Set global random seeds for reproducibility
    np.random.seed(seed)
    
    # Prepare data with current seed
    X_train, X_test, y_train, y_test, X = prepare_data(df, random_state=seed)
    
    # Apply resampling with current seed
    X_smote_train, y_smote_train, X_smoteen_train, y_smoteen_train = apply_resampling(X_train, y_train, random_state=seed)
    
    # Hyperparameter tuning with current seed
    models = hyperparameter_tuning(X_train, y_train, X_smote_train, y_smote_train, X_smoteen_train, y_smoteen_train, 
                                  random_state=seed, use_precalculated=use_precalculated)

    # Evaluate all models
    results = evaluate_all_models(models, X_test, y_test)
    
    # Create seed-specific visualizations (including seed-specific resampling visualizations)
    create_seed_specific_visualizations(results, seed, X_train, y_train, X_smote_train, y_smote_train, X_smoteen_train, y_smoteen_train)
    
    return results

def main(use_precalculated_params=True):
    """Main function to run the complete analysis with multiple random seeds
    
    Args:
        use_precalculated_params (bool): If True, use pre-calculated hyperparameters from CSV.
                                       If False, perform cross-validation for hyperparameter tuning.
                                       Default is True.
    """
    print("Customer Churn Prediction Analysis with Multiple Random Seeds")
    print("="*70)
    
    # Display configuration
    if use_precalculated_params:
        print("Configuration: Using pre-calculated hyperparameters (fast mode)")
        print("To use cross-validation instead, call main(use_precalculated_params=False)")
    else:
        print("Configuration: Using cross-validation for hyperparameter tuning (slow mode)")
        print("This will take significantly longer to complete...")
    print("="*70)
    
    # Load data
    df = load_data()
    
    # Perform EDA (only once)
    perform_eda(df)
    
    # Perform Chi-square tests (only once)
    perform_chi_square_tests(df)
    
    # Define random seeds to test
    random_seeds = [42, 123, 456, 789, 101112, 131415, 161718, 192021, 222324, 252627]
    all_results = []
    
    # Run analysis with each random seed
    for i, seed in enumerate(random_seeds):
        print(f"\n{'-'*60}")
        print(f"ITERATION {i+1}/{len(random_seeds)} - Random Seed: {seed}")
        print(f"{'-'*60}")
        
        results = run_analysis_with_seed(df, seed, use_precalculated=use_precalculated_params)
        
        # Add seed information to results and convert to list format
        for model_key, model_results in results.items():
            model_result = {
                'model': model_key,
                'accuracy': model_results['accuracy'],
                'precision': model_results['precision'],
                'recall': model_results['recall'],
                'f1_score': model_results['f1_score'],
                'Random_Seed': seed,
                'Iteration': i + 1
            }
            all_results.append(model_result)
    
    # Create comprehensive visualizations with all results
    create_comprehensive_visualizations_multi_seed(all_results, random_seeds)
    
    # Copy multi-seed summary visualizations to all seed folders
    copy_multi_seed_visualizations_to_all_seeds(random_seeds)
    
    # Save results summary with multiple seeds
    save_results_summary_multi_seed(all_results, random_seeds)
    
    print("\n" + "="*80)
    print("MULTI-SEED ANALYSIS COMPLETED SUCCESSFULLY")
    print("="*80)
    print("Results saved:")
    print("- Visualizations: visualizations/ folder")
    print("- CSV results: results/ folder")
    print(f"  • Multi-seed performance: {RESULTS_DIR}/model_performance_multi_seed.csv")
    print(f"  • Statistical summary: {RESULTS_DIR}/seed_comparison_summary.csv")
    print(f"  • Best hyperparameters: {RESULTS_DIR}/best_hyperparameters.csv")

if __name__ == "__main__":
    # By default, use pre-calculated hyperparameters for faster execution
    # To use cross-validation instead, uncomment the line below:
    # main(use_precalculated_params=False)
    main()
