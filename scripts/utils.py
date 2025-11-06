"""
Utility functions for Bank Churn Prediction Project
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# --------------------------
# Data Processing Utilities
# --------------------------
def load_data(filepath):
    """Load dataset from CSV"""
    return pd.read_csv(filepath)

def augment_data(df, target_rows=200000):
    """Synthetic data augmentation using SDV"""
    from sdv.metadata import SingleTableMetadata
    from sdv.single_table import GaussianCopulaSynthesizer
    
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(df)
    
    synthesizer = GaussianCopulaSynthesizer(metadata)
    synthesizer.fit(df)
    synthetic_data = synthesizer.sample(target_rows - len(df))
    
    return pd.concat([df, synthetic_data]).sample(frac=1, random_state=42)

def preprocess_data(df):
    """
    Clean and preprocess banking data:
    - Handles missing values
    - Encodes categorical features
    - Adds engineered features
    """
    # Fill missing values
    df = df.fillna({
        'CreditScore': df['CreditScore'].median(),
        'Age': df['Age'].mean()
    })
    
    # Feature engineering
    df['BalanceSalaryRatio'] = df['Balance'] / (df['EstimatedSalary'] + 1)
    df['CreditAgeInteraction'] = df['CreditScore'] * df['Age']
    
    # One-hot encoding
    df = pd.get_dummies(df, columns=['Geography', 'Gender'], drop_first=True)
    
    return df

def balance_dataset(X, y):
    """Apply SMOTE oversampling"""
    smote = SMOTE(random_state=42)
    return smote.fit_resample(X, y)

# --------------------------
# Modeling Utilities
# --------------------------
def train_val_test_split(df, target='Exited', test_size=0.2, val_size=0.2):
    """Create train/validation/test splits"""
    X = df.drop(target, axis=1)
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y)
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_size, random_state=42, stratify=y_train)
    
    return X_train, X_val, X_test, y_train, y_val, y_test

# --------------------------
# Evaluation Utilities
# --------------------------
def evaluate_model(model, X_test, y_test):
    """Generate classification report and confusion matrix"""
    y_pred = model.predict(X_test)
    
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    plt.figure(figsize=(8,6))
    sns.heatmap(confusion_matrix(y_test, y_pred), 
                annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.show()

def plot_feature_importance(model, feature_names):
    """Plot feature importance for tree-based models"""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(12, 6))
        plt.title("Feature Importances")
        plt.bar(range(len(indices)), importances[indices], align='center')
        plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=90)
        plt.tight_layout()
        plt.show()

# --------------------------
# Visualization Utilities
# --------------------------
def plot_distributions(df, numerical_cols, categorical_cols):
    """Plot distributions of features"""
    # Numerical features
    df[numerical_cols].hist(bins=30, figsize=(15, 10))
    plt.suptitle('Numerical Features Distribution')
    plt.tight_layout()
    plt.show()
    
    # Categorical features
    for col in categorical_cols:
        plt.figure(figsize=(10, 5))
        sns.countplot(x=col, hue='Exited', data=df)
        plt.title(f'{col} vs Churn Distribution')
        plt.show()

def plot_correlation_matrix(df):
    """Plot correlation heatmap"""
    plt.figure(figsize=(15, 10))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap='coolwarm', center=0)
    plt.title('Feature Correlation Matrix')
    plt.show()