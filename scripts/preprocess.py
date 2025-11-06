#type:ignore import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

def preprocess(data_path):
    df = pd.read_csv(data_path)
    
    # Feature engineering
    df['BalanceSalaryRatio'] = df['Balance'] / (df['EstimatedSalary'] + 1e-6)
    df['AgeCreditScore'] = df['Age'] * df['CreditScore']
    
    # Encode categoricals
    df = pd.get_dummies(df, columns=['Geography', 'Gender'])
    
    # Split and balance
    X = df.drop('Exited', axis=1)
    y = df['Exited']
    X_res, y_res = SMOTE(random_state=42).fit_resample(X, y)
    
    return pd.concat([X_res, y_res], axis=1)

if __name__ == "__main__":
    clean_data = preprocess("../data/processed/augmented.csv")
    clean_data.to_feather("../data/processed/clean.feather")  # Faster I/O