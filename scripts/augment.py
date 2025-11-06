#type:ignore import pandas as pd
from sdv.metadata import SingleTableMetadata
from sdv.single_table import GaussianCopulaSynthesizer
from sklearn.utils import shuffle

def augment_data(original_path, target_rows=200000):
    """Generate synthetic banking data"""
    df = pd.read_csv(original_path)
    
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(df)
    
    synthesizer = GaussianCopulaSynthesizer(
        metadata,
        numerical_distributions={
            'Balance': 'gamma',
            'Age': 'beta',
            'CreditScore': 'gaussian'
        },
        random_state=42
    )
    synthesizer.fit(df)
    
    synthetic = synthesizer.sample(target_rows - len(df))
    augmented = shuffle(pd.concat([df, synthetic]), random_state=42)
    
    return augmented

if __name__ == "__main__":
    data = augment_data("../data/raw/bank_churn.csv")
    data.to_csv("../data/processed/augmented.csv", index=False)