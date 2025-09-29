import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

def preprocess_transaction(tx_df, scaler, label_encoders={}):
    tx_df = tx_df.fillna(0)

    # Encode categorical
    for col, le in label_encoders.items():
        if col in tx_df.columns:
            try:
                tx_df[col] = le.transform(tx_df[col])
            except ValueError:
                tx_df[col] = tx_df[col].map(
                    lambda x: le.transform([x])[0] if x in le.classes_ else 0
                )

    # Drop non-numeric
    tx_df = tx_df.select_dtypes(include=[np.number])

    # ✅ Keep only columns that scaler knows
    expected_features = scaler.feature_names_in_
    tx_df = tx_df.reindex(columns=expected_features, fill_value=0)

    # Scale
    tx_df[expected_features] = scaler.transform(tx_df[expected_features])

    return tx_df
