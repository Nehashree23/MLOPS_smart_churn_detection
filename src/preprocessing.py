# src/preprocessing.py

import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

def preprocess_data(df):
    """
    A wrapper function to preprocess any uploaded dataset for prediction.
    It should apply the same transformations as your training pipeline.
    """

    # Example steps (adjust according to your actual preprocessing functions)
    from src.preprocessing_helpers import (
        convert_object_to_numeric, encode_binary_columns,
        handle_missing_values, handle_duplicates,
        handle_outliers, drop_irrelevant_features,
        scale_and_encode
    )

    # Convert numeric columns
    df = convert_object_to_numeric(df)

    # Encode binary columns
    binary_mapping = {
        'Yes': 1,
        'No': 0
    }
    df = encode_binary_columns(df, mapping=binary_mapping)

    # Handle missing values
    df = handle_missing_values(df)

    # Remove duplicates
    df = handle_duplicates(df)

    # Handle outliers
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    df = handle_outliers(df, numeric_cols=numeric_cols)

    # Drop irrelevant columns
    irrelevant_cols = ['customerID'] if 'customerID' in df.columns else []
    df = drop_irrelevant_features(df, irrelevant_cols)

    # Scale and encode
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    df_scaled, transformer = scale_and_encode(df, numeric_cols=numeric_cols, categorical_cols=categorical_cols)

    return df_scaled
