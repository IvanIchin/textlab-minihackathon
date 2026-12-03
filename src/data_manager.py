# En src/data_manager.py
import streamlit as st
import pandas as pd

@st.cache_data(show_spinner=False)
def load_and_inspect_csv(uploaded_file) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(uploaded_file)
    report = {
        "total_rows": len(df),
        "columns": list(df.columns),
        "null_counts": df.isnull().sum().to_dict(),
        "total_nulls": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum())
    }
    return df, report

@st.cache_data(show_spinner=False)
def clean_dataset(df: pd.DataFrame, text_col: str, label_col: str, drop_nulls: bool = True, drop_dups: bool = True) -> pd.DataFrame:
    clean_df = df[[text_col, label_col]].copy()
    if drop_nulls:
        clean_df = clean_df.dropna(subset=[text_col, label_col])
    if drop_dups:
        clean_df = clean_df.drop_duplicates(subset=[text_col])
    clean_df[text_col] = clean_df[text_col].astype("object").astype(str)
    clean_df[label_col] = clean_df[label_col].astype("object").astype(str)
    return clean_df.reset_index(drop=True)