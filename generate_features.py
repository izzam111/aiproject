import numpy as np
import pandas as pd
import os
import sys
from ast import literal_eval
from tqdm import tqdm # <-- NEW: Import tqdm for the progress bar

# IMPORTANT: Ensure 'features.py' or 'extract_features' is accessible.
sys.path.append(os.path.join(os.path.dirname(__file__)))
from features import extract_features 

# --- Path Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "..", "data", "final_resumes.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "..", "data", "final_resumes_features.csv")
# --- End Path Configuration ---

def safe_literal_eval(x):
    """Safely evaluates a string. Returns empty list if evaluation fails."""
    # Check for NaN, empty string, or generic 'nan' string
    if pd.isna(x) or str(x).strip() in ('', 'nan'):
        return []
    try:
        # literal_eval needs a string representation of a Python object
        result = literal_eval(str(x))
        
        # Ensure the final result is a list for consistency
        if isinstance(result, list):
            return result
        # If it evaluates to a dict or single item, wrap it in a list
        return [result]
    except (ValueError, SyntaxError, TypeError):
        # Catches errors like "malformed node or string"
        return []

def generate_features_and_save():
    print(f"Loading merged data from: {INPUT_FILE}")
    
    try:
        df = pd.read_csv(INPUT_FILE)
    except FileNotFoundError:
        print(f"ERROR: Input file not found at {INPUT_FILE}.")
        print("Please run 'python preprocess_and_merge.py' first.")
        return

    # Create a dummy score if not present
    if 'Score' not in df.columns:
        df['Score'] = 5.0 

    # --- Column Configuration (Based on your CSV image) ---
    text_cols = ['name']  
    list_cols = ['all_skills', 'all_abilities', 'all_educat', 'all_experience']

    # --- Convert list-like columns safely ---
    print("Converting list-like columns...")
    for col in list_cols:
        if col in df.columns:
            # Apply the safe evaluation function
            df[col] = df[col].apply(safe_literal_eval)
        else:
            # If a column is missing, add an empty list column
            print(f"Warning: Column '{col}' not found. Adding empty column.")
            df[col] = [[]] * len(df)


    # Combine text columns into a single ResumeText field
    print("Combining text and list columns into 'ResumeText'...")
    
    # 1. Join list items into a single string for each list column
    list_text_series = df[list_cols].apply(
        lambda row: ' '.join(
            # Flatten the row's lists (sum(row, []) is a common way to flatten lists in a Series context)
            sum(row, []) 
        ), axis=1
    )

    # 2. Combine the base text and the list text
    df['ResumeText'] = df[text_cols].astype(str).agg(' '.join, axis=1) + ' ' + list_text_series

    # Extract features
    print("\nExtracting features (This is the slow part, watch the progress bar!)...")
    
    # Ensure all items in the Series are strings before applying the function
    df['ResumeText'] = df['ResumeText'].fillna('').astype(str)
    
    # --- NEW: Initialize pandas integration for tqdm ---
    tqdm.pandas(desc="Processing Resumes")
    
    # --- NEW: Use progress_apply() instead of apply() ---
    feature_list = df['ResumeText'].progress_apply(extract_features).tolist()

    # Create DataFrame for features
    feature_names = ['total_words', 'total_sentences', 'avg_sentence_length', 
                     'keyword_count', 'verb_count', 'noun_count']
    features_df = pd.DataFrame(feature_list, columns=feature_names)

    # Combine text, score, and features
    final_features_df = pd.concat([df[['person_id', 'ResumeText', 'Score']], features_df], axis=1)

    # Save to CSV
    final_features_df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nFeatures successfully generated and saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    print("IMPORTANT: If you encounter an OSError, run: python -m spacy download en_core_web_sm")
    generate_features_and_save()