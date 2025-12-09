import pandas as pd
import numpy as np
import os

# --- Path Configuration (Assumes script is run from AIPROGRAM root) ---
DATA_FILE = os.path.join("data", "final_resumes_features.csv")
TARGET_MIN = 1.0  # Lowest score
TARGET_MAX = 10.0 # Highest score
# ---

def generate_varied_scores():
    """Reads the CSV, calculates a new score using feature heuristics, and saves the file."""
    try:
        df = pd.read_csv(DATA_FILE)
    except FileNotFoundError:
        print(f"ERROR: Data file not found at {DATA_FILE}. Please check your path.")
        return

    # Define the weights for your features. You can adjust these to change
    # how much each feature influences the final score.
    WEIGHTS = {
        'keyword_count': 0.5,
        'total_words': 0.3 * 0.01, # Scaled down total_words to prevent it from dominating the score
        'noun_count': 0.1,
        'avg_sentence_length': 0.1
    }

    # 1. Calculate the initial weighted score
    print("Calculating new heuristic scores for 54,000+ entries...")
    df['Calculated_Score'] = (
        df.get('keyword_count', 0) * WEIGHTS['keyword_count'] +
        df.get('total_words', 0) * WEIGHTS['total_words'] +
        df.get('noun_count', 0) * WEIGHTS['noun_count'] +
        df.get('avg_sentence_length', 0) * WEIGHTS['avg_sentence_length']
    )

    # 2. Normalize and scale the score to the 1 to 10 range
    min_calc = df['Calculated_Score'].min()
    max_calc = df['Calculated_Score'].max()
    
    if max_calc == min_calc:
        print("ERROR: Calculated scores are still uniform. Check your weights or features.")
        return

    # Min-Max Normalization to scale the calculated score to the 1-10 range
    df['New_Score'] = TARGET_MIN + (df['Calculated_Score'] - min_calc) * \
                      (TARGET_MAX - TARGET_MIN) / (max_calc - min_calc)

    # 3. Overwrite the old constant score column ('Score' or 'ResumeTe')
    # Based on your train_model.py, the target column is 'Score'
    score_column = 'Score'
    if score_column not in df.columns:
         # Assuming 'ResumeTe' is the actual column name from your screenshot if 'Score' is missing
        print("Warning: 'Score' column not found. Attempting to use 'ResumeTe' from screenshot.")
        score_column = 'ResumeTe'

    df[score_column] = df['New_Score'].round(2)
    
    # Display statistics to confirm variation
    print(f"\nScore column '{score_column}' updated.")
    print(f"New Score Range: {df[score_column].min():.2f} to {df[score_column].max():.2f}")

    # 4. Save the corrected data back to the file
    df.to_csv(DATA_FILE, index=False)
    print(f"✅ Scores updated and saved successfully to {DATA_FILE}.")


if __name__ == "__main__":
    generate_varied_scores()