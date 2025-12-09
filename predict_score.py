import pandas as pd
import joblib
import os
import sys
import numpy as np

# IMPORTANT: Ensure 'features.py' or 'extract_features' is accessible.
# We need this to generate the same features used during training.
sys.path.append(os.path.join(os.path.dirname(__file__)))
from features import extract_features 

# --- Path Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "..", "models", "rf_resume_model.joblib")
# --- End Path Configuration ---

def predict_resume_score(resume_text):
    """Loads the model and predicts the score for a single resume text."""
    
    # 1. Load the trained model
    try:
        model = joblib.load(MODEL_FILE)
    except FileNotFoundError:
        print(f"ERROR: Model file not found at {MODEL_FILE}. Run train_model.py first.")
        return None, None, None
    except Exception as e:
        print(f"ERROR loading model: {e}")
        return None, None, None

    # 2. Extract features from the new resume text
    try:
        # The extract_features function returns a list/tuple of feature values
        feature_data = extract_features(resume_text)
        
        # 3. Prepare data for the model
        FEATURE_COLS = [
            'total_words', 'total_sentences', 'avg_sentence_length', 
            'keyword_count', 'verb_count', 'noun_count'
        ]
        
        # Ensure the feature data is properly formatted for the DataFrame
        if isinstance(feature_data, dict):
            feature_vector = [feature_data.get(col, 0) for col in FEATURE_COLS]
        else:
            feature_vector = feature_data
            
        # Create a DataFrame row for prediction
        features_df = pd.DataFrame([feature_vector], columns=FEATURE_COLS)
        
    except Exception as e:
        print(f"ERROR during feature extraction: {e}")
        print("Ensure the features.py file and dependencies (like spacy) are correctly set up.")
        return None, None, None

    # 4. Predict the score
    predicted_score = model.predict(features_df)[0]
    
    return predicted_score, features_df, model.feature_importances_

def display_results(name, resume, score, features_df, importances):
    print(f"\n--- Results for {name} ---")
    print(f"Resume Text (First 100 chars): {resume[:100]}...")
    print(f"\nExtracted Features:\n{features_df.to_string(index=False)}")
    print(f"\nPREDICTED SCORE: {score:.4f}")
    
    # Show feature importance
    feature_names = features_df.columns.tolist()
    importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    importance_df = importance_df.sort_values(by='Importance', ascending=False)
    print("\nTop Feature Importances (What the model cares about most):")
    print(importance_df.to_string(index=False, float_format='%.4f'))
    print("-" * 50)


if __name__ == "__main__":
    # Sample 1: High-Scoring Resume (similar to previous test)
    HIGH_SCORE_RESUME = """
    Jane Doe
    Summary: Highly motivated data scientist with 5 years of experience in predictive modeling 
    and natural language processing. Skilled in Python, Pandas, and Scikit-learn. 
    Experience: Led a project focused on keyword extraction and verb analysis for 
    a large corpus of documents. Education: M.S. in Computer Science from a top university.
    """
    
    # Sample 2: Low-Scoring Resume (short, vague, few keywords)
    LOW_SCORE_RESUME = """
    John Smith
    Looking for any job. I have some computer skills. I worked at a grocery store last year.
    I graduated from high school.
    """
    
    print("--- Resume Scoring Model Test ---")
    print(f"Testing Model: {os.path.basename(MODEL_FILE)}")
    
    # Test High Score Resume
    predicted_score_high, features_df_high, importances = predict_resume_score(HIGH_SCORE_RESUME)
    if predicted_score_high is not None:
        display_results("High-Scoring Resume", HIGH_SCORE_RESUME, predicted_score_high, features_df_high, importances)
    
    # Test Low Score Resume
    predicted_score_low, features_df_low, importances = predict_resume_score(LOW_SCORE_RESUME)
    if predicted_score_low is not None:
        display_results("Low-Scoring Resume", LOW_SCORE_RESUME, predicted_score_low, features_df_low, importances)