import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score # Added for evaluation
import joblib
import os
import sys

# --- Path Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Note: Data file is up one directory (..) and then into data folder
DATA_FILE = os.path.join(BASE_DIR, "..", "data", "final_resumes_features.csv")
# Note: Model file is up one directory (..) and then into a models folder
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")
MODEL_FILE = os.path.join(MODEL_DIR, "rf_resume_model.joblib")
# --- End Path Configuration ---

def train_and_save_model():
    # 1. Load dataset
    print(f"Loading feature data from: {DATA_FILE}")
    try:
        df = pd.read_csv(DATA_FILE)
    except FileNotFoundError:
        print(f"ERROR: File not found at {DATA_FILE}. Please ensure 'generate_features.py' ran successfully.")
        return

    # 2. Define Features (X) and Target (Y)
    # Explicitly define the feature columns created by generate_features.py
    FEATURE_COLS = [
        'total_words', 'total_sentences', 'avg_sentence_length', 
        'keyword_count', 'verb_count', 'noun_count'
    ]

    # Check for presence of all required columns
    missing_cols = [col for col in FEATURE_COLS if col not in df.columns]
    if missing_cols:
        print(f"ERROR: Missing required feature columns: {missing_cols}")
        print("Please check your 'final_resumes_features.csv' file.")
        return
    
    X = df[FEATURE_COLS]
    y = df['Score']

    # 3. Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Dataset split: Training on {len(X_train)} samples, testing on {len(X_test)} samples.")

    # 4. Train model
    print("Training Random Forest Regressor (100 estimators)...")
    # Using n_jobs=-1 speeds up training by using all available CPU cores
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    print("Training complete!")
    
    # 5. Evaluate Model Performance
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("\n--- Model Evaluation ---")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"R-squared Score (R²): {r2:.4f}")
    
    # 6. Save trained model
    os.makedirs(MODEL_DIR, exist_ok=True) # Ensure the models directory exists
    joblib.dump(model, MODEL_FILE)
    print(f"\nModel trained and saved successfully at: {MODEL_FILE}")


if __name__ == "__main__":
    train_and_save_model()