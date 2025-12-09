import pandas as pd
import numpy as np
import os

# --- 1. Memory Optimization Helper ---

def optimize_memory(df):
    """
    Downcasts numeric columns to save memory and converts object columns
    to the 'category' type if they have few unique values.
    """
    initial_memory = df.memory_usage(deep=True).sum() / 1024**2
    
    for col in df.columns:
        col_type = df[col].dtype
        if col_type == object:
            # Convert object columns to 'category' if they have low cardinality (few unique values)
            num_unique = len(df[col].unique())
            num_total = len(df[col])
            # Use 'category' if unique values are less than 10% of total rows
            if num_unique / num_total < 0.1:
                df[col] = df[col].astype('category')
            else:
                # Strip leading/trailing whitespace from string columns
                try:
                    df[col] = df[col].str.strip()
                except AttributeError:
                    pass
        elif col_type in ['int64', 'float64']:
            # Downcast numeric types
            df[col] = pd.to_numeric(df[col], downcast='integer', errors='ignore')
            df[col] = pd.to_numeric(df[col], downcast='float', errors='ignore')

    final_memory = df.memory_usage(deep=True).sum() / 1024**2
    print(f"  Optimized {df.columns[0]}... Memory reduced from {initial_memory:.2f} MB to {final_memory:.2f} MB.")
    return df

# --- 2. Data Loading from Files ---

def load_data_from_files(people_path, person_skills_path, abilities_path, education_path, experience_path):
    """
    Loads all required DataFrames from specified file paths and applies memory optimization.
    """
    print("Loading DataFrames from disk...")
    
    required_paths = [people_path, person_skills_path, abilities_path, education_path, experience_path]
    for path in required_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required CSV file not found: {path}")

    # 1. Load Core Data
    people = pd.read_csv(people_path)
    print(f"Loaded People: {len(people):,} rows.")
    people = optimize_memory(people)

    person_skills = pd.read_csv(person_skills_path, low_memory=False)
    print(f"Loaded Person Skills: {len(person_skills):,} rows.")
    person_skills = optimize_memory(person_skills)
    
    abilities = pd.read_csv(abilities_path)
    print(f"Loaded Abilities: {len(abilities):,} rows.")
    abilities = optimize_memory(abilities)
    
    # 2. Load New Data (Education and Experience)
    education = pd.read_csv(education_path)
    print(f"Loaded Education: {len(education):,} rows.")
    education = optimize_memory(education)
    
    experience = pd.read_csv(experience_path, low_memory=False)
    print(f"Loaded Experience: {len(experience):,} rows.")
    experience = optimize_memory(experience)
    
    print("-" * 30)
    
    return people, person_skills, abilities, education, experience

# --- 3. Efficient Merging Logic ---

def safe_merge_data(df, person_skills, abilities, education, experience):
    """
    Performs aggregation and safe merging for all tables.
    """
    
    # --- Existing Aggregations (Skills & Abilities) ---
    print("Aggregating Skills and Abilities...")
    aggregated_skills = person_skills.groupby('person_id', observed=True)['skill'].agg(list).reset_index(name='all_skills')
    aggregated_abilities = abilities.groupby('person_id', observed=True)['ability'].agg(list).reset_index(name='all_abilities')
    
    # --- NEW Aggregation: Education ---
    print("Aggregating Education records...")
    # Combine relevant columns into a single descriptive string for each education record
    aggregated_education = education.groupby('person_id', observed=True).apply(
        lambda x: x.apply(lambda row: f"Program: {row['program']}, Institution: {row['institution']}, Start Date: {row['start_date']}", axis=1).tolist()
    ).reset_index(name='all_education')

    # --- NEW Aggregation: Experience ---
    print("Aggregating Experience records...")
    # Combine relevant columns into a single descriptive string for each experience record
    aggregated_experience = experience.groupby('person_id', observed=True).apply(
        lambda x: x.apply(lambda row: f"Title: {row['title']}, Firm: {row['firm']}, Dates: {row['start_date']} to {row['end_date']}, Location: {row['location']}", axis=1).tolist()
    ).reset_index(name='all_experience')

    
    # --- Perform 1:1 Merges ---
    
    # Merge Skills and Abilities (already tested and working)
    df = df.merge(aggregated_skills, on='person_id', how='left')
    df = df.merge(aggregated_abilities, on='person_id', how='left')

    # Merge Education and Experience (NEW)
    df = df.merge(aggregated_education, on='person_id', how='left')
    df = df.merge(aggregated_experience, on='person_id', how='left')

    # Fill NaN lists with empty lists for people with no entries
    list_cols = ['all_skills', 'all_abilities', 'all_education', 'all_experience']
    for col in list_cols:
        df[col] = df[col].apply(lambda x: x if isinstance(x, list) else [])
    
    print("Merging complete. Final DataFrame size:", len(df))
    return df

# --- Main Execution ---

if __name__ == "__main__":
    
    # --- IMPORTANT: Configure File Paths based on your structure ---
    PEOPLE_FILE = 'data/01_people.csv'
    ABILITIES_FILE = 'data/02_abilities.csv'
    EDUCATION_FILE = 'data/03_education.csv'
    EXPERIENCE_FILE = 'data/04_experience.csv'
    PERSON_SKILLS_FILE = 'data/05_person_skills.csv'
    
    # Define the output path for the final merged file
    OUTPUT_FILE = 'data/final_resumes.csv'
    
    try:
        # Load all data
        people_df, person_skills_df, abilities_df, education_df, experience_df = load_data_from_files(
            PEOPLE_FILE, PERSON_SKILLS_FILE, ABILITIES_FILE, EDUCATION_FILE, EXPERIENCE_FILE
        )

        # Perform the safe, aggregated merge
        final_df = safe_merge_data(
            people_df, person_skills_df, abilities_df, education_df, experience_df
        )
        
        # Display the result structure
        print("\nFinal DataFrame Head (First few people with ALL merged lists):")
        print(final_df.head())
        
        print("\nColumns and Data Types (showing all processed columns):")
        final_df.info(memory_usage='deep')

        # --- NEXT STEP: SAVING THE PROCESSED DATA (FIXED) ---
        # This line saves the merged DataFrame to your desired file path.
        final_df.to_csv(OUTPUT_FILE, index=False)
        print(f"\nProcessed data successfully saved to: {OUTPUT_FILE}")

    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
    except Exception as e:
        print(f"\nAn unexpected error occurred during processing: {e}")