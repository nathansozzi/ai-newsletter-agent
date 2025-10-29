import os
import joblib
import pandas as pd
from google.cloud import bigquery

# Import scikit-learn components
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

# --- Configuration ---
PROJECT_ID = "amiable-nova-475921-t3"
DATASET_ID = "newsletter_dataset"
TRAINING_TABLE_ID = f"{PROJECT_ID}.{DATASET_ID}.articles_labelled"
MODEL_FILE_NAME = "article_classifier.joblib"

# --- End Configuration ---

def fetch_training_data(client):
    """Fetches the labeled data from BigQuery and loads it into a pandas DataFrame."""
    print(f"Fetching training data from {TRAINING_TABLE_ID}...")
    
    # This query selects our "features" (text) and our "target" (label)
    query = f"""
        SELECT 
            title, 
            content, 
            label 
        FROM `{TRAINING_TABLE_ID}`
    """
    
    try:
        # Run the query and convert the results directly to a pandas DataFrame
        df = client.query(query).to_dataframe()
        
        if df.empty:
            print("No data found in training table. Did you finish labeling?")
            return None
            
        # --- Feature Engineering ---
        # We create a single, combined text feature. This is better than just using one.
        # We also fill any missing (NULL) content with an empty string.
        df['content'] = df['content'].fillna('')
        df['text_feature'] = df['title'] + " " + df['content']
        
        print(f"Successfully fetched {len(df)} labeled articles.")
        return df
        
    except Exception as e:
        print(f"Error fetching data from BigQuery: {e}")
        return None

def main():
    """Main function to train and save the model."""
    try:
        client = bigquery.Client(project=PROJECT_ID)
        print("BigQuery client initialized.")
    except Exception as e:
        print(f"Error initializing BigQuery client: {e}")
        return

    dataframe = fetch_training_data(client)
    
    if dataframe is None:
        return
        
    # 1. Define our features (X) and target (y)
    X = dataframe['text_feature']
    y = dataframe['label']

    # 2. Split data into training and testing sets
    # test_size=0.2 means 20% of data is held back for testing
    # random_state=42 ensures the split is reproducible
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Data split: {len(X_train)} training samples, {len(X_test)} testing samples.")

    # 3. Create the scikit-learn Pipeline
    print("Building model pipeline...")
    # The pipeline defines the steps for processing AND modeling
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1,2))),
        ('clf', MultinomialNB(alpha=0.1))
    ])
    
    # 4. Train the model
    print("Training the model...")
    # .fit() trains the entire pipeline: 
    # It learns the TF-IDF vocabulary AND the Naive Bayes model
    pipeline.fit(X_train, y_train)
    print("Model training complete.")

    # 5. Evaluate the model on the unseen test data
    print("\n--- Model Evaluation ---")
    y_pred = pipeline.predict(X_test)
    
    # Print a detailed report
    print(classification_report(y_test, y_pred))
    
    # 6. Save the trained model (the entire pipeline)
    print(f"Saving trained model to {MODEL_FILE_NAME}...")
    joblib.dump(pipeline, MODEL_FILE_NAME)
    print(f"Model successfully saved! This file is your 'AI'.")


if __name__ == "__main__":
    main()