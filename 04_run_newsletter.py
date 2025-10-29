import os
import pandas as pd
import time  # Import time for potential retries or delays
from google.cloud import bigquery
import google.generativeai as genai
from google.api_core.exceptions import NotFound, Conflict
from dotenv import load_dotenv

# --- Configuration ---
# Load environment variables from a .env file located in the project root.
load_dotenv()

# Define Google Cloud project and BigQuery dataset identifiers.
PROJECT_ID = "amiable-nova-475921-t3"
DATASET_ID = "newsletter_dataset"

# Define fully qualified BigQuery Table IDs.
SCORED_TABLE_ID = f"{PROJECT_ID}.{DATASET_ID}.articles_scored"
RAW_TABLE_ID = f"{PROJECT_ID}.{DATASET_ID}.articles_raw"
SUMMARY_LOG_ID = f"{PROJECT_ID}.{DATASET_ID}.summaries_processed_log"
# --- NEW: Define the table to store the final summaries ---
SUMMARIZED_TABLE_ID = f"{PROJECT_ID}.{DATASET_ID}.articles_summarized"

# --- End Configuration ---

def initialize_clients():
    """Initializes and returns BigQuery and Gemini API clients."""
    bq_client = None
    gemini_model = None
    try:
        bq_client = bigquery.Client(project=PROJECT_ID)
        print("BigQuery client initialized successfully.")
    except Exception as e:
        print(f"FATAL: Failed to initialize BigQuery client: {e}")
        return None, None
    try:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            print("ERROR: GEMINI_API_KEY environment variable not found.")
            print("Ensure a .env file exists in the project root with the key.")
            return bq_client, None
        genai.configure(api_key=api_key)
        # Using the specific preview model name provided by the user
        model_name = 'gemini-2.5-flash-preview-09-2025'
        gemini_model = genai.GenerativeModel(model_name)
        print(f"Gemini client initialized successfully (using {model_name}).")
    except Exception as e:
        print(f"ERROR: Failed to initialize Gemini client: {e}")
        return bq_client, None
    return bq_client, gemini_model

def ensure_table_exists(client, table_id, schema):
    """Checks if a BigQuery table exists, creates it if not.

    Args:
        client: An initialized BigQuery client instance.
        table_id: The fully qualified ID of the table to check/create.
        schema: A list of bigquery.SchemaField objects for the table.

    Returns:
        True if the table exists or was created successfully, False otherwise.
    """
    try:
        client.get_table(table_id)
        # print(f"Table {table_id} already exists.")
        return True
    except NotFound:
        print(f"Table {table_id} not found. Attempting to create...")
        try:
            table = bigquery.Table(table_id, schema=schema)
            client.create_table(table)
            print(f"Table {table_id} created successfully.")
            # Brief pause to allow table creation to propagate
            time.sleep(2)
            return True
        except Conflict:
             # Handle rare race condition where table is created between check and create attempt
             print(f"Table {table_id} was created concurrently. Proceeding.")
             return True
        except Exception as e:
            print(f"ERROR: Failed to create table {table_id}: {e}")
            return False
    except Exception as e:
        print(f"ERROR: Could not verify table {table_id}: {e}")
        return False


def get_already_summarized_ids(client):
    """Retrieves the set of article IDs already processed and logged."""
    log_table_schema = [bigquery.SchemaField("id", "STRING", mode="REQUIRED")]
    # Ensure the log table exists before querying
    if not ensure_table_exists(client, SUMMARY_LOG_ID, log_table_schema):
        print("ERROR: Summary log table could not be verified or created. Cannot safely check for existing summaries.")
        # Decide on behavior: raise error, return None, or return empty set (risks duplicates)
        return set() # Returning empty set risks duplicates but allows processing

    print(f"Fetching previously summarized article IDs from {SUMMARY_LOG_ID}...")
    query = f"SELECT id FROM `{SUMMARY_LOG_ID}`"
    try:
        query_job = client.query(query)
        summarized_ids = {row.id for row in query_job.result()}
        print(f"Found {len(summarized_ids)} previously summarized article IDs.")
        return summarized_ids
    except Exception as e:
        print(f"ERROR: Could not fetch summarized IDs from log table: {e}. Proceeding cautiously.")
        return set()


def fetch_articles_to_summarize(client, summarized_ids):
    """Fetches 'Strategic' articles that require summarization."""
    print("Fetching 'Strategic' articles requiring summarization...")
    query = f"""
        SELECT
            scored.id,
            scored.title,
            scored.source,
            raw.content
        FROM
            `{SCORED_TABLE_ID}` AS scored
        INNER JOIN
            `{RAW_TABLE_ID}` AS raw ON scored.id = raw.id
        WHERE
            scored.predicted_label = 'Strategic'
            AND scored.id NOT IN UNNEST(@id_list)
    """
    id_list_param = list(summarized_ids) if summarized_ids else [""]
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ArrayQueryParameter("id_list", "STRING", id_list_param),
        ]
    )
    try:
        df = client.query(query, job_config=job_config).to_dataframe()
        if df.empty:
            print("No new 'Strategic' articles found to summarize.")
            return None
        print(f"Successfully fetched {len(df)} new 'Strategic' articles for summarization.")
        return df
    except Exception as e:
        print(f"ERROR: Failed to fetch articles for summarization: {e}")
        return None


def generate_summary(model, article_title, article_content):
    """Generates an article summary using the configured Gemini model."""
    if not isinstance(article_content, str) or not article_content.strip():
        # print(f"  -- Info: No content available for '{article_title}'. Cannot summarize.") # Less verbose
        return "Unable to summarize due to missing content."

    MAX_LENGTH = 15000 # Increased limit slightly, adjust based on model and cost
    if len(article_content) > MAX_LENGTH:
        # print(f"  -- Warning: Content for '{article_title}' exceeds {MAX_LENGTH} chars. Truncating.") # Less verbose
        article_content = article_content[:MAX_LENGTH] + "\n... [Content Truncated]"

    prompt = f"""
    **Persona:** You are a highly skilled strategic analyst providing concise briefings for a tech executive.

    **Task:** Summarize the following article, extracting the most critical strategic insights and implications relevant to a business leader in the AI space.

    **Format & Tone Requirements:**
    1.  **Opening Hook (1 sentence):** Start with a single, impactful sentence summarizing the core news or announcement.
    2.  **Key Strategic Takeaways (2-3 bullet points):** Detail the main points, focusing on their strategic relevance, competitive impact, or potential business applications. Use '*' or '-' for bullets.
    3.  **Analyst's Take (1 sentence):** Conclude with a concise perspective, starting explicitly with "My take:", explaining *why* this development matters to the executive.
    4.  **Style:** Professional, direct, insightful, and concise. Avoid jargon, excessive detail, and promotional language.
    5.  If the input content is clearly insufficient, truncated, nonsensical, or lacks substance for a strategic summary, respond *only* with the exact phrase: "Unable to summarize due to insufficient content."

    **Input Article:**
    Title: {article_title}
    Content:
    {article_content}

    **Generated Summary:**
    """
    response = None
    try:
        # Add generation config for safety settings if needed
        safety_settings = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
        ]
        response = model.generate_content(prompt, safety_settings=safety_settings)

        # Check for safety blocks first
        if not response.candidates:
             # Handle cases where the response was blocked entirely
            print(f"  -- WARNING: Response blocked for '{article_title}'. Feedback: {response.prompt_feedback}")
            return "Summary blocked due to safety settings."

        # Access text from the first candidate
        if response.candidates[0].content.parts and response.candidates[0].content.parts[0].text:
             summary_text = response.candidates[0].content.parts[0].text.strip()
             # Further check if the model returned our specific refusal phrase
             if summary_text == "Unable to summarize due to insufficient content.":
                  # print(f"  -- Info: Model indicated insufficient content for '{article_title}'.") # Less verbose
                  return summary_text # Return the specific phrase
             return summary_text # Return the valid summary
        else:
            print(f"  -- Warning: Gemini API returned empty content part for '{article_title}'. Feedback: {response.prompt_feedback}")
            return "Summary generation resulted in empty output."

    except Exception as e:
        print(f"  -- ERROR: Gemini API call failed for '{article_title}': {e}")
        try:
            if response and response.prompt_feedback:
                print(f"  -- Prompt Feedback (on error): {response.prompt_feedback}")
        except (AttributeError, ValueError):
            pass
        return None # Indicate failure

# --- NEW Function: Save a single summary to BigQuery ---
def save_summary_to_bq(client, article_id, title, source, summary):
    """Saves a single generated summary to the articles_summarized table.

    Args:
        client: An initialized BigQuery client instance.
        article_id: The unique ID of the article.
        title: The title of the article.
        source: The source of the article.
        summary: The generated summary string.

    Returns:
        True if saving was successful, False otherwise.
    """
    # Define schema for the destination table
    summary_table_schema = [
        bigquery.SchemaField("id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("title", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("source", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("predicted_label", "STRING", mode="NULLABLE"), # Will be 'Strategic'
        bigquery.SchemaField("summary", "STRING", mode="NULLABLE"),
        # Add a timestamp for when the summary was generated/saved
        bigquery.SchemaField("summarization_timestamp", "TIMESTAMP", mode="REQUIRED"),
    ]

    # Ensure the target table exists
    if not ensure_table_exists(client, SUMMARIZED_TABLE_ID, summary_table_schema):
        print(f"ERROR: Cannot save summary for ID {article_id}. Target table missing.")
        return False

    # Prepare data row as a list of dictionaries (for insert_rows_json)
    rows_to_insert = [
        {
            "id": article_id,
            "title": title,
            "source": source,
            "predicted_label": "Strategic", # Hardcoded based on fetch logic
            "summary": summary,
            "summarization_timestamp": pd.Timestamp.utcnow().isoformat() # Use pandas for reliable UTC timestamp
        }
    ]

    errors = []
    try:
        # Use insert_rows_json for appending single/few rows efficiently
        errors = client.insert_rows_json(SUMMARIZED_TABLE_ID, rows_to_insert)
        if not errors:
            # print(f"    -> Successfully saved summary for ID: {article_id}") # Less verbose success message
            return True
        else:
            print(f"  -- ERROR: BigQuery insert errors occurred for ID {article_id}: {errors}")
            return False
    except Exception as e:
        print(f"  -- ERROR: Failed to insert summary row for ID {article_id} into BigQuery: {e}")
        return False


def log_summarized_ids(client, ids_to_log):
    """Logs successfully summarized article IDs to a BigQuery table."""
    if not ids_to_log:
        print("No article IDs to log as summarized in this run.")
        return
    print(f"Logging {len(ids_to_log)} successfully summarized article IDs to {SUMMARY_LOG_ID}...")
    id_df = pd.DataFrame({"id": ids_to_log})
    log_job_config = bigquery.LoadJobConfig(
        schema=[bigquery.SchemaField("id", "STRING", mode="REQUIRED")],
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
    )
    log_job = None
    try:
        log_job = client.load_table_from_dataframe(id_df, SUMMARY_LOG_ID, job_config=log_job_config)
        log_job.result()
        print("Successfully logged summarized article IDs.")
    except Exception as e:
        print(f"ERROR: Failed to log summarized IDs to BigQuery: {e}")
        if log_job and log_job.errors:
            print("BigQuery Load Job Errors:", log_job.errors)


def main():
    """Main execution function for the AI Newsletter Agent summarization pipeline."""
    print("Starting AI Newsletter Agent (Summarization Stage)...")
    bq_client, gemini_model = initialize_clients()
    if not bq_client or not gemini_model:
        print("Critical client initialization failed. Exiting.")
        return

    summarized_ids_log = get_already_summarized_ids(bq_client) # IDs from the log table
    articles_df = fetch_articles_to_summarize(bq_client, summarized_ids_log)

    if articles_df is None or articles_df.empty:
        print("Pipeline run finished: No new 'Strategic' articles to summarize.")
        return

    total_articles_to_process = len(articles_df)
    print(f"\n--- 🚀 Starting Generation for {total_articles_to_process} articles ---")

    successfully_processed_ids_this_run = [] # Track IDs processed *successfully* in this run
    summarized_count = 0 # Counter for this run

    # Process each article fetched for summarization.
    for index, article in articles_df.iterrows():
        article_id = article['id']
        title = str(article['title']) if pd.notna(article['title']) else "N/A"
        source = str(article['source']) if pd.notna(article['source']) else "N/A"
        content = str(article['content']) if pd.notna(article['content']) else ""

        # print(f"\n{'-'*40}") # Remove separator for less verbose output
        # print(f"📰 Processing Article: {title} (Source: {source}, ID: {article_id})") # Remove title print

        if title == "N/A" or not content:
            # print("  -- Skipping: Article has missing title or content.") # Less verbose skip
            summarized_count += 1 # Count skipped items towards progress
            print(f"  --> Progress: {summarized_count}/{total_articles_to_process} (Skipped - missing data)")
            continue

        # Generate the summary using the Gemini model.
        summary = generate_summary(gemini_model, title, content)

        summarized_count += 1 # Increment counter regardless of success for progress tracking

        # --- MODIFIED: Save immediately if successful, then log ID ---
        if summary and "Unable to summarize" not in summary and "Summary blocked" not in summary and "failed" not in summary:
            # Save the valid summary to BigQuery immediately
            save_successful = save_summary_to_bq(bq_client, article_id, title, source, summary)
            if save_successful:
                # Only if save worked, add to list for final logging
                successfully_processed_ids_this_run.append(article_id)
                print(f"  --> Progress: {summarized_count}/{total_articles_to_process} (Summarized & Saved)")
            else:
                 # Summary generated but failed to save
                 print(f"  --> Progress: {summarized_count}/{total_articles_to_process} (Summarized, SAVE FAILED)")
                 # Optionally add retry logic here for saving
        elif summary:
             # Log cases where the model explicitly refused or blocked, etc.
             print(f"  --> Progress: {summarized_count}/{total_articles_to_process} (Skipped - '{summary[:30]}...')")
             # We might still log this ID later if we consider "refusal" as "processed"
             # successfully_processed_ids_this_run.append(article_id) # Optional: Log refused IDs too?
        else:
            # Log summary generation failure (API error, etc.).
            print(f"  --> Progress: {summarized_count}/{total_articles_to_process} (FAILED - API/Network Error)")
            # Do not add to successfully_processed_ids_this_run


    print(f"\n{'-'*40}")
    print(f"--- Generation Loop Complete ---")
    print(f"Attempted: {total_articles_to_process}, Successfully Summarized & Saved in this run: {len(successfully_processed_ids_this_run)}")

    # Log the IDs processed successfully *in this specific run* to prevent re-fetching them next time.
    log_summarized_ids(bq_client, successfully_processed_ids_this_run)
    print("AI Newsletter Agent (Summarization Stage) finished.")


# Standard Python script execution check.
if __name__ == "__main__":
    main()