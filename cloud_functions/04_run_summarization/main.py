import os
import json
import pandas as pd
from google.cloud import bigquery
import google.generativeai as genai
from google.api_core.exceptions import NotFound
from datetime import datetime, timezone # Use timezone for UTC
import functions_framework # Required for GCF Gen2 background functions if not HTTP
import time # For potential retries or delays

# --- Configuration (Read from Environment Variables) ---
# PROJECT_ID = os.environ.get("PROJECT_ID", "default-project") # Set during deploy
# DATASET_ID = os.environ.get("DATASET_ID", "default-dataset") # Set during deploy
# GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") # Set during deploy (consider Secret Manager for production)
# SCORED_TABLE_ID = f"{PROJECT_ID}.{DATASET_ID}.articles_scored" # Constructed in main_cf
# RAW_TABLE_ID = f"{PROJECT_ID}.{DATASET_ID}.articles_raw" # Constructed in main_cf
# SUMMARY_LOG_ID = f"{PROJECT_ID}.{DATASET_ID}.summaries_processed_log" # Constructed in main_cf
# SUMMARIZED_TABLE_ID = f"{PROJECT_ID}.{DATASET_ID}.articles_summarized" # Constructed in main_cf
GEMINI_MODEL_NAME = os.environ.get("GEMINI_MODEL_NAME", "gemini-1.5-flash") # Default, can be overridden

# --- Helper Functions (Adapted from 04_run_newsletter.py) ---

def initialize_gemini(api_key):
    """Initializes and returns the Gemini client."""
    try:
        if not api_key:
            print("ERROR: GEMINI_API_KEY environment variable not found for Gemini client.")
            return None
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(GEMINI_MODEL_NAME)
        print(f"Gemini client initialized successfully (using {GEMINI_MODEL_NAME}).")
        return model
    except Exception as e:
        print(f"ERROR: Failed to initialize Gemini client: {e}")
        return None

def get_already_summarized_ids(client, summary_log_id):
    """Retrieves the set of article IDs already summarized."""
    # Attempt to create the log table idempotently.
    try:
        schema = [bigquery.SchemaField("id", "STRING", mode="REQUIRED")]
        table = bigquery.Table(summary_log_id, schema=schema)
        client.create_table(table, exists_ok=True)
        print(f"Ensured summary log table exists: {summary_log_id}")
    except Exception as e:
        print(f"Warning: Issue during summary log table check/creation: {e}")
        pass

    print(f"Fetching previously summarized article IDs from {summary_log_id}...")
    query = f"SELECT id FROM `{summary_log_id}`"
    try:
        query_job = client.query(query)
        summarized_ids = {row.id for row in query_job.result()}
        print(f"Found {len(summarized_ids)} previously summarized article IDs.")
        return summarized_ids
    except Exception as e:
        print(f"ERROR: Could not fetch summarized IDs from log table: {e}. Proceeding cautiously.")
        return set()

def fetch_articles_to_summarize(client, scored_table_id, raw_table_id, summarized_ids):
    """Fetches 'Strategic' articles that require summarization."""
    print("Fetching 'Strategic' articles requiring summarization...")
    query = f"""
        SELECT
            scored.id,
            scored.title,
            scored.source,
            scored.predicted_label,
            raw.content
        FROM `{scored_table_id}` AS scored
        INNER JOIN `{raw_table_id}` AS raw ON scored.id = raw.id
        WHERE
            scored.predicted_label = 'Strategic'
            AND scored.id NOT IN UNNEST(@id_list)
        ORDER BY scored.id -- Add deterministic ordering if needed
        LIMIT 50 -- IMPORTANT: Limit batch size to avoid long runtimes / high costs per invocation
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
            print("No new 'Strategic' articles found to summarize in this batch.")
            return None
        print(f"Successfully fetched {len(df)} new 'Strategic' articles for summarization (limited batch).")
        return df
    except Exception as e:
        print(f"ERROR: Failed to fetch articles for summarization: {e}")
        return None

def generate_summary_with_retry(model, article_title, article_content, max_retries=2, initial_delay=1):
    """Generates summary using Gemini with simple exponential backoff retry."""
    # (Same prompt as before)
    MAX_LENGTH = 15000
    if not isinstance(article_content, str) or not article_content.strip():
        print(f"  -- Info: No content available for '{article_title}'. Cannot summarize.")
        return "Unable to summarize due to missing content."
    if len(article_content) > MAX_LENGTH:
        print(f"  -- Warning: Content for '{article_title}' exceeds {MAX_LENGTH} chars. Truncating.")
        article_content = article_content[:MAX_LENGTH] + "\n... [Content Truncated]"

    prompt = f"""
    **Persona:** You are a highly skilled strategic analyst providing concise briefings for a tech executive.
    **Task:** Summarize the following article... [rest of prompt is the same as before] ...
    **Generated Summary:**
    """

    current_retry = 0
    delay = initial_delay
    while current_retry <= max_retries:
        response = None
        try:
            response = model.generate_content(prompt)
            if response.text and response.text.strip():
                # Basic check for refusal phrase
                if response.text.strip() == "Unable to generate strategic summary from provided content.":
                    print(f"  -- Info: Model indicated insufficient content for '{article_title}'.")
                return response.text.strip() # Success or specific refusal
            else:
                # Handle empty but non-error response
                print(f"  -- Warning: Gemini API returned an empty or invalid summary for '{article_title}' (Attempt {current_retry+1}).")
                try:
                    if response and response.prompt_feedback: print(f"  -- Prompt Feedback: {response.prompt_feedback}")
                except (AttributeError, ValueError): pass
                return "Summary generation resulted in empty output." # Consider this a failure for retry purposes? Let's return it.

        except Exception as e:
            # Check for common retryable errors (e.g., rate limits, temporary server issues)
            error_str = str(e).lower()
            is_retryable = "rate limit" in error_str or "429" in error_str or "503" in error_str or "internal error" in error_str

            print(f"  -- ERROR: Gemini API call failed for '{article_title}' (Attempt {current_retry+1}/{max_retries+1}): {e}")
            try:
                if response and response.prompt_feedback: print(f"  -- Prompt Feedback (on error): {response.prompt_feedback}")
            except (AttributeError, ValueError): pass

            if is_retryable and current_retry < max_retries:
                print(f"  -- Retrying in {delay} seconds...")
                time.sleep(delay)
                delay *= 2 # Exponential backoff
                current_retry += 1
            else:
                print("  -- Max retries reached or error not retryable. Giving up.")
                return None # Indicate final failure
    return None # Should not be reached, but safety return


def save_summaries_to_bq(client, summarized_table_id, summaries_data):
    """Saves the generated summaries and metadata to BigQuery."""
    if not summaries_data:
        print("No valid summaries were generated in this run to save.")
        return 0, []

    print(f"Attempting to save {len(summaries_data)} generated summaries to {summarized_table_id}...")
    schema = [
        bigquery.SchemaField("id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("source", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("title", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("predicted_label", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("summary", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("summary_timestamp", "TIMESTAMP", mode="REQUIRED"),
    ]
    df_to_load = pd.DataFrame(summaries_data)
    # Ensure timestamp column is correct type for BQ
    df_to_load['summary_timestamp'] = pd.to_datetime(df_to_load['summary_timestamp']).dt.tz_localize(None)

    job_config = bigquery.LoadJobConfig(
        schema=schema,
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        create_disposition=bigquery.CreateDisposition.CREATE_IF_NEEDED,
    )

    load_job = None
    errors = []
    saved_count = 0
    try:
        load_job = client.load_table_from_dataframe(df_to_load, summarized_table_id, job_config=job_config)
        load_job.result()
        if not load_job.errors:
            saved_count = len(df_to_load)
            print(f"Successfully saved {saved_count} summaries to {summarized_table_id}.")
        else:
            err_msg = f"Errors encountered while saving summaries to {summarized_table_id}: {load_job.errors}"
            print(f"ERROR: {err_msg}")
            errors.append(err_msg)
    except Exception as e:
        err_msg = f"CRITICAL ERROR saving summaries to {summarized_table_id}: {e}"
        print(err_msg)
        errors.append(err_msg)
        if load_job and load_job.errors: print("BigQuery Job Errors:", load_job.errors)

    return saved_count, errors


def log_summarized_ids(client, summary_log_id, ids_to_log):
    """Logs successfully summarized article IDs to the log table."""
    if not ids_to_log:
        print("No article IDs to log as summarized in this run.")
        return [] # No errors

    print(f"Attempting to log {len(ids_to_log)} summarized IDs to {summary_log_id}...")
    id_df = pd.DataFrame({"id": ids_to_log})
    log_job_config = bigquery.LoadJobConfig(
        schema=[bigquery.SchemaField("id", "STRING", mode="REQUIRED")],
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
    )

    log_job = None
    errors = []
    try:
        log_job = client.load_table_from_dataframe(id_df, summary_log_id, job_config=log_job_config)
        log_job.result()
        print("Successfully logged summarized article IDs.")
    except Exception as e:
        err_msg = f"ERROR: Failed to log summarized IDs to BigQuery: {e}"
        print(err_msg)
        errors.append(err_msg)
        if log_job and log_job.errors: print("BigQuery Log Job Errors:", log_job.errors)

    return errors


# --- Cloud Function Entry Point ---
# @functions_framework.http
# def main_cf(request): # Use 'request' for HTTP triggers
# OR
@functions_framework.cloud_event
def main_cf(cloud_event): # Use 'cloud_event' for Pub/Sub, Storage triggers
    """Google Cloud Function entry point for summarizing articles.

    Args:
        request (flask.Request): HTTP request object (for HTTP trigger).
                                   OR
        cloud_event (cloudevents.http.CloudEvent): The event payload (for event triggers).

    Returns:
        tuple: A tuple containing JSON response and status code (for HTTP).
               Ignored/logged for event triggers.
    """
    print("Cloud Function: Run Summarization started.")

    # --- Get Configuration ---
    project_id = os.environ.get("PROJECT_ID")
    dataset_id = os.environ.get("DATASET_ID")
    gemini_api_key = os.environ.get("GEMINI_API_KEY") # Consider Secret Manager in production

    if not project_id or not dataset_id:
         print("FATAL ERROR: PROJECT_ID or DATASET_ID environment variable not set.")
         return {"status": "error", "message": "Project/Dataset ID not configured"}, 500
    if not gemini_api_key:
         print("FATAL ERROR: GEMINI_API_KEY environment variable not set.")
         return {"status": "error", "message": "GEMINI_API_KEY not configured"}, 500

    scored_table_id = f"{project_id}.{dataset_id}.articles_scored"
    raw_table_id = f"{project_id}.{dataset_id}.articles_raw"
    summary_log_id = f"{project_id}.{dataset_id}.summaries_processed_log"
    summarized_table_id = f"{project_id}.{dataset_id}.articles_summarized"

    # --- Initialization ---
    try:
        bq_client = bigquery.Client(project=project_id)
        print("BigQuery client initialized.")
    except Exception as e:
        print(f"FATAL ERROR: Failed to initialize BigQuery client: {e}")
        return {"status": "error", "message": f"BigQuery client init failed: {e}"}, 500

    gemini_model = initialize_gemini(gemini_api_key)
    if gemini_model is None:
        return {"status": "error", "message": "Failed to initialize Gemini client"}, 500

    # --- Core Logic ---
    summarized_ids = get_already_summarized_ids(bq_client, summary_log_id)
    articles_df = fetch_articles_to_summarize(bq_client, scored_table_id, raw_table_id, summarized_ids)

    if articles_df is None or articles_df.empty:
        print("Pipeline run finished: No new articles to summarize in this batch.")
        return {"status": "success", "message": "No new articles to summarize", "summaries_generated": 0}, 200

    print(f"\n--- Generating Summaries for {len(articles_df)} articles ---")
    summaries_to_save = []
    ids_successfully_summarized = []
    api_errors_encountered = 0

    for index, article in articles_df.iterrows():
        article_id = article['id']
        title = str(article['title']) if pd.notna(article['title']) else "N/A"
        source = str(article['source']) if pd.notna(article['source']) else "N/A"
        predicted_label = str(article['predicted_label']) if pd.notna(article['predicted_label']) else "N/A"
        content = str(article['content']) if pd.notna(article['content']) else ""

        print(f"\n{'-'*20}\n📰 Processing: {title} ({source})")

        if title == "N/A" or not content:
            print("  -- Skipping: Missing title or content.")
            continue

        summary = generate_summary_with_retry(gemini_model, title, content)

        # Check if summary generation succeeded (not None)
        if summary is not None:
             # Further check if it's a valid summary vs. a specific non-summary message
             is_valid_summary = "Unable to summarize" not in summary and "empty output" not in summary
             if is_valid_summary:
                 print(f"  -- Success: Summary generated.")
                 summaries_to_save.append({
                     "id": article_id,
                     "source": source,
                     "title": title,
                     "predicted_label": predicted_label,
                     "summary": summary,
                     "summary_timestamp": datetime.now(timezone.utc) # Use UTC timestamp
                 })
                 ids_successfully_summarized.append(article_id)
             else:
                 # Log the specific non-summary message returned by the model
                 print(f"  -- Info: Model returned non-summary message: '{summary}'")
                 # Do NOT add to summaries_to_save, but DO log the ID as processed
                 # to avoid retrying content the model deemed unsuitable.
                 ids_successfully_summarized.append(article_id)
        else:
             # Log API failure after retries
             print(f"  -- Failed to generate summary for {article_id} after retries.")
             api_errors_encountered += 1
             # Do not log ID here, allow retry on next run if it was a transient error

    print(f"\n{'-'*20}\n--- Generation Loop Complete ---")
    print(f"Attempted: {len(articles_df)}, Successfully Summarized & Saved in this run: {len(summaries_to_save)}")
    if api_errors_encountered > 0:
        print(f"API errors after retries: {api_errors_encountered}")


    # --- Save Results ---
    saved_count, save_errors = save_summaries_to_bq(bq_client, summarized_table_id, summaries_to_save)
    log_errors = log_summarized_ids(bq_client, summary_log_id, ids_successfully_summarized) # Log IDs even if save failed

    # --- Response Handling ---
    all_errors = save_errors + log_errors
    final_status = "success" if not all_errors else "partial_success" if saved_count > 0 else "error"
    if any("ERROR:" in msg for msg in all_errors) or any("CRITICAL ERROR" in msg for msg in all_errors):
         final_status = "error"

    message_parts = [f"Fetched {len(articles_df)} articles for summarization."]
    if saved_count > 0: message_parts.append(f"Successfully saved {saved_count} summaries.")
    if len(ids_successfully_summarized) > 0: message_parts.append(f"Logged {len(ids_successfully_summarized)} as processed.")
    if api_errors_encountered > 0: message_parts.append(f"Encountered {api_errors_encountered} API errors after retries.")

    if all_errors:
        message_parts.append("Warnings/Errors during save/log:")
        message_parts.extend([f"- {msg}" for msg in all_errors])

    final_message = " ".join(message_parts)
    print(f"Cloud Function: Run Summarization finished with status: {final_status}.")
    print(f"Final Message: {final_message}")

    status_code = 200 if final_status != "error" else 500
    return {"status": final_status, "message": final_message, "summaries_generated_saved": saved_count, "articles_processed_logged": len(ids_successfully_summarized)}, status_code

# Note: No __main__ block needed for Cloud Functions deployment typically
