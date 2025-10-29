import os
import json
import feedparser
from google.cloud import bigquery
from google.api_core.exceptions import NotFound

# Configuration will be read from environment variables
# Example: BQ_TABLE_ID = "your-project.your_dataset.articles_raw"
# Example: RSS_SOURCES_JSON = '{"google_ai": "url1", "openai": "url2"}'

def fetch_articles_from_feeds(news_sources_dict):
    """Fetches articles from RSS feeds defined in the input dictionary."""
    print("Fetching articles from RSS feeds...")
    articles_to_load = []
    failed_feeds = []

    if not news_sources_dict:
        print("ERROR: NEWS_SOURCES dictionary is empty or not provided.")
        return [], ["Configuration Error: No RSS sources defined."]

    for source_name, url in news_sources_dict.items():
        try:
            feed = feedparser.parse(url)
            # Basic check if feed parsing was successful
            if feed.bozo:
                 raise feed.bozo_exception
            for entry in feed.entries:
                # Basic validation for essential fields
                if not entry.get('link') or not entry.get('title'):
                    print(f"Warning: Skipping entry from {source_name} due to missing link or title.")
                    continue

                article = {
                    # Use BQ-friendly field names directly if schema matches
                    "id": entry.link,
                    "source": source_name,
                    "title": entry.title,
                    "content": entry.summary if hasattr(entry, 'summary') else None,
                    # Ensure timestamp format is suitable for BQ TIMESTAMP
                    # published_parsed might need conversion/formatting
                    # "published_timestamp": entry.published_parsed if hasattr(entry, 'published_parsed') else None,
                    "label": None # Explicitly set label to None
                }
                articles_to_load.append(article)
        except Exception as e:
            error_message = f"Warning: Could not parse feed '{source_name}' ({url}). Error: {e}"
            print(error_message)
            failed_feeds.append(error_message)

    print(f"Fetched {len(articles_to_load)} total articles.")
    return articles_to_load, failed_feeds

def load_articles_to_bigquery(client, table_id, articles):
    """Loads a list of article dictionaries into BigQuery, skipping duplicates."""
    if not articles:
        print("No new articles to attempt loading.")
        return [], [] # No errors, nothing loaded

    all_errors = []
    loaded_count = 0

    # Ensure table ID is correctly formatted
    try:
        table_ref = client.get_table(table_id) # Verify table exists and get schema
        print(f"Verified BigQuery table: {table_id}")
    except NotFound:
        error_msg = f"ERROR: BigQuery table '{table_id}' not found."
        print(error_msg)
        return [], [error_msg] # Critical error, cannot load
    except Exception as e:
        error_msg = f"ERROR: Failed to access BigQuery table '{table_id}'. Error: {e}"
        print(error_msg)
        return [], [error_msg] # Critical error

    # Get existing IDs from BigQuery to prevent duplicates
    existing_ids = set()
    try:
        # Query only the 'id' column for efficiency
        query = f"SELECT id FROM `{table_id}`"
        query_job = client.query(query)
        existing_ids = {row.id for row in query_job.result()}
        print(f"Found {len(existing_ids)} existing article IDs in BigQuery.")
    except Exception as e:
        # Log error but proceed cautiously, duplicates might occur.
        error_message = f"Warning: Error querying existing IDs from '{table_id}': {e}. Proceeding with potential duplicates."
        print(error_message)
        all_errors.append(error_message)

    # Filter out articles that are already in the table
    new_articles = [article for article in articles if article.get("id") not in existing_ids]

    if not new_articles:
        print("No new articles to load after filtering duplicates.")
        return [], all_errors # Return existing non-critical errors

    print(f"Attempting to load {len(new_articles)} new articles into BigQuery...")

    # Define schema - slightly more robust to ensure fields exist
    # Match this EXACTLY with your BQ table schema
    schema = [
        bigquery.SchemaField("id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("source", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("title", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("content", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("label", "STRING", mode="NULLABLE"),
        # Add other fields like published_timestamp if they exist in your table
    ]

    # Prepare data ensuring all required fields are present, even if None
    rows_to_insert = []
    for article in new_articles:
         row = {field.name: article.get(field.name) for field in schema}
         # Ensure required 'id' is present
         if not row.get("id"):
             err = f"Skipping article due to missing required 'id': {article.get('title', 'N/A')}"
             print(err)
             all_errors.append(err)
             continue
         rows_to_insert.append(row)

    if not rows_to_insert:
        print("No valid new articles to insert after final validation.")
        return [], all_errors

    # Use insert_rows_json (suitable for Cloud Functions, handles smaller batches)
    # Note: If frequently loading large amounts, a batch load job triggered
    #       by the function might be better, but insert_rows_json is simpler.
    try:
        errors = client.insert_rows_json(table_id, rows_to_insert)
        if not errors:
            loaded_count = len(rows_to_insert)
            print(f"Successfully loaded {loaded_count} new articles into {table_id}.")
        else:
            error_message = f"Encountered errors during BigQuery insert_rows_json: {errors}"
            print(f"ERROR: {error_message}")
            all_errors.append(error_message)
            # Determine how many actually succeeded despite errors, if possible/needed
            # For simplicity, we'll report 0 loaded if any BQ errors occurred at this stage
            loaded_count = 0

    except Exception as e:
        error_message = f"CRITICAL ERROR during BigQuery insert_rows_json: {e}"
        print(error_message)
        all_errors.append(error_message)
        loaded_count = 0 # Assume failure if exception occurs

    return loaded_count, all_errors


def main_cf(event, context):
    """Google Cloud Function entry point.

    Args:
        event (dict): Event payload. For HTTP triggers, contains request data.
                      For Pub/Sub, contains message data. Not used directly here.
        context (google.cloud.functions.Context): Metadata for the event. Not used.

    Returns:
        tuple: A tuple containing a JSON-serializable response body (dict)
               and an HTTP status code (int).
    """
    print("Cloud Function execution started.")

    # --- Configuration Retrieval ---
    bq_table_id = os.environ.get('BQ_TABLE_ID')
    rss_sources_json = os.environ.get('RSS_SOURCES_JSON')

    if not bq_table_id:
        print("FATAL ERROR: BQ_TABLE_ID environment variable not set.")
        return {"status": "error", "message": "BQ_TABLE_ID not configured"}, 500
    if not rss_sources_json:
        print("FATAL ERROR: RSS_SOURCES_JSON environment variable not set.")
        return {"status": "error", "message": "RSS_SOURCES_JSON not configured"}, 500

    try:
        news_sources = json.loads(rss_sources_json)
    except json.JSONDecodeError as e:
        print(f"FATAL ERROR: Invalid JSON in RSS_SOURCES_JSON: {e}")
        return {"status": "error", "message": f"Invalid JSON in RSS_SOURCES_JSON: {e}"}, 500

    # --- Initialization ---
    try:
        bq_client = bigquery.Client()
        print("BigQuery client initialized.")
    except Exception as e:
        print(f"FATAL ERROR: Failed to initialize BigQuery client: {e}")
        return {"status": "error", "message": f"Failed to initialize BigQuery client: {e}"}, 500

    # --- Core Logic ---
    articles, fetch_errors = fetch_articles_from_feeds(news_sources)
    loaded_count, load_errors = load_articles_to_bigquery(bq_client, bq_table_id, articles)

    # --- Response Handling ---
    all_warnings_errors = fetch_errors + load_errors
    final_status = "success" if not load_errors else "partial_success" if loaded_count > 0 else "error"
    if any("ERROR:" in msg for msg in all_warnings_errors): # Promote status if critical errors occurred
         final_status = "error"

    # Construct response message
    message_parts = [f"Processed RSS feeds. Fetched {len(articles)} articles."]
    if loaded_count > 0:
        message_parts.append(f"Successfully loaded {loaded_count} new articles.")
    elif not articles:
         message_parts.append("No articles fetched.")
    elif not load_errors and loaded_count == 0:
         message_parts.append("No new articles needed loading after filtering duplicates.")

    if all_warnings_errors:
        message_parts.append("Warnings/Errors encountered:")
        message_parts.extend([f"- {msg}" for msg in all_warnings_errors])

    final_message = " ".join(message_parts)
    print(f"Cloud Function execution finished with status: {final_status}.")
    print(f"Final Message: {final_message}")

    status_code = 200 if final_status != "error" else 500
    return {"status": final_status, "message": final_message, "articles_fetched": len(articles), "articles_loaded": loaded_count}, status_code

# # Example of how to manually test the function locally (optional)
# if __name__ == "__main__":
#     # Set dummy environment variables for local testing
#     os.environ['BQ_TABLE_ID'] = "amiable-nova-475921-t3.newsletter_dataset.articles_raw"
#     os.environ['RSS_SOURCES_JSON'] = json.dumps({
#         "google_ai": "https://ai.googleblog.com/atom.xml",
#         "openai": "https://openai.com/blog/rss.xml",
#         "mit_news_ai": "https://news.mit.edu/rss/topic/artificial-intelligence2",
#         "techcrunch_ai": "https://techcrunch.com/category/artificial-intelligence/feed/",
#         "wired_ai": "https://www.wired.com/feed/category/business/artificial-intelligence/rss"
#     })
#     # Call the function with dummy event/context
#     response, code = main_cf(None, None)
#     print(f"\nLocal Test Result (HTTP {code}):")
#     print(json.dumps(response, indent=2))
