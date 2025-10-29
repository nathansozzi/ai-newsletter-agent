import feedparser
import os
from google.cloud import bigquery
from datetime import datetime

# --- Configuration ---

# This is the full 'path' to the agent table in BigQuery
TABLE_ID = "amiable-nova-475921-t3.newsletter_dataset.articles_raw"

# Define the sources (Risk R-3 Mitigation: Use RSS feeds)
# These are high-signal, reliable sources
NEWS_SOURCES = {
    "google_ai": "https://ai.googleblog.com/atom.xml",
    "openai": "https://openai.com/blog/rss.xml",
    "mit_news_ai": "https://news.mit.edu/rss/topic/artificial-intelligence2",
    "techcrunch_ai": "https://techcrunch.com/category/artificial-intelligence/feed/",
    "wired_ai": "https://www.wired.com/feed/category/business/artificial-intelligence/rss"
}

# --- End Configuration ---

def initialize_bigquery_client():
    """Initializes the BigQuery client."""
    # This automatically uses the GOOGLE_APPLICATION_CREDENTIALS env var
    try:
        client = bigquery.Client()
        print("BigQuery client initialized successfully.")
        return client
    except Exception as e:
        print(f"Error initializing BigQuery client: {e}")
        print("Please ensure your GOOGLE_APPLICATION_CREDENTIALS environment variable is set correctly.")
        return None

def fetch_articles():
    """Fetches articles from all configured RSS feeds."""
    print("Fetching articles from RSS feeds...")
    articles_to_load = []
    
    for source_name, url in NEWS_SOURCES.items():
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries:
                # Use entry.link as the unique ID
                # Use entry.summary as the content (MVP trade-off: In a v2 is better advize to fetch full article text)
                # Get content, trying 'summary' first, then 'description' as a fallback
                content = ""
                if hasattr(entry, 'summary'):
                    content = entry.summary
                elif hasattr(entry, 'description'):
                    content = entry.description

                article = {
                    "id": entry.link,
                    "source": source_name,
                    "title": entry.title,
                    "content": content  # Use the safe 'content' variable
                    # 'label' is intentionally left out; it's NULL by default
                }
                articles_to_load.append(article)
        except Exception as e:
            print(f"Warning: Could not parse feed {source_name} at {url}. Error: {e}")
            
    print(f"Fetched {len(articles_to_load)} total articles.")
    return articles_to_load

def load_articles(client, new_articles):
    """
    Loads a list of articles into BigQuery using a batch load job.
    """
    if not new_articles:
        print("No new articles to load.")
        return

    print(f"Starting batch load job for {len(new_articles)} articles...")

    # Define the job configuration
    # We use WRITE_APPEND to add new rows to the existing table.
    job_config = bigquery.LoadJobConfig(
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        # autodetect=True, # Uncomment this if your table schema isn't defined
                          # and you want BigQuery to guess it from the data.
    )

    # Use load_table_from_json() instead of insert_rows_json()
    # This method takes your list of Python dictionaries (json_rows) directly
    job = client.load_table_from_json(
        new_articles, TABLE_ID, job_config=job_config
    )

    try:
        # Wait for the job to complete
        job.result()
        print(f"Successfully loaded {len(new_articles)} articles into {TABLE_ID}")
        errors = [] # Assume success if job.result() doesn't raise
        
        # Check for non-fatal errors
        if job.errors:
            print("Job completed, but with errors:")
            errors = job.errors
            for error in job.errors:
                print(f"- {error['message']}")
        
        return errors

    except Exception as e:
        print(f"Error during batch load job: {e}")
        # Log the full job errors if they exist
        if job.errors:
            print("Job errors:")
            for error in job.errors:
                print(f"- {error}")
        return [str(e)] # Return the exception as an error

def main():
    client = initialize_bigquery_client()
    if client:
        articles = fetch_articles()
        load_articles(client, articles)

if __name__ == "__main__":
    # Ensure the GOOGLE_APPLICATION_CREDENTIALS is set
    # e.g., export GOOGLE_APPLICATION_CREDENTIALS="[KEY_FILE_NAME].json"
    if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        print("Error: GOOGLE_APPLICATION_CREDENTIALS environment variable not set.")
    else:
        main()