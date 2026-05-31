import requests
import json
import sys
import urllib3
import db_utils
import llm_utils
import text_utils
from config import JOBS_FEED_URL


# Απενεργοποίηση των warnings για requests χωρίς SSL
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

def fetch_jobs_feed(source=None):
    if source and not source.startswith('http'):
        print(f"Read local file: {source}...")
        with open(source, 'r', encoding='utf-8') as f:
            return json.load(f)
    elif source:
        url = source
        print(f"Read URL: {url}...")
    else:
        url = JOBS_FEED_URL
        print(f"Read URL: {url}...")
    
    response = requests.get(url, timeout=30, verify=False)
    response.raise_for_status()
    jobs_list = response.json()
    return jobs_list


def process_single_job(cursor, item: dict) -> bool:
    # 1. Παίρνουμε τα δεδομένα (fallback σε κενό string)
    url = item.get("url", "")
    title = item.get("title", "")
    company = item.get("company_from_body") or item.get("company", "")
    university = item.get("university", "")
    publish_date = item.get("publish_date", "")
    deadline = item.get("deadline", "")
    category = item.get("category", "")
    body = item.get("body", "")

    if not url or not title:
        return False

    # 2. Combined Text για το DB και τα Embeddings
    combined_text = f"{title}\n\n{body}"

    # 3. Hash για deduplication (για να δούμε αν άλλαξε η αγγελία)
    current_hash = text_utils.sha256_text(url + combined_text)
    
    # 4. η αγγελία υπάρχει ήδη ?
    query_check = "SELECT content_hash FROM uni_job_postings WHERE url = %s"
    cursor.execute(query_check, (url,))
    row = cursor.fetchone()
    old_hash = row[0] if row else None

    if old_hash == current_hash:
        # Ίδια αγγελία, απλά γίνεται touch (updated_at & is_active)
        query_touch = """
            UPDATE uni_job_postings
            SET is_active = TRUE, updated_at = NOW()
            WHERE url = %s
        """
        cursor.execute(query_touch, (url,))
        print(f"[-] Αμετάβλητη αγγελία: '{title}'.")
        return True

    # 5. Δεν είναι ίδια, οπότε παίρνουμε Embedding
    vector = llm_utils.create_embedding(combined_text)

    # 6. Upsert στο uni_job_postings
    query_upsert = """
        INSERT INTO uni_job_postings
        (url, university, title, company, publish_date, deadline, category, description, content_hash, embedding, is_active, created_at, updated_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, TRUE, NOW(), NOW())
        ON CONFLICT (url) DO UPDATE SET
            university = EXCLUDED.university,
            title = EXCLUDED.title,
            company = EXCLUDED.company,
            publish_date = EXCLUDED.publish_date,
            deadline = EXCLUDED.deadline,
            category = EXCLUDED.category,
            description = EXCLUDED.description,
            content_hash = EXCLUDED.content_hash,
            embedding = EXCLUDED.embedding,
            is_active = TRUE,
            updated_at = NOW()
    """
    cursor.execute(query_upsert, (
        url, university, title, company, publish_date, deadline, category, 
        body, current_hash, vector
    ))

    if old_hash is None:
        print(f"[+] Νέα αγγελία: '{title}'.")
    else:
        print(f"[*] Η αγγελία '{title}' τροποποιήθηκε.")

    return True

def process_job_feed(source=None):
    conn = None
    cursor = None
    print("DB Connection")
    try:
        conn = db_utils.get_db_connection()
        cursor = conn.cursor()

        # Παίρνουμε την ώρα έναρξης για να μαρκάρουμε στο τέλος όσες εγγραφές δεν βρέθηκαν στο feed
        cursor.execute("SELECT NOW()")
        sync_started_at = cursor.fetchone()[0]

        jobs_list = fetch_jobs_feed(source)

        for item in jobs_list:
            try:
                process_single_job(cursor, item)
                conn.commit()
            except Exception as e:
                print(f"  [!] Σφάλμα στην αγγελία {item.get('url', 'UNKNOWN')}: {e}")
                conn.rollback()

        print("Μαρκάρισμα αγγελιών που δεν υπάρχουν πια στο feed ως inactive")
        query_inactive = """
            UPDATE uni_job_postings
            SET is_active = FALSE, updated_at = NOW()
            WHERE updated_at < %s AND is_active = TRUE
        """
        cursor.execute(query_inactive, (sync_started_at,))
        conn.commit()

        print("SYNC OK")
    except Exception as e:
        print(f"  [!] Error: {e}")
        if conn is not None:
            conn.rollback()
    finally:
        db_utils.close_db(cursor, conn)

if __name__ == "__main__":
    source_arg = sys.argv[1] if len(sys.argv) > 1 else None
    process_job_feed(source_arg)
