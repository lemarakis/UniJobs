import psycopg2
import psycopg2.extras
from config import DB_CONFIG


SQL_GET_JOB_BY_URL = """
    SELECT url,
           title,
           company,
           university,
           category,
           publish_date,
           deadline,
           description,
           is_active,
           created_at,
           updated_at
    FROM uni_job_postings
    WHERE url = %s
"""

# <=> Cosine Distance
# <-> Euclidean Distance
# <#> Inner Product
SQL_SEARCH_JOBS = """
    SELECT url,
           title,
           company,
           university,
           category,
           publish_date,
           deadline,
           description,
           is_active,
           1 - (embedding <=> %s::vector) AS similarity
    FROM uni_job_postings
    WHERE is_active = TRUE
    ORDER BY embedding <=> %s::vector
    LIMIT %s
"""


def get_db_connection():
    conn = psycopg2.connect(**DB_CONFIG)
    return conn


def get_job_details_by_url(url: str) -> dict | None:
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)

        cursor.execute(SQL_GET_JOB_BY_URL, [url])
        row = cursor.fetchone()

        if row is None:
            return None

        result = {
            "url": row['url'],
            "title": row['title'],
            "company": row['company'],
            "university": row['university'],
            "category": row['category'],
            "publish_date": row['publish_date'],
            "deadline": row['deadline'],
            "description": row['description'],
            "is_active": row['is_active'],
            "created_at": str(row['created_at']),
            "updated_at": str(row['updated_at'])
        }

        return result
    finally:
        close_db(cursor, conn)


def search_jobs_by_embedding(embedding: list[float], top_k: int) -> list[dict]:
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)

        cursor.execute(
            SQL_SEARCH_JOBS,
            [
                embedding,
                embedding,
                top_k
            ]
        )

        rows = cursor.fetchall()
        results = []

        for row in rows:
            item = {
                "url": row['url'],
                "title": row['title'],
                "company": row['company'],
                "university": row['university'],
                "category": row['category'],
                "publish_date": row['publish_date'],
                "deadline": row['deadline'],
                "description": row['description'],
                "is_active": row['is_active'],
                "similarity": float(row['similarity']) if row['similarity'] is not None else None
            }
            results.append(item)

        return results
    finally:
        close_db(cursor, conn)


def close_db(cursor, conn):

    if cursor is not None:
        cursor.close()
    if conn is not None:
        conn.close()
