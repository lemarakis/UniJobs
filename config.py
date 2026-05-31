import os
from dotenv import load_dotenv

load_dotenv()

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "database": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASS"),
    "port": os.getenv("DB_PORT", "5432")
}

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
JOBS_FEED_URL   = os.getenv("JOBS_FEED_URL", "http://localhost/all_universities_jobs.json")

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM   = 1536
AGENT_MODEL     = "gemini-2.5-flash"
