from langchain_google_genai import GoogleGenerativeAIEmbeddings
from config import GOOGLE_API_KEY, EMBEDDING_MODEL, EMBEDDING_DIM
import db_utils


EMBEDDER = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    google_api_key=GOOGLE_API_KEY,
    output_dimensionality=EMBEDDING_DIM
)



def create_embedding(text: str | None) -> list[float]:
    if text is None:
        text = ""
    vector = EMBEDDER.embed_documents([text])[0]
    return vector



def search_jobs(query_text: str, top_k: int = 5) -> list[dict]:
    query_embedding = create_embedding(query_text)

    results = db_utils.search_jobs_by_embedding(
        embedding=query_embedding,
        top_k=top_k
    )
    return results
