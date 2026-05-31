from fastapi import FastAPI, HTTPException, Query
from typing import List, Dict, Any
import uvicorn

import llm_utils
import db_utils

app = FastAPI(
    title="UniJobs API",
    description="API for UniJobs searching and retrieving job details",
    version="1.0.0"
)


@app.get("/api/jobs/search", response_model=List[Dict[str, Any]])
def search_jobs(
    query_text: str = Query(..., description="Aναζήτηση (π.χ. 'Θέσεις Python στην Αθήνα')"),
    top_k: int = Query(5, description="Πλήθος αποτελεσμάτων")
):
    try:
        results = llm_utils.search_jobs(query_text=query_text, top_k=top_k)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/jobs/details", response_model=Dict[str, Any])
def get_job_details(
    url: str = Query(..., description="URL αγγελίας")
):
    try:
        job = db_utils.get_job_details_by_url(url)
        if not job:
            raise HTTPException(status_code=404, detail="Η αγγελία δεν βρέθηκε")
        return job
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8004, reload=True)
