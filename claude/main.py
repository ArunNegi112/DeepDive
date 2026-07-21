"""
main.py
-------
FastAPI layer on top of backend.py's compiled `workflow`.

Endpoints:
  POST /upload-document      -> ingest a PDF (skipped automatically if already embedded)
  POST /chat                 -> run the graph for a user_input + thread_id, get final_response
  GET  /history/{thread_id}  -> read back the saved {'user':..., 'AI':...} turns for a thread

Run with:
  uvicorn main:app --reload
"""
import os
import shutil

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

import claude.db as db
from claude.backend import workflow, ingest_document_if_needed

app = FastAPI(title="DeepDive Research Assistant")

UPLOAD_DIR = "uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.on_event("startup")
def on_startup():
    db.init_db()


class ChatRequest(BaseModel):
    user_input: str
    thread_id: str = "default"


@app.post("/upload-document")
async def upload_document(file: UploadFile = File(...)):
    """Saves the uploaded PDF to disk, then ingests it (load -> split -> embed)
    only if a document with the same content hasn't been embedded before."""
    save_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = ingest_document_if_needed(save_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    return result


@app.post("/chat")
async def chat(req: ChatRequest):
    """Runs the graph for one user turn. thread_id both (a) lets LangGraph's
    SqliteSaver checkpointer resume that thread's graph state, and (b) scopes
    the saved chat_history rows so /history/{thread_id} returns the right transcript."""
    config = {"configurable": {"thread_id": req.thread_id}}
    try:
        result = workflow.invoke({"user_input": req.user_input}, config=config)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    final = result.get("final_response")
    final_text = final.content if hasattr(final, "content") else str(final)

    db.save_message(req.thread_id, req.user_input, final_text)

    return {"thread_id": req.thread_id, "response": final_text}


@app.get("/history/{thread_id}")
async def get_history(thread_id: str):
    return db.get_chat_history(thread_id)
