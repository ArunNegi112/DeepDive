from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Literal, Optional
from uuid import uuid4
import shutil
import os

# Import your existing code
from indexing import persist
from workflow import workflow
from langchain_core.messages import HumanMessage

# ------------------- FastAPI -------------------

app = FastAPI(title="DeepDive Backend")

# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],     # Change later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ------------------- Schemas -------------------

class ChatRequest(BaseModel):
    message: str
    thread_id: str
    retrieval_strategy: Optional[Literal["from_documents","search_web","both"]] = Field(default=None,description="Selected retrieval strategy.")


class ChatResponse(BaseModel):
    answer: str


# ------------------- Upload Endpoint -------------------

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF and index it into Chroma.
    """

    if not file.filename.endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    save_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Index document
    persist(save_path)

    return {
        "message": "Document indexed successfully.",
        "filename": file.filename
    }


# ------------------- Chat Endpoint -------------------

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    Runs LangGraph workflow.
    """

    config = {
        "configurable": {
            "thread_id": request.thread_id
        }
    }

    state = {
        "user_input": request.message,
        "messages": [
            HumanMessage(request.message)
        ]
    }

    response = workflow.invoke(
        state,
        config=config
    )

    return ChatResponse(
        answer=response["final_response"].content
    )


# ------------------- Optional -------------------

@app.get("/")
def root():
    return RedirectResponse(url="/chat")