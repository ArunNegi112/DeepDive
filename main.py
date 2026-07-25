from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.responses import RedirectResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Literal, Optional
from uuid import uuid4
import shutil
import os
from auth import (
    init_db, create_user, authenticate_user, create_access_token,
    get_current_user, UserAuth, Token
)


# Import your existing code
from indexing import persist
from workflow import workflow
from langchain_core.messages import HumanMessage

# ------------------- FastAPI -------------------

app = FastAPI(title="DeepDive Backend")
init_db()  # add near app startup, after `app = FastAPI(...)`

# ----------------------------------------------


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
async def upload_document(file: UploadFile = File(...),current_user=Depends(get_current_user)):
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
@app.post("/auth/signup", response_model=Token)
def signup(user: UserAuth):
    create_user(user.username, user.password)
    token = create_access_token({"sub": user.username})
    return Token(access_token=token)

@app.post("/auth/login", response_model=Token)
def login(user: UserAuth):
    authenticated = authenticate_user(user.username, user.password)
    if not authenticated:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = create_access_token({"sub": user.username})
    return Token(access_token=token)

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, current_user=Depends(get_current_user)):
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

    def event_generator():
        for chunk in workflow.stream(state, config=config, stream_mode="messages"):
            # chunk shape depends on your graph — see note below
            token = chunk[0].content if hasattr(chunk[0], "content") else str(chunk)
            if token:
                yield token

    return StreamingResponse(event_generator(), media_type="text/plain")


# ------------------- Optional -------------------

@app.get("/")
def root():
    return RedirectResponse(url="/chat")