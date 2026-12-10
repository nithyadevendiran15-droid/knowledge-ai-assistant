
"""FastAPI server: serves the chat website at / and the RAG API at /chat.

Run from the project root: uvicorn api.main:app --reload
"""
from pathlib import Path
import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from chatbot.rag import ask_question

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"

app = FastAPI(
    title="Knowledge AI Assistant API",
    version="1.0.0",
    description="Ask questions against the local PDF knowledge base.",
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "message": "Knowledge AI Assistant API is running"
    }


@app.post("/chat")
def chat(request: ChatRequest):
    try:
        return ask_question(request.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        logging.exception("Chat request failed")
        raise HTTPException(
            status_code=500,
            detail="Chat request failed. Check server logs."
        )


# Website: http://127.0.0.1:8000/
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
def home():
    return FileResponse(WEB_DIR / "index.html")
