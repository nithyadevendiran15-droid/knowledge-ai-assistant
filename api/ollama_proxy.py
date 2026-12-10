
import os
import hmac
import requests

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse

app = FastAPI(title="Secure Ollama Proxy")

OLLAMA_URL = "http://127.0.0.1:11434"

# Only allow the Ollama endpoints our RAG app needs.
ALLOWED_PATHS = {
    "api/tags",
    "api/show",
    "api/chat",
    "api/embed",
    "api/embeddings",
    "api/version",
}


@app.api_route("/{path:path}", methods=["GET", "POST"])
async def proxy(path: str, request: Request):

    # Read the secret from an environment variable.
    secret = os.getenv("OLLAMA_PROXY_TOKEN")

    if not secret:
        raise HTTPException(
            status_code=503,
            detail="Proxy authentication is not configured."
        )

    # Check the authentication token.
    auth_header = request.headers.get("Authorization", "")
    expected = f"Bearer {secret}"

    if not hmac.compare_digest(auth_header, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token."
        )

    # Reject requests to endpoints outside our allowlist.
    if path not in ALLOWED_PATHS:
        raise HTTPException(
            status_code=404,
            detail="Ollama endpoint not allowed."
        )

    # Forward the request to local Ollama.
    try:
        response = requests.request(
            method=request.method,
            url=f"{OLLAMA_URL}/{path}",
            data=await request.body(),
            headers={
                "Content-Type": request.headers.get(
                    "content-type", "application/json"
                )
            },
            stream=True,
            timeout=(10, None)
        )

        def stream_response():
            try:
                for chunk in response.iter_content(8192):
                    if chunk:
                        yield chunk
            finally:
                response.close()

        return StreamingResponse(
            stream_response(),
            status_code=response.status_code,
            media_type=response.headers.get(
                "content-type", "application/json"
            )
        )

    except requests.RequestException:
        raise HTTPException(
            status_code=502,
            detail="Could not connect to local Ollama."
        )
