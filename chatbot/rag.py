
"""Step 2 of RAG: question -> embed -> search ChromaDB -> prompt -> LLM answer + sources.

Test in the terminal:  python chatbot/rag.py
"""
import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv()

VECTOR_DIR = os.getenv("VECTOR_DIR", "vector_db")
COLLECTION = os.getenv("CHROMA_COLLECTION", "knowledge_base")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen2.5:3b")
TOP_K = int(os.getenv("TOP_K", "4"))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_PROXY_TOKEN = os.getenv("OLLAMA_PROXY_TOKEN")
AUTH_HEADERS = {
    "Authorization": f"Bearer {OLLAMA_PROXY_TOKEN}"
}
embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL,
    base_url=OLLAMA_BASE_URL,
    client_kwargs={"headers": AUTH_HEADERS}
)

vector_store = Chroma(
    collection_name=COLLECTION,
    persist_directory=VECTOR_DIR,
    embedding_function=embeddings,
)

llm = ChatOllama(
    model=CHAT_MODEL,
    temperature=0,
    base_url=OLLAMA_BASE_URL,
    client_kwargs={"headers": AUTH_HEADERS}
)

PROMPT = """You are a careful Knowledge AI Assistant.
Answer the question using ONLY the CONTEXT below.
If the context does not contain the answer, say:
"I could not find that information in the uploaded documents."
Do not invent facts. Mention the source file/page when useful.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""


def ask_question(question: str) -> dict:
    question = question.strip()
    if not question:
        raise ValueError("Question cannot be empty.")

    # RETRIEVE - the TOP_K most similar chunks (lower distance = more similar)
    matches = vector_store.similarity_search_with_score(
        question, k=TOP_K
    )

    if not matches:
        return {
            "answer": "I could not find relevant information in the documents.",
            "sources": []
        }

    context_parts, sources = [], []

    for document, score in matches:
        source = document.metadata.get("source", "Unknown file")
        page = document.metadata.get("page")
        page_display = page + 1 if isinstance(page, int) else page

        context_parts.append(
            f"Source: {source}, page: {page_display}\n"
            f"{document.page_content}"
        )

        sources.append({
            "source": source,
            "page": page_display,
            "distance": float(score)
        })

    # AUGMENT + GENERATE
    prompt = PROMPT.format(
        context="\n\n---\n\n".join(context_parts),
        question=question
    )

    response = llm.invoke(prompt)

    return {
        "answer": response.content,
        "sources": sources
    }


if __name__ == "__main__":
    print("Knowledge AI Assistant is ready. Type 'exit' to stop.")

    while True:
        user_question = input("\nYou: ").strip()

        if user_question.lower() in {"exit", "quit"}:
            break

        try:
            result = ask_question(user_question)

            print("\nAssistant:", result["answer"])
            print("\nSources:")

            for s in result["sources"]:
                print(s)

        except Exception as exc:
            print(f"Error: {exc}")
