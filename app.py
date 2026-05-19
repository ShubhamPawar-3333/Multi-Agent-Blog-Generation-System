"""
Quillflow API — FastAPI application with REST and SSE streaming endpoints.

Entry point for the blog generation pipeline. Creates LLMs per-request
using the user's API key (BYOK pattern) and shares a single PromptManager
instance across all requests.
"""

import os
import json
import time
import re
import uvicorn

from pydantic import BaseModel, field_validator
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from src.llms.groqllm import GroqLLM
from src.graphs.graph_builder import GraphBuilder
from src.prompts.manager import PromptManager
from src.utils.logger import get_logger

# ─── Application Initialization ──────────────────────────────────────

load_dotenv()
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")

# Prompt manager is shared across all requests (prompts are static config)
prompt_manager = PromptManager()

logger = get_logger("app")

# ─── Request Models ──────────────────────────────────────────────────

# Maximum topic length to prevent abuse and prompt injection
MAX_TOPIC_LENGTH = 200

class BlogRequest(BaseModel):
    topic: str
    language: str = ""
    api_key: str  # Required — user provides their Groq API Key

    @field_validator("topic")
    @classmethod
    def validate_topic(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Topic cannot be empty")
        if len(v) > MAX_TOPIC_LENGTH:
            raise ValueError(f"Topic must be under {MAX_TOPIC_LENGTH} characters")
        # Basic sanitization: remove control characters
        v = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", v)
        return v

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("API key cannot be empty")
        return v.strip()


# ─── FastAPI App ─────────────────────────────────────────────────────

app = FastAPI(
    title="Quillflow API",
    description="Multi-agent blog generation with quality assurance",
    version="1.0.0",
)

# CORS — allow frontend origins (adjust for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:3000",  # If frontend runs separately
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ─── Exception Handler ───────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """
    Catch-all error handler. Logs the full error server-side
    but returns a generic message to the client.
    """
    logger.error("Unhandled exception on %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Blog generation failed",
            "detail": "An internal error occurred. Please try again.",
        },
    )


# ─── Static Files & Health ───────────────────────────────────────────

@app.get("/")
async def serve_frontend():
    return FileResponse("static/index.html")


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


# Mount static files AFTER route definitions to avoid conflicts
app.mount("/static", StaticFiles(directory="static"), name="static")


# ─── API Endpoints ───────────────────────────────────────────────────

@app.post("/blogs")
async def create_blogs(request: BlogRequest):
    """Generate a complete blog from a topic (synchronous, returns full result)."""
    logger.info("Blog request received: topic='%s', language='%s'", request.topic, request.language)

    # Create LLMs with user's key
    groqllm = GroqLLM(api_key=request.api_key)
    fast_llm = groqllm.fast_llm()
    quality_llm = groqllm.quality_llm()

    # Build and execute graph
    graph_builder = GraphBuilder(fast_llm, quality_llm, prompt_manager)

    if request.language:
        graph = graph_builder.setup_graph(usecase="language")
        state = graph.invoke({
            "topic": request.topic,
            "current_language": request.language.lower(),
        })
    else:
        graph = graph_builder.setup_graph(usecase="topic")
        state = graph.invoke({"topic": request.topic})

    return {"data": state}


@app.post("/blogs/stream")
async def stream_blog(request: BlogRequest):
    """Generate a blog with real-time SSE streaming per pipeline node."""
    logger.info("Stream request: topic='%s', language='%s'", request.topic, request.language)

    def generate():
        try:
            groqllm = GroqLLM(api_key=request.api_key)
            fast_llm = groqllm.fast_llm()
            quality_llm = groqllm.quality_llm()

            graph_builder = GraphBuilder(fast_llm, quality_llm, prompt_manager)

            if request.language:
                graph = graph_builder.setup_graph(usecase="language")
                input_data = {"topic": request.topic, "current_language": request.language.lower()}
            else:
                graph = graph_builder.setup_graph(usecase="topic")
                input_data = {"topic": request.topic}

            # Stream node-by-node using LangGraph's stream()
            for event in graph.stream(input_data):
                node_name = list(event.keys())[0]
                node_output = event[node_name]

                sse_data = {
                    "node": node_name,
                    "timestamp": time.time(),
                }

                # Include blog data if available
                if "blog" in node_output:
                    blog = node_output["blog"]
                    sse_data["blog"] = {
                        "title": blog.title,
                        "meta_description": blog.meta_description,
                        "introduction": blog.introduction,
                        "sections": [{"heading": s.heading, "content": s.content} for s in blog.sections],
                        "key_takeaways": blog.key_takeaways,
                        "call_to_action": blog.call_to_action,
                    }

                # Include review data if available
                if "review_score" in node_output:
                    sse_data["review_score"] = node_output["review_score"]
                    sse_data["review_feedback"] = node_output["review_feedback"]
                    sse_data["review_count"] = node_output.get("review_count", 0)

                # Include translation if available
                if "translated_content" in node_output:
                    sse_data["translated_content"] = node_output["translated_content"]

                yield f"data: {json.dumps(sse_data)}\n\n"

            # Send completion event
            yield f"data: {json.dumps({'node': 'complete'})}\n\n"

        except Exception as e:
            # Send error event so frontend can display it
            logger.error("Stream generation failed: %s", e, exc_info=True)
            error_event = {
                "node": "error",
                "error": "Blog generation failed. Please check your API key and try again.",
            }
            yield f"data: {json.dumps(error_event)}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


# ─── Entry Point ─────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)