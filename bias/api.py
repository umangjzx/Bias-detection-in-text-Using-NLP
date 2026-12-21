"""FastAPI: POST /analyze, POST /rewrite, GET /health."""
from __future__ import annotations

import os

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .agent import RewriteAgent
from .service import get_model

app = FastAPI(title="Bias Detection API", version="2.0.0")
model = get_model()
agent = RewriteAgent(model)


class Req(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


@app.get("/health")
def health():
    return {"status": "ok", "llm": agent.llm.model if agent.llm else None}


@app.post("/analyze")
def analyze(req: Req):
    return model.score(req.text)


@app.post("/rewrite")
def rewrite(req: Req):
    return agent.rewrite(req.text)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("bias.api:app", host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
