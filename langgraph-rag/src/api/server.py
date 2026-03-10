from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from agent.graph import get_graph, cleanup_mcp


@asynccontextmanager
async def lifespan(app: FastAPI):
    await get_graph()
    yield
    await cleanup_mcp()


app = FastAPI(title="Research Assistant Agent API", version="1.0", lifespan=lifespan)


@app.get("/ok")
def ok() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/invoke")
async def invoke(payload: Dict[str, Any]) -> JSONResponse:
    try:
        graph = await get_graph()
        user_input = payload.get("input", payload)
        result = await graph.ainvoke(user_input, config={"recursion_limit": 15})
        return JSONResponse(content={
            "answer": result.get("answer", ""),
            "recommended_papers": result.get("recommended_papers", []),
        })
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
