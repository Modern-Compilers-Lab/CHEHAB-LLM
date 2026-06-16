from typing import Any

import httpx
from fastapi import APIRouter, HTTPException

from ..config import MCP_SERVER_URL

router = APIRouter(prefix="/api/mcp", tags=["mcp"])


@router.post("")
async def mcp_proxy(body: dict[str, Any]) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=600.0) as client:
            r = await client.post(MCP_SERVER_URL, json=body)
            r.raise_for_status()
            return r.json()
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"MCP upstream error: {e}")
