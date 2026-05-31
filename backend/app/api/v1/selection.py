"""Stock selection API endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from app.schemas.selection import (
    SelectionConfigDoc,
    SelectionResult,
    SelectionRunRequest,
)
from app.services.selection_service import SelectionService

router = APIRouter()
_svc = SelectionService()


@router.post("/run", response_model=SelectionResult)
async def run_selection(req: SelectionRunRequest) -> SelectionResult:
    """Run the full selection pipeline synchronously.

    Returns ranked top-N stocks with weights.
    """
    return await _svc.run_selection(req)


@router.get("/configs", response_model=list[SelectionConfigDoc])
async def list_configs() -> list[SelectionConfigDoc]:
    """List all persisted selection configurations."""
    return await _svc.list_configs()


@router.post("/configs", response_model=SelectionConfigDoc, status_code=201)
async def create_config(config_doc: SelectionConfigDoc) -> SelectionConfigDoc:
    """Create and persist a new selection configuration."""
    if not config_doc.config_id:
        config_doc = config_doc.model_copy(update={"config_id": str(uuid.uuid4())})
    return await _svc.create_config(config_doc)


@router.delete("/configs/{config_id}", status_code=204, response_class=Response)
async def delete_config(config_id: str) -> Response:
    """Delete a selection configuration by ID."""
    found = await _svc.delete_config(config_id)
    if not found:
        raise HTTPException(
            status_code=404,
            detail=f"Config {config_id!r} not found",
        )
    return Response(status_code=204)
