"""Factor validation API endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from app.schemas.validation import ValidationReport, ValidationRequest
from app.services.validation_service import ValidationService

router = APIRouter()
_svc = ValidationService()


@router.post("/run", status_code=202)
async def run_validation(req: ValidationRequest) -> dict[str, str]:
    """Submit a validation task asynchronously.

    Returns:
        {"task_id": "<uuid>"}
    """
    task_id = await _svc.submit_validation(req)
    return {"task_id": task_id}


@router.get("/", response_model=list[dict[str, Any]])
async def list_reports() -> list[dict[str, Any]]:
    """List recent validation report summaries."""
    return await _svc.list_reports()


@router.get("/{report_id}", response_model=ValidationReport)
async def get_report(report_id: str) -> ValidationReport:
    """Get a full validation report by ID."""
    report = await _svc.get_report(report_id)
    if report is None:
        raise HTTPException(
            status_code=404,
            detail=f"Validation report {report_id!r} not found",
        )
    return report
