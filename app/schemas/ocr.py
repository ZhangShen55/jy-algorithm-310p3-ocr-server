from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class OCRRequest(BaseModel):
    key: List[str] = Field(..., examples=[["image"]])
    value: List[str] = Field(..., examples=[["/9j/4AAQSkZJRgABAQ..."]])


class OCRResponse(BaseModel):
    err_no: int
    err_msg: str
    value: List[str]


class HealthResponse(BaseModel):
    status: str
    instance: str
    device_id: int
