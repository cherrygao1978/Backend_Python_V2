from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class Region(BaseModel):
	x1: int = Field(..., ge=0)
	y1: int = Field(..., ge=0)
	x2: int = Field(..., ge=0)
	y2: int = Field(..., ge=0)


class PageCropRequest(BaseModel):
	page: int = Field(..., ge=1)
	regions: List[Region] = Field(default_factory=list)


class CropRequest(BaseModel):
	task_id: str
	pages: List[PageCropRequest]


class RedetectRequest(BaseModel):
	scale: int = Field(4, ge=1, le=12)
	min_content_ratio: float = Field(0.003, gt=0, le=0.2)
	padding: int = Field(3, ge=0, le=200)
	max_regions: int = Field(5, ge=1, le=100)