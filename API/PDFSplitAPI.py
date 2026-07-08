from __future__ import annotations

import json

from fastapi import FastAPI, APIRouter, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import ValidationError

from Business.PDFSplitService import PDFSplitError, pdf_split_service
from Model.pdf_split_models import CropRequest, RedetectRequest, Region


app = FastAPI(title="智能图纸截图 API", docs_url=None, redoc_url=None)
router = APIRouter(prefix="/api/PDFSplit", tags=["PDFSplit"])


@router.get("/health")
async def health():
	return {"ok": True, "service": "smart-drawing-crop-api"}


@router.post("/upload-pdf")
async def upload_pdf(
	file: UploadFile = File(...),
	dpi: int = Form(300),
	scale: int = Form(4),
	min_content_ratio: float = Form(0.003),
	padding: int = Form(3),
	max_regions: int = Form(5),
):
	result = await pdf_split_service.upload_pdf(file, dpi, scale, min_content_ratio, padding, max_regions)
	return {"ok": True, **result}


@router.get("/tasks/{task_id}")
async def get_task(task_id: str):
	return {"ok": True, **pdf_split_service.get_task(task_id)}


@router.get("/tasks/{task_id}/pages/{page}/image")
async def get_page_image(task_id: str, page: int):
	return FileResponse(pdf_split_service.page_image_path(task_id, page), media_type="image/png")


@router.post("/tasks/{task_id}/pages/{page}/redetect")
async def redetect_page(task_id: str, page: int, request: RedetectRequest):
	result = pdf_split_service.redetect_page(task_id, page, request)
	return {"ok": True, **result}


@router.post("/crop")
async def crop_pages(request: CropRequest):
	result = pdf_split_service.crop_pages(request)
	return {"ok": True, **result}


def parse_region_form(region: str) -> Region:
	try:
		payload = json.loads(region)
	except json.JSONDecodeError as exc:
		raise PDFSplitError(422, f"region 格式错误，需为 JSON: {exc.msg}") from exc

	try:
		return Region.model_validate(payload)
	except ValidationError as exc:
		raise PDFSplitError(422, f"region 参数不合法: {exc}") from exc


@router.post("/crop_SinglePicture")
async def crop_single_picture(
	file: UploadFile = File(...),
	region: str = Form(...),
):
	region_data = parse_region_form(region)
	image_bytes = await pdf_split_service.crop_single_picture(file, region_data)

	return Response(content=image_bytes, media_type="image/png")


@router.post("/projection-cut-image")
async def projection_cut_image(
	file: UploadFile = File(...),
	binary_thresh: int = Form(150),
	min_pixel: int = Form(5),
):
	image_bytes = await pdf_split_service.projection_cut_picture(file, binary_thresh=binary_thresh, min_pixel=min_pixel)
	return Response(content=image_bytes, media_type="image/png")


@router.get("/tasks/{task_id}/crops/page_{page}/{filename}")
async def get_crop(task_id: str, page: int, filename: str):
	path = pdf_split_service.get_crop(task_id, page, filename)
	return FileResponse(path, media_type="image/png", filename=filename)
app.include_router(router)