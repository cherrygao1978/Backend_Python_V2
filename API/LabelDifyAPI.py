from __future__ import annotations

import hashlib
from typing import Any, Dict, List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.responses import Response
from fastapi.responses import StreamingResponse

from Common.config import load_config
from Business.DifyService import (
	IMAGE_COMPRESS_THRESHOLD_BYTES,
	build_dify_stream_with_uploaded_images,
	compress_image_bytes_if_needed,
	run_dify_blocking_with_uploaded_images,
)
from Business.PDFSplitService import pdf_split_service

app = FastAPI(title="LabelAgent Dify API", docs_url=None, redoc_url=None)


@app.post("/api/Dify/CompressImage")
async def compress_image(
	image: UploadFile = File(..., description="上传单张图片文件"),
) -> Response:
	content_type = (image.content_type or "").lower()
	if content_type and not content_type.startswith("image/"):
		raise HTTPException(status_code=415, detail="Only image files are supported")

	try:
		data = await image.read()
	finally:
		await image.close()

	if not data:
		raise HTTPException(status_code=400, detail="image is empty")

	compressed_data, output_name, output_type, is_compressed = compress_image_bytes_if_needed(
		data,
		filename=image.filename,
		content_type=image.content_type,
		threshold_bytes=IMAGE_COMPRESS_THRESHOLD_BYTES,
	)

	headers = {
		"Content-Disposition": f"attachment; filename={output_name}",
		"X-Image-Compressed": str(is_compressed).lower(),
		"X-Original-Size": str(len(data)),
		"X-Output-Size": str(len(compressed_data)),
	}
	return Response(content=compressed_data, media_type=output_type, headers=headers)


def _extract_dify_files(result: Dict[str, Any]) -> List[Any]:
	def _as_list(value: Any) -> List[Any]:
		return value if isinstance(value, list) else []

	files = _as_list(result.get("files"))
	if files:
		return pdf_split_service.enrich_dify_files_with_projection_crop(files)

	data = result.get("data")
	if isinstance(data, dict):
		# files = _as_list(data.get("files"))
		# if files:
		# 	return pdf_split_service.enrich_dify_files_with_projection_crop(files)

		outputs = data.get("outputs")
		if isinstance(outputs, dict):
			files = _as_list(outputs.get("files"))
			if files:
				return pdf_split_service.enrich_dify_files_with_projection_crop(files)

			files = _as_list(outputs.get("Outputs"))
			if files:
				return pdf_split_service.enrich_dify_files_with_projection_crop(files)

	# outputs = result.get("outputs")
	# if isinstance(outputs, dict):
	# 	files = _as_list(outputs.get("files"))
	# 	if files:
	# 		return pdf_split_service.enrich_dify_files_with_projection_crop(files)

	# 	files = _as_list(outputs.get("Outputs"))
	# 	if files:
	# 		return pdf_split_service.enrich_dify_files_with_projection_crop(files)

	return []


def _extract_dify_message(result: Dict[str, Any]) -> str:
	def _as_text(value: Any) -> str:
		return str(value).strip() if value is not None else ""

	message = _as_text(result.get("Message") or result.get("message"))
	if message:
		return message

	data = result.get("data")
	if isinstance(data, dict):
		message = _as_text(data.get("Message") or data.get("message"))
		if message:
			return message

		outputs = data.get("outputs")
		if isinstance(outputs, dict):
			message = _as_text(outputs.get("Message") or outputs.get("message"))
			if message:
				return message

	outputs = result.get("outputs")
	if isinstance(outputs, dict):
		message = _as_text(outputs.get("Message") or outputs.get("message"))
		if message:
			return message

	return ""


async def _build_upload_debug_info(upload: UploadFile) -> Dict[str, Any]:
	data = await upload.read()
	await upload.seek(0)

	header = data[:16]
	header_hex = header.hex()
	header_ascii = "".join(chr(b) if 32 <= b <= 126 else "." for b in header)
	content_type = (upload.content_type or "").lower()

	is_image_signature = _looks_like_image_signature(header)

	return {
		"filename": upload.filename or "",
		"content_type": upload.content_type or "",
		"declared_image_content_type": content_type.startswith("image/"),
		"size_bytes": len(data),
		"sha256": hashlib.sha256(data).hexdigest() if data else "",
		"header_hex_16": header_hex,
		"header_ascii_16": header_ascii,
		"looks_like_image_by_header": is_image_signature,
	}


def _looks_like_image_signature(header: bytes) -> bool:
	return (
		header.startswith(b"\x89PNG\r\n\x1a\n")
		or header.startswith(b"\xff\xd8\xff")
		or header.startswith(b"GIF87a")
		or header.startswith(b"GIF89a")
		or header.startswith(b"RIFF")
		or header.startswith(b"BM")
	)


async def _peek_upload_header(upload: UploadFile, max_bytes: int = 16) -> bytes:
	header = await upload.read(max_bytes)
	await upload.seek(0)
	return header


def _bool_from_config(value: Any, default: bool = False) -> bool:
	if isinstance(value, bool):
		return value
	if value is None:
		return default
	text = str(value).strip().lower()
	if text in ("1", "true", "yes", "on"):
		return True
	if text in ("0", "false", "no", "off", ""):
		return False
	return default


def _is_remove_line_debug_enabled() -> bool:
	cfg = load_config()
	return _bool_from_config(cfg.get("DIFY_REMOVE_LINE_DEBUG"), default=False)


@app.post("/api/Dify/ParsingDrawingInfo")
async def parsing_drawing_info(
	message: str = Form(...),
	image_list: List[UploadFile] = File(..., description="上传图片文件，可多选"),
	include_thoughts: bool = Form(True),
	length: float = Form(...),
	width: float = Form(...)

) -> StreamingResponse:
	if not image_list:
		raise HTTPException(status_code=400, detail="Missing image input: provide image_list")

	def _build_inputs(dify_files: List[Dict[str, str]]) -> Dict[str, Any]:
		prototype_file = dify_files[0]
		drawing_file_list = dify_files[1:] if len(dify_files) > 1 else []
		return {
			"UserPrompt": message,
			"include_thoughts": include_thoughts,
			"Prototype": prototype_file,
			"Drawing_array": drawing_file_list,
			"length": length,
			"width": width,
		}

	stream = await build_dify_stream_with_uploaded_images(
		image_list,
		build_inputs=_build_inputs,
		api_key_config_key="DIFY_API_KEY_ParsingDrawingInfo",
		include_files=True,
	)
	return StreamingResponse(
		stream,
		media_type="text/event-stream",
		headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
	)


@app.post("/api/Dify/RemoveLine")
async def remove_line(
	image: UploadFile = File(..., description="上传原图"),
) -> JSONResponse:
	if not image:
		raise HTTPException(status_code=400, detail="Missing image input: provide image")
	debug = _is_remove_line_debug_enabled()

	content_type = (image.content_type or "").lower()
	header = await _peek_upload_header(image)
	is_image_content_type = content_type.startswith("image/")
	is_image_signature = _looks_like_image_signature(header)
	if (not is_image_content_type) or (not is_image_signature):
		detail: Any = "Invalid image upload: non-image payload detected (content_type or file signature mismatch)"
		if debug:
			detail = {
				"Message": detail,
				"Debug": await _build_upload_debug_info(image),
			}
		raise HTTPException(status_code=400, detail=detail)

	debug_info: Dict[str, Any] | None = None
	if debug:
		debug_info = await _build_upload_debug_info(image)
		if debug_info.get("size_bytes", 0) <= 0:
			raise HTTPException(status_code=400, detail={"Message": "image is empty", "Debug": debug_info})

	def _build_inputs(dify_files: List[Dict[str, str]]) -> Dict[str, Any]:
		return {
			"Prototype": dify_files[0],
		}

	try:
		result = await run_dify_blocking_with_uploaded_images(
			[image],
			build_inputs=_build_inputs,
			api_key_config_key="DIFY_API_KEY_RemoveLine",
			include_files=True,
		)
	except HTTPException as e:
		if debug:
			raise HTTPException(
				status_code=e.status_code,
				detail={
					"Message": e.detail,
					"Debug": debug_info,
				},
			) from e
		raise

	files =  _extract_dify_files(result)
	message = _extract_dify_message(result)
	if not files and not message:
		detail: Any = f"Unexpected Dify response: {result}"
		if debug:
			detail = {
				"Message": detail,
				"Debug": debug_info,
				"DifyRawResult": result,
			}
		raise HTTPException(status_code=502, detail=detail)

	content: Dict[str, Any] = {"files": files, "Message": message}
	if debug:
		content["Debug"] = debug_info
	return JSONResponse(content=content)
