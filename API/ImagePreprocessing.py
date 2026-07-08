from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

app = FastAPI(title="Image Preprocessing API", docs_url=None, redoc_url=None)


def _remove_lines_with_opening(image: np.ndarray) -> np.ndarray:
	"""Remove thin leader lines with a morphology-opening pipeline."""
	gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

	# Match the user-requested approach: small-structure opening on grayscale.
	kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
	opening = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)

	# Keep output as 3 channels for downstream compatibility.
	result = cv2.cvtColor(opening, cv2.COLOR_GRAY2BGR)
	return result


@app.post("/api/ImagePreprocessing/RemoveLeaderLines")
async def remove_leader_lines(
	image_file: UploadFile = File(..., description="上传待去引线图片"),
) -> StreamingResponse:
	"""Remove leader lines from an uploaded image using OpenCV."""
	content = await image_file.read()
	if not content:
		raise HTTPException(status_code=400, detail="image_file is empty")

	image_np = np.frombuffer(content, dtype=np.uint8)
	image = cv2.imdecode(image_np, cv2.IMREAD_COLOR)
	if image is None:
		raise HTTPException(status_code=400, detail="Invalid image format")

	cleaned = _remove_lines_with_opening(image)

	success, encoded = cv2.imencode(".jpg", cleaned)
	if not success:
		raise HTTPException(status_code=500, detail="Failed to encode output image")

	output_name = f"cleaned_{(image_file.filename or 'image').rsplit('.', 1)[0]}.jpg"
	return StreamingResponse(
		BytesIO(encoded.tobytes()),
		media_type="image/jpeg",
		headers={"Content-Disposition": f"attachment; filename={output_name}"},
	)
