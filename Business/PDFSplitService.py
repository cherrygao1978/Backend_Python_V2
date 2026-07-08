from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import fitz
import numpy as np
import requests
from fastapi import UploadFile
from PIL import Image

from Common.config import load_config
from Model.pdf_split_models import CropRequest, RedetectRequest, Region


class PDFSplitError(Exception):
	def __init__(self, status_code: int, detail: str):
		super().__init__(detail)
		self.status_code = status_code
		self.detail = detail


class AutoDetector:
	"""基于图像处理的图纸内容区域自动检测器。"""

	ANALYSIS_MAX_DIM = 2200
	MAX_INITIAL_REGIONS = 5

	@staticmethod
	def detect(img, scale=4, min_content_ratio=0.003, padding=3, max_regions=None):
		h, w = img.shape[:2]
		if max_regions is None:
			max_regions = AutoDetector.MAX_INITIAL_REGIONS

		analysis_scale = min(1.0, AutoDetector.ANALYSIS_MAX_DIM / max(h, w))

		if analysis_scale < 1.0:
			analysis_img = cv2.resize(
				img,
				(max(1, int(w * analysis_scale)), max(1, int(h * analysis_scale))),
				interpolation=cv2.INTER_AREA,
			)
		else:
			analysis_img = img.copy()

		ah, aw = analysis_img.shape[:2]
		if len(analysis_img.shape) == 3:
			gray = cv2.cvtColor(analysis_img, cv2.COLOR_BGR2GRAY)
		else:
			gray = analysis_img

		gray = cv2.GaussianBlur(gray, (5, 5), 0)
		_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

		base_mask = AutoDetector._remove_border_components(binary)
		if cv2.countNonZero(base_mask) == 0:
			base_mask = binary

		content_mask = AutoDetector._remove_long_lines(base_mask)
		if cv2.countNonZero(content_mask) < max(1, int(cv2.countNonZero(base_mask) * 0.15)):
			content_mask = base_mask

		close_size = max(9, int(round(max(aw, ah) * 0.012)))
		close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_size, close_size))
		merged = cv2.morphologyEx(content_mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)

		contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

		min_area = int(aw * ah * min_content_ratio)
		regions = []

		for cnt in contours:
			x, y, bw, bh = cv2.boundingRect(cnt)
			box_area = bw * bh
			if box_area < min_area:
				continue

			if bw < max(20, int(aw * 0.02)) or bh < max(20, int(ah * 0.02)):
				continue
			if bw / bh > 15 or bh / bw > 15:
				continue
			if bw > aw * 0.97 and bh > ah * 0.97:
				continue

			fill_ratio = cv2.countNonZero(content_mask[y:y + bh, x:x + bw]) / float(box_area)
			if fill_ratio < 0.02:
				continue

			x1 = max(0, int(x / analysis_scale) - padding)
			y1 = max(0, int(y / analysis_scale) - padding)
			x2 = min(w, int((x + bw) / analysis_scale) + padding)
			y2 = min(h, int((y + bh) / analysis_scale) + padding)

			regions.append((x1, y1, x2, y2))

		regions = AutoDetector._merge_regions(regions, overlap_thresh=0.2)
		regions = AutoDetector._remove_contained_regions(regions)
		regions = AutoDetector._limit_region_count(regions, max_regions)
		regions.sort(key=lambda r: (r[1], r[0]))

		return regions

	@staticmethod
	def _remove_border_components(binary):
		h, w = binary.shape[:2]
		margin = max(1, int(round(min(h, w) * 0.002)))
		min_area = max(12, int(h * w * 0.000002))

		num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
		filtered = np.zeros_like(binary)

		for i in range(1, num_labels):
			x, y, bw, bh, area = stats[i]
			if area < min_area:
				continue

			touches = [
				x <= margin,
				y <= margin,
				x + bw >= w - margin,
				y + bh >= h - margin,
			]
			touch_count = sum(touches)
			too_large = bw >= w * 0.97 and bh >= h * 0.97
			long_border_component = touch_count >= 2 or (touch_count >= 1 and (bw >= w * 0.92 or bh >= h * 0.92))
			if too_large or long_border_component:
				continue

			filtered[labels == i] = 255

		return filtered

	@staticmethod
	def _remove_long_lines(binary):
		h, w = binary.shape[:2]
		horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, w // 18), 1))
		vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, h // 18)))

		horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
		vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
		long_lines = cv2.bitwise_or(horizontal, vertical)
		return cv2.subtract(binary, long_lines)

	@staticmethod
	def _merge_regions(regions, overlap_thresh=0.2):
		if not regions:
			return regions

		merged = []
		used = [False] * len(regions)

		for i in range(len(regions)):
			if used[i]:
				continue

			x1, y1, x2, y2 = regions[i]
			used[i] = True

			changed = True
			while changed:
				changed = False
				for j in range(len(regions)):
					if used[j]:
						continue

					ax1, ay1, ax2, ay2 = x1, y1, x2, y2
					bx1, by1, bx2, by2 = regions[j]

					inter_x1 = max(ax1, bx1)
					inter_y1 = max(ay1, by1)
					inter_x2 = min(ax2, bx2)
					inter_y2 = min(ay2, by2)

					if inter_x2 > inter_x1 and inter_y2 > inter_y1:
						inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
						area_a = (ax2 - ax1) * (ay2 - ay1)
						area_b = (bx2 - bx1) * (by2 - by1)
						min_area = min(area_a, area_b)

						if min_area > 0 and inter_area / min_area > overlap_thresh:
							x1 = min(ax1, bx1)
							y1 = min(ay1, by1)
							x2 = max(ax2, bx2)
							y2 = max(ay2, by2)
							used[j] = True
							changed = True

			merged.append((x1, y1, x2, y2))

		return merged

	@staticmethod
	def _remove_contained_regions(regions, contain_thresh=0.9):
		filtered = []

		for i, region in enumerate(regions):
			x1, y1, x2, y2 = region
			area = max(1, (x2 - x1) * (y2 - y1))
			contained = False

			for j, other in enumerate(regions):
				if i == j:
					continue

				ox1, oy1, ox2, oy2 = other
				inter_x1 = max(x1, ox1)
				inter_y1 = max(y1, oy1)
				inter_x2 = min(x2, ox2)
				inter_y2 = min(y2, oy2)

				if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
					continue

				inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
				other_area = max(1, (ox2 - ox1) * (oy2 - oy1))
				if inter_area / area >= contain_thresh and other_area >= area:
					contained = True
					break

			if not contained:
				filtered.append(region)

		return filtered

	@staticmethod
	def _limit_region_count(regions, max_regions):
		if max_regions is None or max_regions <= 0 or len(regions) <= max_regions:
			return regions

		limited = list(regions)
		areas = [max(1, (x2 - x1) * (y2 - y1)) for x1, y1, x2, y2 in limited]
		largest_area = max(areas)

		strong_regions = []
		weak_regions = []
		for region, area in zip(limited, areas):
			if area >= largest_area * 0.08:
				strong_regions.append(region)
			else:
				weak_regions.append(region)

		limited = strong_regions if len(strong_regions) >= max_regions else strong_regions + weak_regions

		while len(limited) > max_regions:
			merge_i, merge_j = AutoDetector._find_best_merge_pair(limited)
			if merge_i < 0 or merge_j < 0:
				limited = sorted(
					limited,
					key=lambda r: (r[2] - r[0]) * (r[3] - r[1]),
					reverse=True,
				)[:max_regions]
				break

			merged_region = AutoDetector._union_regions(limited[merge_i], limited[merge_j])
			next_regions = []
			for idx, region in enumerate(limited):
				if idx not in (merge_i, merge_j):
					next_regions.append(region)
			next_regions.append(merged_region)
			limited = AutoDetector._remove_contained_regions(next_regions)

		return limited

	@staticmethod
	def _find_best_merge_pair(regions):
		best_pair = (-1, -1)
		best_score = float("inf")

		for i in range(len(regions)):
			for j in range(i + 1, len(regions)):
				score = AutoDetector._merge_score(regions[i], regions[j])
				if score < best_score:
					best_score = score
					best_pair = (i, j)

		return best_pair

	@staticmethod
	def _merge_score(region_a, region_b):
		ax1, ay1, ax2, ay2 = region_a
		bx1, by1, bx2, by2 = region_b

		gap_x = max(0, max(ax1, bx1) - min(ax2, bx2))
		gap_y = max(0, max(ay1, by1) - min(ay2, by2))
		distance = (gap_x ** 2 + gap_y ** 2) ** 0.5

		area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
		area_b = max(1, (bx2 - bx1) * (by2 - by1))
		merged = AutoDetector._union_regions(region_a, region_b)
		merged_area = max(1, (merged[2] - merged[0]) * (merged[3] - merged[1]))
		inflation = merged_area / float(area_a + area_b)

		span = max(
			abs(((ax1 + ax2) / 2.0) - ((bx1 + bx2) / 2.0)),
			abs(((ay1 + ay2) / 2.0) - ((by1 + by2) / 2.0)),
			1.0,
		)

		return distance / span + (inflation - 1.0) * 0.8

	@staticmethod
	def _union_regions(region_a, region_b):
		return (
			min(region_a[0], region_b[0]),
			min(region_a[1], region_b[1]),
			max(region_a[2], region_b[2]),
			max(region_a[3], region_b[3]),
		)


class PDFSplitService:
	TASK_ID_PATTERN = re.compile(r"^[a-f0-9]{12}$")
	APP_DIR = Path(__file__).resolve().parent.parent
	STATIC_DIR = APP_DIR / "static"
	STORAGE_DIR = APP_DIR / "storage"
	TASKS_DIR = STORAGE_DIR / "tasks"
	DEFAULT_CROP_MAX_SIDE = 900
	CROP_OUTPUT_BIT_DEPTH = 32
	CROP_OUTPUT_DPI = 120
	MAX_DPI = 900
	MIN_DPI = 72
	MAX_PAGES = int(os.getenv("DRAWING_API_MAX_PAGES", "50"))
	MAX_UPLOAD_MB = int(os.getenv("DRAWING_API_MAX_UPLOAD_MB", "200"))
	REMOTE_IMAGE_TIMEOUT = 15

	def __init__(self) -> None:
		cfg = load_config()
		crop_max_side = cfg.get("PDF_CROP_MAX_SIDE")
		try:
			self.crop_max_side = max(1, int(crop_max_side))
		except (TypeError, ValueError):
			self.crop_max_side = self.DEFAULT_CROP_MAX_SIDE

		for directory in (self.STATIC_DIR, self.TASKS_DIR):
			directory.mkdir(parents=True, exist_ok=True)

	@staticmethod
	def clean_filename(filename: Optional[str]) -> str:
		name = Path(filename or "source.pdf").name.strip() or "source.pdf"
		return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)

	def validate_pdf_upload(self, file: UploadFile) -> None:
		filename = file.filename or ""
		content_type = (file.content_type or "").lower()
		if not filename.lower().endswith(".pdf") and content_type not in {"application/pdf", "application/x-pdf"}:
			raise PDFSplitError(415, "仅支持 PDF 文件")

	def task_dir(self, task_id: str) -> Path:
		if not self.TASK_ID_PATTERN.match(task_id):
			raise PDFSplitError(400, "task_id 格式不正确")
		path = self.TASKS_DIR / task_id
		if not path.exists():
			raise PDFSplitError(404, "任务不存在或已被清理")
		return path

	def page_image_path(self, task_id: str, page: int) -> Path:
		path = self.task_dir(task_id) / "pages" / f"page_{page}.png"
		if not path.exists():
			raise PDFSplitError(404, f"第 {page} 页图片不存在")
		return path

	@staticmethod
	def read_image(path: Path):
		img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
		if img is None:
			raise PDFSplitError(422, f"无法读取图片: {path.name}")
		return img

	@staticmethod
	def write_image(path: Path, img, dpi: Optional[Tuple[int, int]] = None) -> None:
		path.parent.mkdir(parents=True, exist_ok=True)
		if dpi is not None:
			if len(img.shape) == 2:
				pil_img = Image.fromarray(img)
			elif img.shape[2] == 4:
				pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA))
			else:
				pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
			pil_img.save(path, dpi=dpi)
			return

		success, encoded = cv2.imencode(path.suffix, img)
		if not success:
			raise PDFSplitError(500, f"图片编码失败: {path.name}")
		encoded.tofile(str(path))

	def resize_if_needed(self, img):
		h, w = img.shape[:2]
		longest_side = max(h, w)
		if longest_side <= self.crop_max_side:
			return img

		scale = self.crop_max_side / float(longest_side)
		new_w = max(1, int(round(w * scale)))
		new_h = max(1, int(round(h * scale)))
		return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

	@staticmethod
	def to_32bit_image(img):
		if len(img.shape) == 2:
			return cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
		if img.shape[2] == 4:
			return img
		return cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)

	@staticmethod
	def _projection_cut_image(image: np.ndarray, binary_thresh: int = 120, min_pixel: int = 15) -> tuple[np.ndarray | None, Dict[str, int] | None]:
		if image is None or image.size == 0:
			return None, None

		if len(image.shape) == 2:
			gray = image
		elif image.shape[2] == 4:
			gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
		else:
			gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
		gray = cv2.GaussianBlur(gray, (3, 3), 0)
		_, binary = cv2.threshold(gray, binary_thresh, 255, cv2.THRESH_BINARY)

		h, w = binary.shape[:2]
		vert_sum = np.sum(binary, axis=0)
		col_idx = np.where(vert_sum < (255 * h - min_pixel * 255))[0]
		if len(col_idx) == 0:
			return None, None
		left = int(col_idx[0])
		right = int(col_idx[-1])

		hori_sum = np.sum(binary, axis=1)
		row_idx = np.where(hori_sum < (255 * w - min_pixel * 255))[0]
		if len(row_idx) == 0:
			return None, None
		top = int(row_idx[0])
		bottom = int(row_idx[-1])

		if right <= left or bottom <= top:
			return None, None

		crop_img = image[top:bottom, left:right]
		if crop_img is None or crop_img.size == 0:
			return None, None

		bbox = {
			"left": left,
			"right": right,
			"top": top,
			"bottom": bottom,
			"width": int(right - left),
			"height": int(bottom - top),
		}
		return crop_img, bbox

	def _download_image_by_url(self, url: str) -> Tuple[np.ndarray | None, str | None]:
		def _decode_response_image(response: requests.Response) -> Tuple[np.ndarray | None, str | None]:
			if not response.content:
				return None, "远程图片内容为空"
			buf = np.frombuffer(response.content, dtype=np.uint8)
			img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
			if img is None:
				return None, "远程内容不是有效图片或格式不支持"
			return img, None

		try:
			response = requests.get(url, timeout=self.REMOTE_IMAGE_TIMEOUT)
			response.raise_for_status()
			return _decode_response_image(response)
		except requests.exceptions.ProxyError as proxy_exc:
			try:
				with requests.Session() as session:
					session.trust_env = False
					response = session.get(url, timeout=self.REMOTE_IMAGE_TIMEOUT)
					response.raise_for_status()
					return _decode_response_image(response)
			except requests.RequestException as direct_exc:
				proxy_reason = str(proxy_exc).strip() or proxy_exc.__class__.__name__
				direct_reason = str(direct_exc).strip() or direct_exc.__class__.__name__
				return None, f"下载远程图片失败: 代理请求失败({proxy_reason}); 直连重试失败({direct_reason})"
		except requests.RequestException as exc:
			reason = str(exc).strip() or exc.__class__.__name__
			return None, f"下载远程图片失败: {reason}"

	def enrich_dify_files_with_projection_crop(self, files: List[Any]) -> List[Any]:
		enriched: List[Any] = []
		for item in files:
			if not isinstance(item, dict):
				enriched.append(item)
				continue

			file_item = dict(item)
			url = str(file_item.get("url") or "").strip()
			if not url:
				enriched.append(file_item)
				continue

			img, download_error = self._download_image_by_url(url)
			if img is None:
				if download_error:
					file_item["crop_error"] = download_error
				enriched.append(file_item)
				continue

			crop_img, bbox = self._projection_cut_image(img)
			if crop_img is None or bbox is None:
				enriched.append(file_item)
				continue

			success, encoded = cv2.imencode(".png", crop_img)
			if not success:
				enriched.append(file_item)
				continue

			file_item["crop_bbox"] = bbox
			file_item["crop_image"] = "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")
			enriched.append(file_item)

		return enriched

	def metadata_path(self, task_id: str) -> Path:
		return self.task_dir(task_id) / "metadata.json"

	def load_metadata(self, task_id: str) -> dict:
		path = self.metadata_path(task_id)
		if not path.exists():
			raise PDFSplitError(404, "任务元数据不存在")
		return json.loads(path.read_text(encoding="utf-8"))

	def save_metadata(self, task_id: str, data: dict) -> None:
		(task_dir := self.TASKS_DIR / task_id).mkdir(parents=True, exist_ok=True)
		(task_dir / "metadata.json").write_text(
			json.dumps(data, ensure_ascii=False, indent=2),
			encoding="utf-8",
		)

	@staticmethod
	def region_to_dict(region, index: int) -> dict:
		x1, y1, x2, y2 = [int(value) for value in region]
		return {"id": index, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "width": x2 - x1, "height": y2 - y1}

	def detect_page(self, path: Path, scale: int, min_content_ratio: float, padding: int, max_regions: int) -> tuple[list[dict], int, int]:
		img = self.read_image(path)
		h, w = img.shape[:2]
		raw_regions = AutoDetector.detect(
			img,
			scale=scale,
			min_content_ratio=min_content_ratio,
			padding=padding,
			max_regions=max_regions,
		)
		return [self.region_to_dict(region, index + 1) for index, region in enumerate(raw_regions)], w, h

	def clamp_region(self, region: Region, width: int, height: int) -> Tuple[int, int, int, int]:
		x1 = max(0, min(int(region.x1), width))
		y1 = max(0, min(int(region.y1), height))
		x2 = max(0, min(int(region.x2), width))
		y2 = max(0, min(int(region.y2), height))
		if x2 - x1 < 2 or y2 - y1 < 2:
			raise PDFSplitError(422, "存在过小或越界的截图框")
		return x1, y1, x2, y2

	def build_crop_image(self, img: np.ndarray, region: Region) -> Tuple[np.ndarray, dict]:
		height, width = img.shape[:2]
		x1, y1, x2, y2 = self.clamp_region(region, width, height)
		crop = img[y1:y2, x1:x2]
		crop = self.resize_if_needed(crop)
		if self.CROP_OUTPUT_BIT_DEPTH == 32:
			crop = self.to_32bit_image(crop)
		region_data = {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "width": x2 - x1, "height": y2 - y1}
		return crop, region_data

	@staticmethod
	def encode_png_bytes(img: np.ndarray, dpi: Optional[Tuple[int, int]] = None) -> bytes:
		if dpi is None:
			success, encoded = cv2.imencode(".png", img)
			if not success:
				raise PDFSplitError(500, "图片编码失败")
			return encoded.tobytes()

		buffer = io.BytesIO()
		if len(img.shape) == 2:
			pil_img = Image.fromarray(img)
		elif img.shape[2] == 4:
			pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA))
		else:
			pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
		pil_img.save(buffer, format="PNG", dpi=dpi)
		return buffer.getvalue()

	async def crop_single_picture(self, file: UploadFile, region: Region) -> bytes:
		content_type = (file.content_type or "").lower()
		if content_type and not content_type.startswith("image/"):
			raise PDFSplitError(415, "仅支持图片文件")

		try:
			raw = await file.read()
			if not raw:
				raise PDFSplitError(400, "上传文件为空")

			img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
			if img is None:
				raise PDFSplitError(422, "无法解析上传图片")

			crop, _ = self.build_crop_image(img, region)
			cut_crop, _ = self._projection_cut_image(crop, binary_thresh=150, min_pixel=5)
			if cut_crop is None:
				raise PDFSplitError(422, "未检测到有效内容区域")
			return self.encode_png_bytes(cut_crop, dpi=(self.CROP_OUTPUT_DPI, self.CROP_OUTPUT_DPI))
		finally:
			await file.close()

	async def projection_cut_picture(self, file: UploadFile, binary_thresh: int = 150, min_pixel: int = 5) -> bytes:
		content_type = (file.content_type or "").lower()
		if content_type and not content_type.startswith("image/"):
			raise PDFSplitError(415, "仅支持图片文件")
		if binary_thresh < 0 or binary_thresh > 255:
			raise PDFSplitError(422, "binary_thresh 必须在 0-255 之间")
		if min_pixel < 1 or min_pixel > 2000:
			raise PDFSplitError(422, "min_pixel 必须在 1-2000 之间")

		try:
			raw = await file.read()
			if not raw:
				raise PDFSplitError(400, "上传文件为空")

			img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
			if img is None:
				raise PDFSplitError(422, "无法解析上传图片")

			crop_img, bbox = self._projection_cut_image(img, binary_thresh=binary_thresh, min_pixel=min_pixel)
			if crop_img is None or bbox is None:
				raise PDFSplitError(422, "未检测到有效内容区域")

			return self.encode_png_bytes(crop_img)
		finally:
			await file.close()

	async def upload_pdf(
		self,
		file: UploadFile,
		dpi: int,
		scale: int,
		min_content_ratio: float,
		padding: int,
		max_regions: int,
	) -> dict:
		self.validate_pdf_upload(file)
		if dpi < self.MIN_DPI or dpi > self.MAX_DPI:
			raise PDFSplitError(422, f"dpi 必须在 {self.MIN_DPI}-{self.MAX_DPI} 之间")
		if scale < 1 or scale > 12:
			raise PDFSplitError(422, "scale 必须在 1-12 之间")
		if max_regions < 1 or max_regions > 100:
			raise PDFSplitError(422, "max_regions 必须在 1-100 之间")
		if padding < 0 or padding > 200:
			raise PDFSplitError(422, "padding 必须在 0-200 之间")
		if min_content_ratio <= 0 or min_content_ratio > 0.2:
			raise PDFSplitError(422, "min_content_ratio 必须在 0-0.2 之间")

		task_id = uuid.uuid4().hex[:12]
		current_task_dir = self.TASKS_DIR / task_id
		pages_dir = current_task_dir / "pages"
		current_task_dir.mkdir(parents=True, exist_ok=True)
		pages_dir.mkdir(parents=True, exist_ok=True)

		source_name = self.clean_filename(file.filename)
		source_path = current_task_dir / source_name

		try:
			file.file.seek(0, os.SEEK_END)
			upload_size = file.file.tell()
			file.file.seek(0)
		except Exception:
			upload_size = 0

		if upload_size and upload_size > self.MAX_UPLOAD_MB * 1024 * 1024:
			shutil.rmtree(current_task_dir, ignore_errors=True)
			raise PDFSplitError(413, f"PDF 过大，当前限制为 {self.MAX_UPLOAD_MB}MB")

		try:
			with source_path.open("wb") as buffer:
				shutil.copyfileobj(file.file, buffer)

			if source_path.stat().st_size == 0:
				raise PDFSplitError(400, "上传文件为空")
			if source_path.stat().st_size > self.MAX_UPLOAD_MB * 1024 * 1024:
				raise PDFSplitError(413, f"PDF 过大，当前限制为 {self.MAX_UPLOAD_MB}MB")
			with source_path.open("rb") as pdf_file:
				if pdf_file.read(5) != b"%PDF-":
					raise PDFSplitError(415, "文件内容不是有效 PDF")

			doc = fitz.open(source_path)
			if doc.needs_pass:
				raise PDFSplitError(422, "暂不支持加密 PDF")
			if doc.page_count == 0:
				raise PDFSplitError(422, "PDF 没有可处理页面")
			if doc.page_count > self.MAX_PAGES:
				raise PDFSplitError(422, f"PDF 页数过多，当前限制为 {self.MAX_PAGES} 页")

			zoom = dpi / 72
			mat = fitz.Matrix(zoom, zoom)
			pages = []

			for page_index, page in enumerate(doc, start=1):
				pix = page.get_pixmap(matrix=mat, alpha=False)
				image_path = pages_dir / f"page_{page_index}.png"
				pix.save(image_path)
				regions, width, height = self.detect_page(image_path, scale, min_content_ratio, padding, max_regions)
				pages.append(
					{
						"page": page_index,
						"width": width,
						"height": height,
						"image_url": f"/api/PDFSplit/tasks/{task_id}/pages/{page_index}/image",
						"regions": regions,
					}
				)

			doc.close()

			metadata = {
				"task_id": task_id,
				"source_name": source_name,
				"dpi": dpi,
				"page_count": len(pages),
				"pages": pages,
			}
			self.save_metadata(task_id, metadata)
			return {"task_id": task_id, "pages": pages}
		except PDFSplitError:
			shutil.rmtree(current_task_dir, ignore_errors=True)
			raise
		except fitz.FileDataError:
			shutil.rmtree(current_task_dir, ignore_errors=True)
			raise PDFSplitError(422, "PDF 文件已损坏或格式不受支持")
		except Exception as exc:
			shutil.rmtree(current_task_dir, ignore_errors=True)
			raise PDFSplitError(500, f"PDF 转图片或检测失败: {exc}")
		finally:
			await file.close()

	def get_task(self, task_id: str) -> dict:
		return self.load_metadata(task_id)

	def redetect_page(self, task_id: str, page: int, request: RedetectRequest) -> dict:
		path = self.page_image_path(task_id, page)
		regions, width, height = self.detect_page(
			path,
			request.scale,
			request.min_content_ratio,
			request.padding,
			request.max_regions,
		)
		metadata = self.load_metadata(task_id)
		for page_data in metadata.get("pages", []):
			if page_data.get("page") == page:
				page_data["regions"] = regions
				page_data["width"] = width
				page_data["height"] = height
				break
		self.save_metadata(task_id, metadata)
		return {"task_id": task_id, "page": page, "width": width, "height": height, "regions": regions}

	def crop_pages(self, request: CropRequest) -> dict:
		if not request.pages:
			raise PDFSplitError(422, "至少需要提交一页裁剪数据")
		if len(request.pages) > self.MAX_PAGES:
			raise PDFSplitError(422, f"提交页数过多，当前限制为 {self.MAX_PAGES} 页")

		metadata = self.load_metadata(request.task_id)
		output_root = self.task_dir(request.task_id) / "crops"
		if output_root.exists():
			shutil.rmtree(output_root)
		output_root.mkdir(parents=True, exist_ok=True)

		result_pages = []
		for page_request in sorted(request.pages, key=lambda item: item.page):
			if len(page_request.regions) > 200:
				raise PDFSplitError(422, "单页截图框数量不能超过 200 个")

			image_path = self.page_image_path(request.task_id, page_request.page)
			img = self.read_image(image_path)
			sorted_regions = sorted(page_request.regions, key=lambda item: (item.y1, item.x1))
			crops = []

			page_output_dir = output_root / f"page_{page_request.page}"
			page_output_dir.mkdir(parents=True, exist_ok=True)

			for index, region in enumerate(sorted_regions, start=1):
				crop, region_data = self.build_crop_image(img, region)
				filename = f"crop_{index:02d}.png"
				self.write_image(page_output_dir / filename, crop, dpi=(self.CROP_OUTPUT_DPI, self.CROP_OUTPUT_DPI))
				crops.append(
					{
						"id": index,
						"filename": filename,
						"page": page_request.page,
						"region": region_data,
						"url": f"/api/PDFSplit/tasks/{request.task_id}/crops/page_{page_request.page}/{filename}",
					}
				)

			result_pages.append({"page": page_request.page, "crops": crops})

		metadata["last_crops"] = result_pages
		self.save_metadata(request.task_id, metadata)
		return {"task_id": request.task_id, "pages": result_pages}

	def get_crop(self, task_id: str, page: int, filename: str) -> Path:
		if not re.match(r"^crop_\d{2}\.png$", filename):
			raise PDFSplitError(400, "文件名不合法")
		path = self.task_dir(task_id) / "crops" / f"page_{page}" / filename
		if not path.exists():
			raise PDFSplitError(404, "裁剪图片不存在，请先确认并裁剪")
		return path


pdf_split_service = PDFSplitService()