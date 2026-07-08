from __future__ import annotations

import io
import json
import time
from typing import Any, Callable, Dict, Iterator, List
from uuid import uuid4

import requests
from fastapi.concurrency import run_in_threadpool
from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from Common.config import load_config


DEFAULT_DIFY_BASE_URL = "https://wujaiplatform.app.bosch.com/v1"
DEFAULT_DIFY_USER = "label-agent-backend"
IMAGE_COMPRESS_THRESHOLD_BYTES = 200 * 1024


def _normalized_filename_stem(filename: str | None) -> str:
    raw_name = (filename or "upload").strip()
    if "." in raw_name:
        raw_name = raw_name.rsplit(".", 1)[0]
    return raw_name or "upload"


def compress_image_bytes_if_needed(
    image_bytes: bytes,
    *,
    filename: str | None,
    content_type: str | None,
    threshold_bytes: int = IMAGE_COMPRESS_THRESHOLD_BYTES,
    target_max_bytes: int | None = None,
) -> tuple[bytes, str, str, bool]:
    safe_filename = (filename or "upload.bin").strip() or "upload.bin"
    safe_content_type = (content_type or "application/octet-stream").strip() or "application/octet-stream"

    if threshold_bytes <= 0:
        threshold_bytes = IMAGE_COMPRESS_THRESHOLD_BYTES
    if target_max_bytes is None or target_max_bytes <= 0:
        target_max_bytes = threshold_bytes

    if len(image_bytes) <= threshold_bytes:
        return image_bytes, safe_filename, safe_content_type, False

    format_by_content_type = {
        "image/png": "PNG",
        "image/jpeg": "JPEG",
        "image/jpg": "JPEG",
        "image/webp": "WEBP",
    }
    ext_by_format = {
        "PNG": ".png",
        "JPEG": ".jpg",
        "WEBP": ".webp",
    }
    mime_by_format = {
        "PNG": "image/png",
        "JPEG": "image/jpeg",
        "WEBP": "image/webp",
    }

    ext = ""
    if "." in safe_filename:
        ext = safe_filename.rsplit(".", 1)[-1].lower()

    preferred_format = format_by_content_type.get(safe_content_type.lower())
    if not preferred_format:
        if ext == "png":
            preferred_format = "PNG"
        elif ext in ("jpg", "jpeg"):
            preferred_format = "JPEG"
        elif ext == "webp":
            preferred_format = "WEBP"

    original_format = ""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            original_format = str(img.format or "").upper()
            source = img.copy()
    except (UnidentifiedImageError, OSError):
        return image_bytes, safe_filename, safe_content_type, False

    if not preferred_format and original_format in ("PNG", "JPEG", "WEBP"):
        preferred_format = original_format
    if not preferred_format:
        preferred_format = "PNG"

    def _to_jpeg_ready(img: Image.Image) -> Image.Image:
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            canvas = Image.new("RGB", img.size, (255, 255, 255))
            alpha = img.convert("RGBA")
            canvas.paste(alpha, mask=alpha.getchannel("A"))
            return canvas
        if img.mode != "RGB":
            return img.convert("RGB")
        return img

    quality_levels = [90, 82, 74, 66, 58, 50, 42, 34]
    png_levels = [6, 7, 8, 9]
    scale_levels = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    best_bytes = image_bytes
    best_format = ""

    def _build_name(fmt: str) -> str:
        suffix = ext_by_format.get(fmt, ".bin")
        return f"{_normalized_filename_stem(safe_filename)}_compressed{suffix}"

    def _try_encode(current: Image.Image, fmt: str) -> list[bytes]:
        result: list[bytes] = []
        if fmt == "PNG":
            working = current
            if working.mode not in ("RGB", "RGBA", "L", "LA", "P"):
                working = working.convert("RGBA" if "A" in working.getbands() else "RGB")
            for level in png_levels:
                buffer = io.BytesIO()
                working.save(buffer, format="PNG", optimize=True, compress_level=level)
                result.append(buffer.getvalue())
            return result

        if fmt == "WEBP":
            for quality in quality_levels:
                buffer = io.BytesIO()
                current.save(buffer, format="WEBP", quality=quality, method=6)
                result.append(buffer.getvalue())
            return result

        if fmt == "JPEG":
            jpeg_ready = _to_jpeg_ready(current)
            for quality in quality_levels:
                buffer = io.BytesIO()
                jpeg_ready.save(buffer, format="JPEG", quality=quality, optimize=True, progressive=True)
                result.append(buffer.getvalue())
            return result

        return result

    for scale in scale_levels:
        current = source
        if scale < 1.0:
            width = max(1, int(source.width * scale))
            height = max(1, int(source.height * scale))
            current = source.resize((width, height), Image.Resampling.LANCZOS)

        for candidate in _try_encode(current, preferred_format):
            if len(candidate) < len(best_bytes):
                best_bytes = candidate
                best_format = preferred_format
            if len(candidate) <= target_max_bytes:
                return candidate, _build_name(preferred_format), mime_by_format[preferred_format], True

    if preferred_format != "JPEG":
        for scale in scale_levels:
            current = source
            if scale < 1.0:
                width = max(1, int(source.width * scale))
                height = max(1, int(source.height * scale))
                current = source.resize((width, height), Image.Resampling.LANCZOS)

            for candidate in _try_encode(current, "JPEG"):
                if len(candidate) < len(best_bytes):
                    best_bytes = candidate
                    best_format = "JPEG"
                if len(candidate) <= target_max_bytes:
                    return candidate, _build_name("JPEG"), mime_by_format["JPEG"], True

    if len(best_bytes) < len(image_bytes) and best_format:
        return best_bytes, _build_name(best_format), mime_by_format[best_format], True

    return image_bytes, safe_filename, safe_content_type, False


def build_failed_workflow_event_data(
    *,
    error_message: str,
    workflow_user: str,
    workflow_run_id: str | None = None,
    task_id: str | None = None,
    workflow_id: str = "",
    elapsed_time: float = 0.0,
    total_steps: int = 0,
    total_tokens: int = 0,
) -> Dict[str, Any]:
    now_ts = int(time.time())
    run_id = (workflow_run_id or str(uuid4())).strip()
    safe_task_id = (task_id or str(uuid4())).strip()
    safe_error = str(error_message or "workflow request failed").strip()

    return {
        "event": "workflow_finished",
        "workflow_run_id": run_id,
        "task_id": safe_task_id,
        "data": {
            "id": run_id,
            "workflow_id": str(workflow_id or ""),
            "status": "failed",
            "outputs": {},
            "error": safe_error,
            "elapsed_time": float(elapsed_time),
            "total_tokens": int(total_tokens),
            "total_steps": int(total_steps),
            "created_by": {
                "id": "",
                "user": str(workflow_user or DEFAULT_DIFY_USER),
            },
            "created_at": now_ts,
            "finished_at": now_ts,
            "exceptions_count": 1,
            "files": [],
        },
    }


def failed_workflow_sse(
    *,
    error_message: str,
    workflow_user: str,
    workflow_run_id: str | None = None,
    task_id: str | None = None,
    workflow_id: str = "",
    code: int | None = None,
) -> str:
    message = str(error_message or "workflow request failed")
    if code is not None:
        message = f"Dify workflow failed ({int(code)}): {message}"

    payload = build_failed_workflow_event_data(
        error_message=message,
        workflow_user=workflow_user,
        workflow_run_id=workflow_run_id,
        task_id=task_id,
        workflow_id=workflow_id,
    )
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def iter_failed_workflow_stream(
    *,
    error_message: str,
    workflow_user: str,
    workflow_run_id: str,
    code: int | None = None,
) -> Iterator[str]:
    yield failed_workflow_sse(
        error_message=error_message,
        workflow_user=workflow_user,
        workflow_run_id=workflow_run_id,
        code=code,
    )
    yield "event: done\ndata: [DONE]\n\n"


def get_dify_settings(*, api_key_config_key: str = "DIFY_API_KEY") -> Dict[str, Any]:
    cfg = load_config()
    base_url = str(cfg.get("DIFY_BASE_URL") or DEFAULT_DIFY_BASE_URL).rstrip("/")
    api_key = str(cfg.get(api_key_config_key) or "").strip()
    workflow_user = str(cfg.get("DIFY_WORKFLOW_USER") or DEFAULT_DIFY_USER).strip()
    ca_bundle = str(cfg.get("DIFY_CA_BUNDLE") or "").strip()
    verify_ssl_raw = str(cfg.get("DIFY_VERIFY_SSL", "true")).strip().lower()
    verify_ssl = verify_ssl_raw not in ("0", "false", "no", "off")
    ssl_verify: Any = ca_bundle if ca_bundle else verify_ssl

    connect_timeout = float(cfg.get("DIFY_CONNECT_TIMEOUT") or 8)
    upload_read_timeout = float(cfg.get("DIFY_UPLOAD_READ_TIMEOUT") or 60)
    workflow_read_timeout = float(cfg.get("DIFY_WORKFLOW_READ_TIMEOUT") or 180)

    if connect_timeout <= 0:
        connect_timeout = 8
    if upload_read_timeout <= 0:
        upload_read_timeout = 60
    if workflow_read_timeout <= 0:
        workflow_read_timeout = 180

    if not api_key:
        raise HTTPException(status_code=500, detail=f"{api_key_config_key} is not configured")

    return {
        "base_url": base_url,
        "api_key": api_key,
        "workflow_user": workflow_user,
        "ssl_verify": ssl_verify,
        "connect_timeout": connect_timeout,
        "upload_read_timeout": upload_read_timeout,
        "workflow_read_timeout": workflow_read_timeout,
    }


def _post_upload_sync(
    *,
    base_url: str,
    api_key: str,
    workflow_user: str,
    trace_id: str,
    ssl_verify: Any,
    files: Dict[str, Any],
    form_data: Dict[str, str],
    connect_timeout: float,
    upload_read_timeout: float,
) -> requests.Response:
    with requests.Session() as session:
        session.trust_env = False
        return session.post(
            f"{base_url}/files/upload",
            headers={
                "Authorization": f"Bearer {api_key}",
                "X-Trace-Id": trace_id,
            },
            files=files,
            data=form_data,
            verify=ssl_verify,
            timeout=(connect_timeout, upload_read_timeout),
        )


async def upload_file_to_dify(
    upload: UploadFile,
    *,
    base_url: str,
    api_key: str,
    workflow_user: str,
    trace_id: str,
    ssl_verify: Any,
    connect_timeout: float,
    upload_read_timeout: float,
) -> str:
    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail=f"Empty file: {upload.filename or 'unknown'}")

    filename = upload.filename or "upload.bin"
    content_type = upload.content_type or "application/octet-stream"

    if content_type.startswith("image/"):
        data, filename, content_type, _ = compress_image_bytes_if_needed(
            data,
            filename=filename,
            content_type=content_type,
            threshold_bytes=IMAGE_COMPRESS_THRESHOLD_BYTES,
        )

    files = {"file": (filename, data, content_type)}
    form_data = {
        "user": workflow_user,
        "type": "TXT",
    }
    try:
        response = await run_in_threadpool(
            _post_upload_sync,
            base_url=base_url,
            api_key=api_key,
            workflow_user=workflow_user,
            trace_id=trace_id,
            ssl_verify=ssl_verify,
            files=files,
            form_data=form_data,
            connect_timeout=connect_timeout,
            upload_read_timeout=upload_read_timeout,
        )
    except requests.RequestException as e:
        detail = f"Dify file upload failed: {e}"
        if isinstance(e, requests.exceptions.SSLError):
            detail += " | Hint: set DIFY_CA_BUNDLE to your company root CA file, or set DIFY_VERIFY_SSL=false temporarily."
        raise HTTPException(status_code=502, detail=detail) from e

    if response.status_code not in (200, 201):
        detail = response.text.strip() or "unknown upload error"
        raise HTTPException(
            status_code=502,
            detail=f"Dify file upload failed ({response.status_code}): {detail}",
        )

    try:
        payload = response.json()
    except ValueError as e:
        raise HTTPException(status_code=502, detail="Dify file upload returned invalid JSON") from e

    upload_id = str(payload.get("id") or "").strip()
    if not upload_id:
        raise HTTPException(status_code=502, detail=f"Dify file upload missing id: {payload}")

    return upload_id


async def upload_images_to_dify(
    image_list: List[UploadFile],
    *,
    base_url: str,
    api_key: str,
    workflow_user: str,
    trace_id: str,
    ssl_verify: Any,
    connect_timeout: float,
    upload_read_timeout: float,
) -> List[Dict[str, str]]:
    if not image_list:
        raise HTTPException(status_code=400, detail="Missing image input: provide image_list")

    dify_files: List[Dict[str, str]] = []
    for upload in image_list:
        upload_id = await upload_file_to_dify(
            upload,
            base_url=base_url,
            api_key=api_key,
            workflow_user=workflow_user,
            trace_id=trace_id,
            ssl_verify=ssl_verify,
            connect_timeout=connect_timeout,
            upload_read_timeout=upload_read_timeout,
        )
        dify_files.append(
            {
                "type": "image",
                "transfer_method": "local_file",
                "upload_file_id": upload_id,
            }
        )

    return dify_files


def build_workflow_payload(
    *,
    inputs: Dict[str, Any],
    workflow_user: str,
    trace_id: str,
    response_mode: str,
    files: List[Dict[str, str]] | None = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "inputs": inputs,
        "response_mode": response_mode,
        "user": workflow_user,
        "trace_id": trace_id,
    }
    if files is not None:
        payload["files"] = files
    return payload


def iter_dify_workflow_stream(
    *,
    base_url: str,
    api_key: str,
    trace_id: str,
    payload: Dict[str, Any],
    ssl_verify: Any,
    connect_timeout: float,
    workflow_read_timeout: float,
    workflow_user: str,
) -> Iterator[str]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "X-Trace-Id": trace_id,
    }

    try:
        with requests.Session() as session:
            session.trust_env = False
            with session.post(
                f"{base_url}/workflows/run",
                headers=headers,
                data=json.dumps(payload, ensure_ascii=False),
                stream=True,
                verify=ssl_verify,
                timeout=(connect_timeout, workflow_read_timeout),
            ) as response:
                if response.status_code >= 400:
                    err_text = response.text.strip() or "workflow request failed"
                    yield failed_workflow_sse(
                        error_message=err_text,
                        workflow_user=workflow_user,
                        workflow_run_id=trace_id,
                        code=response.status_code,
                    )
                    yield "event: done\ndata: [DONE]\n\n"
                    return

                for chunk in response.iter_content(chunk_size=1024, decode_unicode=True):
                    if chunk:
                        yield chunk
                yield "event: done\ndata: [DONE]\n\n"
    except requests.RequestException as e:
        yield failed_workflow_sse(
            error_message=f"Dify workflow request failed: {e}",
            workflow_user=workflow_user,
            workflow_run_id=trace_id,
        )
        yield "event: done\ndata: [DONE]\n\n"


def _post_workflow_blocking_sync(
    *,
    base_url: str,
    api_key: str,
    trace_id: str,
    payload: Dict[str, Any],
    ssl_verify: Any,
    connect_timeout: float,
    workflow_read_timeout: float,
) -> requests.Response:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-Trace-Id": trace_id,
    }

    with requests.Session() as session:
        session.trust_env = False
        return session.post(
            f"{base_url}/workflows/run",
            headers=headers,
            data=json.dumps(payload, ensure_ascii=False),
            verify=ssl_verify,
            timeout=(connect_timeout, workflow_read_timeout),
        )


async def run_dify_workflow_blocking(
    *,
    base_url: str,
    api_key: str,
    trace_id: str,
    payload: Dict[str, Any],
    ssl_verify: Any,
    connect_timeout: float,
    workflow_read_timeout: float,
) -> Dict[str, Any]:
    try:
        response = await run_in_threadpool(
            _post_workflow_blocking_sync,
            base_url=base_url,
            api_key=api_key,
            trace_id=trace_id,
            payload=payload,
            ssl_verify=ssl_verify,
            connect_timeout=connect_timeout,
            workflow_read_timeout=workflow_read_timeout,
        )
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Dify workflow request failed: {e}") from e

    if response.status_code >= 400:
        detail = response.text.strip() or "workflow request failed"
        raise HTTPException(
            status_code=502,
            detail=f"Dify workflow failed ({response.status_code}): {detail}",
        )

    try:
        return response.json()
    except ValueError as e:
        raise HTTPException(status_code=502, detail="Dify workflow returned invalid JSON") from e


async def build_dify_stream_with_uploaded_images(
    image_list: List[UploadFile],
    *,
    build_inputs: Callable[[List[Dict[str, str]]], Dict[str, Any]],
    api_key_config_key: str = "DIFY_API_KEY",
    include_files: bool = True,
) -> Iterator[str]:
    settings = get_dify_settings(api_key_config_key=api_key_config_key)
    trace_id = str(uuid4())

    try:
        dify_files = await upload_images_to_dify(
            image_list,
            base_url=settings["base_url"],
            api_key=settings["api_key"],
            workflow_user=settings["workflow_user"],
            trace_id=trace_id,
            ssl_verify=settings["ssl_verify"],
            connect_timeout=settings["connect_timeout"],
            upload_read_timeout=settings["upload_read_timeout"],
        )
    except HTTPException as e:
        return iter_failed_workflow_stream(
            error_message=str(e.detail),
            workflow_user=settings["workflow_user"],
            workflow_run_id=trace_id,
            code=e.status_code,
        )

    payload = build_workflow_payload(
        inputs=build_inputs(dify_files),
        workflow_user=settings["workflow_user"],
        trace_id=trace_id,
        response_mode="streaming",
        files=dify_files if include_files else None,
    )

    return iter_dify_workflow_stream(
        base_url=settings["base_url"],
        api_key=settings["api_key"],
        trace_id=trace_id,
        payload=payload,
        ssl_verify=settings["ssl_verify"],
        connect_timeout=settings["connect_timeout"],
        workflow_read_timeout=settings["workflow_read_timeout"],
        workflow_user=settings["workflow_user"],
    )


async def run_dify_blocking_with_uploaded_images(
    image_list: List[UploadFile],
    *,
    build_inputs: Callable[[List[Dict[str, str]]], Dict[str, Any]],
    api_key_config_key: str = "DIFY_API_KEY",
    include_files: bool = True,
) -> Dict[str, Any]:
    settings = get_dify_settings(api_key_config_key=api_key_config_key)
    trace_id = str(uuid4())

    dify_files = await upload_images_to_dify(
        image_list,
        base_url=settings["base_url"],
        api_key=settings["api_key"],
        workflow_user=settings["workflow_user"],
        trace_id=trace_id,
        ssl_verify=settings["ssl_verify"],
        connect_timeout=settings["connect_timeout"],
        upload_read_timeout=settings["upload_read_timeout"],
    )

    payload = build_workflow_payload(
        inputs=build_inputs(dify_files),
        workflow_user=settings["workflow_user"],
        trace_id=trace_id,
        response_mode="blocking",
        files=dify_files if include_files else None,
    )

    return await run_dify_workflow_blocking(
        base_url=settings["base_url"],
        api_key=settings["api_key"],
        trace_id=trace_id,
        payload=payload,
        ssl_verify=settings["ssl_verify"],
        connect_timeout=settings["connect_timeout"],
        workflow_read_timeout=settings["workflow_read_timeout"],
    )
