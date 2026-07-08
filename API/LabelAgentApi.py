from typing import Any, Iterable, Iterator, List
import base64
from pathlib import Path
import os

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from Business.BoschLLMService import BoschImageEditRequest, LLMRequest, LLMMultimodalRequest, _normalize_model_list
import uvicorn


from Common.streaming import to_sse_stream
from Model.api_models import LLMListResponse

BASE_DIR = Path(__file__).resolve().parent.parent
SWAGGER_STATIC_DIR = BASE_DIR / "static" / "swagger-ui"

app = FastAPI(title="LabelAgent API", docs_url=None, redoc_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[],
    allow_origin_regex=".*",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(SWAGGER_STATIC_DIR)), name="static")


def _iter_text_chunks(text: str, chunk_size: int = 80) -> Iterator[str]:
    if chunk_size <= 0:
        chunk_size = 80
    for i in range(0, len(text), chunk_size):
        yield text[i : i + chunk_size]


async def _resolve_image_urls_from_uploads(image_list: List[UploadFile]) -> List[str]:
    resolved_image_urls: List[str] = []
    if image_list:
        for upload in image_list:
            data = await upload.read()
            if not data:
                continue
            mime_type = upload.content_type or "image/png"
            b64 = base64.b64encode(data).decode("ascii")
            resolved_image_urls.append(f"data:{mime_type};base64,{b64}")
    return resolved_image_urls


def _resilient_multimodal_stream(
    primary_iter: Iterable[Any],
    message: str,
    image_urls: List[str],
    model: str,
) -> Iterator[Any]:
    """Keep SSE alive when upstream stream parsing fails.

    If Bosch streaming fails mid-flight, fallback to non-stream completion and
    emit text in small chunks so frontend still receives stream events.
    """
    try:
        for item in primary_iter:
            yield item
        yield {"type": "status", "text": "completed"}
        return
    except Exception as stream_err:
        err_text = str(stream_err)
        yield {"type": "status", "text": "interrupted"}

    try:
        fallback_text = LLMMultimodalRequest(
            text_prompt=message,
            image_urls=image_urls,
            model=model,
            stream=False,
            include_thoughts=False,
        )
        fallback_text = str(fallback_text or "")
        if fallback_text:
            for piece in _iter_text_chunks(fallback_text):
                yield {"type": "text", "text": piece}
        else:
            yield {"type": "error", "text": f"Stream failed: {err_text}"}
    except Exception as fallback_err:
        yield {
            "type": "error",
            "text": f"Stream failed: {err_text}; fallback failed: {fallback_err}",
        }


def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    webhook_routes = None
    if getattr(app, "webhooks", None):
        webhook_routes = app.webhooks.routes

    app.openapi_schema = get_openapi(
        title=app.title,
        version="1.0.0",
        openapi_version="3.0.3",
        summary=app.summary,
        description=app.description,
        routes=app.routes,
        webhooks=webhook_routes,
        tags=app.openapi_tags,
        servers=app.servers,
        terms_of_service=app.terms_of_service,
        contact=app.contact,
        license_info=app.license_info,
        separate_input_output_schemas=app.separate_input_output_schemas,
        external_docs=app.openapi_external_docs,
    )

    # Normalize multipart file schema for Swagger UI compatibility.
    # FastAPI may emit contentMediaType for arrays of UploadFile, which can
    # break file pickers in some Swagger UI combinations.
    try:
        schemas = app.openapi_schema.get("components", {}).get("schemas", {})
        for schema in schemas.values():
            if not isinstance(schema, dict):
                continue
            properties = schema.get("properties")
            if not isinstance(properties, dict):
                continue
            image_list = properties.get("image_list")
            if not isinstance(image_list, dict):
                continue

            # Force Swagger UI to render image_list as upload file picker.
            image_list["type"] = "array"
            items = image_list.get("items")
            if not isinstance(items, dict):
                items = {}
                image_list["items"] = items

            items.pop("contentMediaType", None)
            items["type"] = "string"
            items["format"] = "binary"
    except Exception:
        pass

    return app.openapi_schema


app.openapi = custom_openapi


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/docs", include_in_schema=False)
def swagger_ui(request: Request) -> RedirectResponse:
    root_path = request.scope.get("root_path", "")
    openapi_url = f"{root_path}{app.openapi_url}"
    return get_swagger_ui_html(
        openapi_url=openapi_url,
        title=f"{app.title} - Docs",
    )




@app.get("/api/Label/GetLLMList", response_model=LLMListResponse)
def get_llm_list() -> LLMListResponse:
    model_list = _normalize_model_list()
    return LLMListResponse(list=model_list)

@app.post("/api/Label/IntegrateDrawingInfo")
async def integrate_drawing_info(
    message: str = Form(...),
    image_list: List[UploadFile] = File(..., description="上传图片文件，可多选"),
    include_thoughts: bool = Form(True),
    model: str = Form("qwen3.5-plus"),
) -> StreamingResponse:
    resolved_image_urls = await _resolve_image_urls_from_uploads(image_list)

    if not resolved_image_urls:
        raise HTTPException(
            status_code=400,
            detail="Missing image input: provide image_list",
        )

    try:
        base_gen = LLMMultimodalRequest(
            text_prompt=message,
            image_urls=resolved_image_urls,
            model=model,
            stream=True,
            include_thoughts=include_thoughts,
        )

        gen = _resilient_multimodal_stream(
            primary_iter=base_gen,
            message=message,
            image_urls=resolved_image_urls,
            model=model,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"BoschLLMMultimodal failed: {e}") from e

    return StreamingResponse(
        to_sse_stream(gen),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


# @app.post("/api/Label/ParsingDrawingInfo")
@app.post("/api/Label/BoschLLMMultimodel")
# @app.post("/api/Label/ParsingDrawingInfo")

async def bosch_llm_multimodel_stream(
    message: str = Form(...),
    image_list: List[UploadFile] = File(..., description="上传图片文件，可多选"),
    include_thoughts: bool = Form(True),
    model: str = Form("qwen3.5-plus"),
) -> StreamingResponse:
    resolved_image_urls: List[str] = []
    if image_list:
        for upload in image_list:
            data = await upload.read()
            if not data:
                continue
            mime_type = upload.content_type or "image/png"
            b64 = base64.b64encode(data).decode("ascii")
            resolved_image_urls.append(f"data:{mime_type};base64,{b64}")

    if not resolved_image_urls:
        raise HTTPException(
            status_code=400,
            detail="Missing image input: provide image_list",
        )

    try:
        base_gen = LLMMultimodalRequest(
            text_prompt=message,
            image_urls=resolved_image_urls,
            model=model,
            stream=True,
            include_thoughts=include_thoughts,
        )

        gen = _resilient_multimodal_stream(
            primary_iter=base_gen,
            message=message,
            image_urls=resolved_image_urls,
            model=model,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"BoschLLMMultimodal failed: {e}") from e

    return StreamingResponse(
        to_sse_stream(gen),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.post(
    "/api/Label/RemoveLine",
    summary="Bosch 图生图",
    description=(
        "调用 Bosch OpenAI 兼容图片编辑模型执行去线处理。"
        "接口仅接收 1 张输入图片，并返回与 /api/Dify/RemoveLine 一致的 files/Message 结构。"
    ),
    responses={
        200: {
            "description": "处理成功，返回去线后的图片文件列表与消息",
        },
        400: {
            "description": "请求参数不合法，例如缺少图片",
        },
        502: {
            "description": "上游 Bosch 图片处理服务调用失败",
        },
    },
)
async def bosch_image_to_image(
    image: UploadFile = File(..., description="上传原图"),
) -> JSONResponse:
    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Missing image input: provide image")

    try:
        result = BoschImageEditRequest(
            image_bytes=image_bytes,
            filename=image.filename or "image.png",
            mime_type=image.content_type or "image/png",
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"BoschImageToImage failed: {e}") from e

    return JSONResponse(content=result)


if __name__ == "__main__":
    host = os.getenv("LABELAGENT_HOST", "localhost")
    port = int(os.getenv("LABELAGENT_PORT", "8000"))
    uvicorn.run("API.LabelAgentApi:app", host=host, port=port, reload=False)
