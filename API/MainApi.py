import os
import sys
from pathlib import Path

# Ensure project root is importable when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from API.LabelAgentApi import app as label_app
from API.LabelDifyAPI import app as dify_app
from API.ImagePreprocessing import app as image_preprocessing_app
from API.PDFSplitAPI import app as pdf_split_app

app = FastAPI(title="LabelAgent Backend Gateway")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_origin_regex=None,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Aggregate both API modules into one OpenAPI document.
app.include_router(dify_app.router)
app.include_router(label_app.router)
app.include_router(image_preprocessing_app.router)
app.include_router(pdf_split_app.router)

BASE_DIR = PROJECT_ROOT
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema

    app.openapi_schema = get_openapi(
        title=app.title,
        version="1.0.0",
        routes=app.routes,
    )

    # Normalize UploadFile[] schema for Swagger UI compatibility.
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


@app.get("/docs/label", include_in_schema=False)
def label_docs_redirect() -> RedirectResponse:
    return RedirectResponse(url="/docs")


if __name__ == "__main__":
    host = os.getenv("LABELAGENT_HOST", "localhost")
    port = int(os.getenv("LABELAGENT_PORT", "8000"))
    uvicorn.run("API.MainApi:app", host=host, port=port, reload=False)
