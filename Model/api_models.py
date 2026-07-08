from typing import Generic, List, Optional, TypeVar

from pydantic import BaseModel, Field


class StreamEvent(BaseModel):
    type: str
    text: str


class LLMListResponse(BaseModel):
    list: List[str]


class ImageGenerationResponse(BaseModel):
    url: Optional[str] = Field(default=None, description="生成图片的访问链接；当 response_format=url 时通常返回该字段")
    b64_json: Optional[str] = Field(default=None, description="生成图片的 Base64 编码；当 response_format=b64_json 时通常返回该字段")
    revised_prompt: Optional[str] = Field(default=None, description="模型侧可能返回的修订后提示词")


class ResultModel(BaseModel):
    Message: str = ""
    IsSuccessful: bool = True
    Total: Optional[int] = None
    Code: int = 200


T = TypeVar("T")


class ResultModelT(ResultModel, Generic[T]):
    Data: Optional[T] = None
