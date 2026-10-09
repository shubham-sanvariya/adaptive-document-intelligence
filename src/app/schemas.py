from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DocumentCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1)
    source: str | None = None


class DocumentResponse(BaseModel):
    id: int
    title: str
    content: str
    source: str | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)