from pydantic import BaseModel, Field


class Document(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str
    source: str | None = None