"""Data models for chat responses."""

from pydantic import BaseModel


class SourceItem(BaseModel):
    file: str
    category: str
    page: int | None = None
    score: float | None = None


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceItem]
