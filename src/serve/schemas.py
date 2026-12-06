from pydantic import BaseModel, Field


class TriageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    context: str = Field(default="", max_length=8000)


class TriageResponse(BaseModel):
    payload: dict