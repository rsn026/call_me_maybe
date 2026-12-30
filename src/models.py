from typing import Any
from pydantic import BaseModel, Field


class TypeSpec(BaseModel):
    """Represents a JSON type specification for a parameter or return value."""
    type: str


class FunctionDefinition(BaseModel):
    """Schema for a single callable function definition."""
    name: str
    description: str
    parameters: dict[str, TypeSpec] = Field(default_factory=dict)
    returns: TypeSpec


class TestPrompt(BaseModel):
    """Schema for a single input prompt to evaluate."""

    prompt: str


class FunctionCallResult(BaseModel):
    """Expected output format for a predicted function call."""

    prompt: str
    name: str
    parameters: dict[str, Any]
