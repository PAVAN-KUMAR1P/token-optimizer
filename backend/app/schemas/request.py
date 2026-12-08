from typing import Literal

from pydantic import BaseModel, Field, field_validator

Mode = Literal["token_efficient", "balanced", "performance"]
Role = Literal["auto", "developer", "student", "writer", "researcher", "business", "general"]


class OptimizeRequest(BaseModel):
    prompt: str = Field(..., description="The original prompt to optimize.",
                        examples=["Explain binary search in Python. Give me a detailed step-by-step "
                                  "explanation with an example. Do not use recursion."])
    mode: Mode = Field("balanced", description="token_efficient: shortest safe prompt; balanced: light "
                                               "compression; performance: rewrite with role guidance (longer).")
    role: Role = Field("auto", description="Who is asking. auto = detected by the role classifier.")

    @field_validator("prompt")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Prompt must not be empty.")
        return v
