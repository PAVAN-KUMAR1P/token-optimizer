from pydantic import BaseModel, Field, field_validator


class OptimizeRequest(BaseModel):
    prompt: str = Field(..., description="The original prompt to optimize.",
                        examples=["Explain binary search in Python. Give me a detailed step-by-step "
                                  "explanation with an example. Do not use recursion."])

    @field_validator("prompt")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Prompt must not be empty.")
        return v
