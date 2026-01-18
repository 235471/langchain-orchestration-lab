from langchain_google_genai._image_utils import Route
from pydantic import Field, BaseModel
from typing import TypedDict, Literal


class Roteiro(BaseModel):
    roteiro: list[str] = Field(description="Lista dia a dia das atividades do roteiro")
    motivo: str = Field(
        description="Por que esse roteiro é ideal para a família descrita"
    )


class City(BaseModel):
    city: str = Field(description="A cidade recomendada para visitar")
    reason: str = Field(
        description="Por que essa cidade é ideal para a atividade favorita do cliente?"
    )


class Restaurants(BaseModel):
    city: str = Field(description="A cidade recomendada para visitar")
    restaurants: list[str] = Field(
        description="Os restaurantes recomendados para visitar"
    )


class State(TypedDict):
    input: str
    route: str
    answer: str
