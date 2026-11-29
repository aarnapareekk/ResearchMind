from pydantic import BaseModel, Field
from typing import List, Union, Optional


class Figure(BaseModel):
    paper:       str
    page:        Union[int, str]
    figure_id:   Union[int, str]
    image_url:   str
    description: str
    score:       float = 0.0


class Table(BaseModel):
    paper:    str
    page:     Union[int, str]
    table_id: Union[int, str]
    text:     str
    score:    float = 0.0


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


class IngestResponse(BaseModel):
    paper:       str
    text_chunks: int
    images:      int
    tables:      int
    message:     str


class QueryResponse(BaseModel):
    answer:  str
    figures: List[Figure] = Field(default_factory=list)
    tables:  List[Table]  = Field(default_factory=list)
    sources: List[str]    = Field(default_factory=list)