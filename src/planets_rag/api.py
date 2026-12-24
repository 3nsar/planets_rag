from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from planets_rag.rag import build_rag_chain

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["chain"] = build_rag_chain()   
    yield
    state.clear()


app = FastAPI(title="RAG API", lifespan=lifespan)


class Question(BaseModel):
    question: str


class Answer(BaseModel):
    answer: str


@app.post("/ask", response_model=Answer)
def ask(body: Question):
    result = state["chain"].invoke(body.question)
    return Answer(answer=result)