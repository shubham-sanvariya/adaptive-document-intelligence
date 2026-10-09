from fastapi import FastAPI
from .schemas import Document

app = FastAPI()

@app.get("/")
def read_get():
    return {"Hello" : "World"}

@app.post("/documents")
def create_doc(doc: Document):
    return doc