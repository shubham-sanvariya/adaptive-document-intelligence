from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def read_get():
    return {"Hello" : "World"}