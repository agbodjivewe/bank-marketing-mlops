"""Application FastAPI du projet."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.pipeline_routes import router as pipeline_router
from src.api.predict_routes import router as predict_router
from src.api.qa_routes import router as qa_router

app = FastAPI(title="Bank Marketing MLOps API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(qa_router)
app.include_router(pipeline_router)
app.include_router(predict_router)
