from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.simple_routes import router
import uvicorn

app = FastAPI(
    title="Insurance Fraud Detection API",
    description="A comprehensive ML API for detecting insurance fraud claims",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware for web apps
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix="/api")

@app.get("/")
async def root():
    return {
        "message": "Insurance Fraud Detection API",
        "version": "1.0.0",
        "docs": "/docs",
        "status": "active"
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "fraud-detection-api"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
