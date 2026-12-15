
from fastapi import FastAPI
from app.api.routes import health


def create_app() -> FastAPI:

    app = FastAPI(
        title="NeuroGuard ML API",
        description="Brain Tumor MRI Classification Service",
        version="1.0.0"
    )

    # Register API routes
    app.include_router(health.router)

    return app


app = create_app()
