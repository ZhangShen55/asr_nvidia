from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime

from app.core.config import operator_deployment, settings
from app.core.logging import setup_logging
from app.core.models import load_models_if_needed, resolve_runtime_device
from app.qwen.core.config import settings as qwen_settings
from app.qwen.runtime import qwen_lifespan
from app.api.routes.asr import router as asr_router
from app.api.routes.audio import router as audio_router
from app.api.routes.status import router as status_router
from app.utils.asr_stats import reset_stats
from packages.operator_registry_client import install_operator_runtime


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1) 日志初始化
    setup_logging()

    # 2) 重置统计
    reset_stats()

    # 3) 记录启动时刻
    app.state.run_start_time = datetime.utcnow()

    if qwen_settings.qwen_asr_enabled:
        resolve_runtime_device()
        async with qwen_lifespan():
            yield
    else:
        await load_models_if_needed()
        yield


def create_app() -> FastAPI:
    app = FastAPI(title="SeaCraftASR", lifespan=lifespan)

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 路由装配
    app.include_router(status_router)
    app.include_router(asr_router)
    app.include_router(audio_router)
    install_operator_runtime(
        app,
        operator_code="asr_offline",
        capabilities=["asr_offline"],
        default_port=8083,
        registration_enabled=operator_deployment.platform.registration_enabled,
        control_service_url=operator_deployment.platform.control_service_url,
        heartbeat_interval_seconds=(
            operator_deployment.platform.heartbeat_interval_seconds
        ),
        max_concurrent_requests=(
            operator_deployment.platform.max_concurrent_requests
        ),
    )

    return app


app = create_app()

# 方便本地调试：容器里用 start.sh，多进程由 Nginx + 多 uvicorn 实例负责
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8083, reload=False)
