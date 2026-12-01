from contextlib import asynccontextmanager

from app.qwen.api.routes.asr_common import cleanup_stale_service_cache
from app.qwen.core.config import settings
from app.qwen.core.deployment import validate_cuda_tensorrt_runtime
from app.qwen.core.models import close_v3_model_pools, load_v3_models_if_needed
from app.qwen.core.qwen_asr_client import close_qwen_client, get_qwen_client
from app.qwen.core.vad_pool import start_vad_pool, stop_vad_pool


@asynccontextmanager
async def qwen_lifespan():
    _ = settings.qwen_audio_spk_emo_concurrency
    settings.validate_model_backends()
    cleanup_stale_service_cache()
    try:
        client = await get_qwen_client()
        await client.discover_model(verify_service=True)
        if settings.is_cuda_tensorrt_profile:
            validate_cuda_tensorrt_runtime(settings)
            await load_v3_models_if_needed(need_role=True, need_emotion=True)
        await start_vad_pool()
        yield
    finally:
        try:
            await stop_vad_pool()
        finally:
            try:
                await close_v3_model_pools()
            finally:
                await close_qwen_client()
