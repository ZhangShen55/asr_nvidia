from dataclasses import replace

from fastapi import APIRouter, Depends

from app.entity.data import AsrRequestParams, get_asr_params
from app.core.config import settings
from app.core.models import get_whisper_model, load_models_if_needed
from app.qwen.api.routes.asr_v3 import api_asr_v3
from app.qwen.core.config import settings as qwen_settings
from app.api.routes.asr_common import (
    cleanup_temp_files,
    prepare_asr_context,
    run_paraformer_asr,
    run_whisper_asr,
)

router = APIRouter()
PARAFORMER_LANGUAGES = {"auto", "zh", "en"}
WHISPER_LANGUAGES = {"fr"}


@router.post("/v1.1.8/seacraft_asr")
async def api_asr_v18(request: AsrRequestParams = Depends(get_asr_params)):
    """按请求能力选择推理链路，并保持 v1.1.8 的结果语义。"""
    language = (request.language or "").strip().lower()
    request.language = language
    if language not in PARAFORMER_LANGUAGES | WHISPER_LANGUAGES:
        return {"msg": f"不支持的语言: {language}", "code": 4009}
    multilingual = language in WHISPER_LANGUAGES
    if multilingual and not settings.open_mul_lang:
        return {"msg": "未开启小语种识别或模型未就绪", "code": 4003}

    needs_legacy = request.wordTimestamps or (request.hotWords and not settings.ban_hotword)
    if qwen_settings.qwen_asr_enabled and not needs_legacy:
        qwen_request = request
        if multilingual:
            # 旧多语种接口只转写，不运行说话人和情绪模型。
            qwen_request = replace(
                request, showSpk=False, showRoleIdentify=False, showEmotion=False,
            )
        result = await api_asr_v3(qwen_request)
        if "segments" in result:
            result["language"] = language
            result.pop("language_ratio", None)
            for segment in result["segments"]:
                if request.showSpk or (multilingual and request.showRoleIdentify):
                    if multilingual:
                        segment["role"] = None
                else:
                    segment.pop("role", None)
                if not request.showEmotion:
                    segment.pop("emotion", None)
                elif multilingual:
                    segment["emotion"] = None
        return result

    if qwen_settings.qwen_asr_enabled:
        await load_models_if_needed()
    whisper_model = get_whisper_model() if multilingual else None
    if multilingual and whisper_model is None:
        return {"msg": "未开启小语种识别或模型未就绪", "code": 4003}

    err, ctx = await prepare_asr_context(request)
    if err:
        return err
    try:
        if whisper_model is not None:
            return await run_whisper_asr(ctx, whisper_model)
        return await run_paraformer_asr(ctx)
    finally:
        cleanup_temp_files(ctx.tmp_paths)
