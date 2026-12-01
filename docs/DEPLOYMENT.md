# 部署与运维说明

使用 [Docker 构建说明](../docker/README.md) 和 [部署说明](../docker/部署说明.md)。
平台集成分支以 `app.main:app` 提供单实例 8083 HTTP 服务，使用平台发布构建的算子注册客户端 wheel。

Qwen3-ASR 推理服务独立提供 `GET /v1/models` 和 `POST /v1/audio/transcriptions`。
部署侧从 TOML 或 `ASR_OFFLINE_QWEN_BASE_URL` 指定服务地址，镜像内保留兼容请求所需的旧模型。
设备、权重和服务启动参数由 Qwen 部署独立维护。以课程音频和实际请求组合验证延迟与吞吐，
再调整算子的音频准入及片段并发。
