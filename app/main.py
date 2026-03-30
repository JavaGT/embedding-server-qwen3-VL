from __future__ import annotations

import base64
import logging
import os
import threading
import time
from typing import Any, Dict, List, Literal, Optional, Union

import mlx.core as mx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from mlx_embeddings import load

DEFAULT_MODEL = os.getenv("EMBEDDING_MODEL", "Qwen/Qwen3-VL-Embedding-2B")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("embed-server")

FALLBACK_QWEN3_VL_CHAT_TEMPLATE = """{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n{% endif %}<|im_start|>{{ message['role'] }}\n{% if message['content'] is string %}{{ message['content'] }}{% else %}{% for content in message['content'] %}{% if content['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% elif content['type'] == 'video' %}<|vision_start|><|video_pad|><|vision_end|>{% elif content['type'] == 'text' %}{{ content['text'] }}{% endif %}{% endfor %}{% endif %}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"""

app = FastAPI(title="Qwen3-VL Embedding Server", version="0.1.0")

_model = None
_processor = None
_model_lock = threading.Lock()


class MultiModalInput(BaseModel):
    """One Qwen3-VL embedding item compatible with mlx-embeddings' process API."""

    model_config = ConfigDict(extra="forbid")

    text: Optional[str] = None
    image: Optional[Union[str, List[str]]] = None
    instruction: Optional[str] = None
    video: Optional[Union[str, List[str]]] = None
    fps: Optional[float] = None
    max_frames: Optional[int] = None


EmbeddingInput = Union[str, MultiModalInput]


class EmbeddingsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(default=DEFAULT_MODEL)
    input: Union[EmbeddingInput, List[EmbeddingInput]]
    encoding_format: Literal["float", "base64"] = "float"
    dimensions: Optional[int] = None
    user: Optional[str] = None


class EmbeddingData(BaseModel):
    object: Literal["embedding"] = "embedding"
    index: int
    embedding: Union[List[float], str]


class Usage(BaseModel):
    prompt_tokens: int = 0
    total_tokens: int = 0


class EmbeddingsResponse(BaseModel):
    object: Literal["list"] = "list"
    model: str
    data: List[EmbeddingData]
    usage: Usage


def _load_model() -> tuple[Any, Any]:
    global _model, _processor
    if _model is None or _processor is None:
        logger.info("Loading model '%s'", DEFAULT_MODEL)
        started_at = time.perf_counter()
        _model, _processor = load(DEFAULT_MODEL)
        try:
            # mlx-embeddings' Qwen3-VL path calls apply_chat_template.
            # Some checkpoints ship without chat_template, so we inject a safe fallback.
            tokenizer = getattr(_processor, "tokenizer", None)
            processor_obj = getattr(_processor, "processor", None)
            has_template = bool(getattr(tokenizer, "chat_template", None))
            if not has_template and tokenizer is not None:
                fallback_template = getattr(tokenizer, "default_chat_template", None)
                if not fallback_template:
                    fallback_template = FALLBACK_QWEN3_VL_CHAT_TEMPLATE
                tokenizer.chat_template = fallback_template
                if processor_obj is not None and getattr(processor_obj, "chat_template", None) is None:
                    processor_obj.chat_template = fallback_template
                logger.warning("Applied fallback chat template for tokenizer/processor")

            # Newer transformers expect these attributes in apply_chat_template.
            # Some Qwen3VLProcessor builds don't initialize them, so patch them in.
            if processor_obj is not None:
                for field, token_field in (
                    ("image_ids", "image_token_id"),
                    ("video_ids", "video_token_id"),
                    ("audio_ids", "audio_token_id"),
                ):
                    if not hasattr(processor_obj, field):
                        token_id = getattr(processor_obj, token_field, None)
                        setattr(processor_obj, field, [token_id])
                        logger.warning(
                            "Applied processor compatibility patch: set %s=%s",
                            field,
                            [token_id],
                        )
        except Exception:
            logger.exception("Failed to configure fallback chat template")
        elapsed = time.perf_counter() - started_at
        logger.info("Model loaded in %.2fs", elapsed)
    else:
        logger.debug("Using already loaded model '%s'", DEFAULT_MODEL)
    return _model, _processor


def _normalize_input(item: EmbeddingInput) -> Dict[str, Any]:
    if isinstance(item, str):
        return {"text": item}
    return item.model_dump(exclude_none=True)


def _normalize_batch(value: Union[EmbeddingInput, List[EmbeddingInput]]) -> List[Dict[str, Any]]:
    if isinstance(value, list):
        return [_normalize_input(item) for item in value]
    return [_normalize_input(value)]


def _to_base64_float32(vec: List[float]) -> str:
    arr = mx.array(vec, dtype=mx.float32)
    return base64.b64encode(arr.tobytes()).decode("ascii")


@app.on_event("startup")
def startup_event() -> None:
    logger.info("Server startup: initializing model")
    _load_model()
    logger.info("Startup complete")


@app.get("/health")
def health() -> Dict[str, str]:
    logger.debug("Health check requested")
    return {"status": "ok", "model": DEFAULT_MODEL}


@app.post("/v1/embeddings", response_model=EmbeddingsResponse)
def embeddings(req: EmbeddingsRequest) -> EmbeddingsResponse:
    if req.model != DEFAULT_MODEL:
        logger.warning("Rejected request for unsupported model '%s'", req.model)
        raise HTTPException(
            status_code=400,
            detail=f"This server only serves model '{DEFAULT_MODEL}'.",
        )

    batch = _normalize_batch(req.input)
    multimodal_items = sum(
        1
        for item in batch
        if item.get("image") is not None or item.get("video") is not None
    )

    logger.info(
        "Embedding request: items=%d multimodal_items=%d encoding=%s dimensions=%s user=%s",
        len(batch),
        multimodal_items,
        req.encoding_format,
        req.dimensions,
        req.user,
    )

    if req.dimensions is not None and not (1 <= req.dimensions <= 2048):
        logger.warning("Rejected request: invalid dimensions=%s", req.dimensions)
        raise HTTPException(status_code=400, detail="dimensions must be in range [1, 2048]")

    model, processor = _load_model()

    try:
        started_at = time.perf_counter()
        with _model_lock:
            embeds = model.process(batch, processor=processor)
            mx.eval(embeds)
            vectors = embeds.tolist()
        elapsed_ms = (time.perf_counter() - started_at) * 1000
        dims = len(vectors[0]) if vectors else 0
        logger.info(
            "Embedding completed: items=%d dims=%d latency_ms=%.1f",
            len(vectors),
            dims,
            elapsed_ms,
        )
    except Exception as exc:
        logger.exception("Embedding failed")
        raise HTTPException(status_code=500, detail=f"Embedding failed: {exc}") from exc

    if req.dimensions is not None:
        vectors = [vec[: req.dimensions] for vec in vectors]

    data: List[EmbeddingData] = []
    for idx, vec in enumerate(vectors):
        if req.encoding_format == "base64":
            embedding_value: Union[List[float], str] = _to_base64_float32(vec)
        else:
            embedding_value = vec
        data.append(EmbeddingData(index=idx, embedding=embedding_value))

    logger.debug("Returning %d embeddings", len(data))
    return EmbeddingsResponse(model=DEFAULT_MODEL, data=data, usage=Usage())
