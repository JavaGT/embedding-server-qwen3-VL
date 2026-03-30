# Qwen3-VL Embedding Server (MLX)

OpenAI-style embedding server powered by `mlx-embeddings` using:
- Interface: `https://github.com/Blaizzy/mlx-embeddings`
- Model: `Qwen/Qwen3-VL-Embedding-2B`

## Endpoints

- `GET /health`
- `POST /v1/embeddings`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Example: text embedding

```bash
curl -X POST http://localhost:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3-VL-Embedding-2B",
    "input": "A woman playing with her dog on a beach at sunset.",
    "encoding_format": "float"
  }'
```

## Example: multimodal embedding (text + image)

```bash
curl -X POST http://localhost:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3-VL-Embedding-2B",
    "input": [
      {
        "text": "A woman playing with her dog on a beach at sunset.",
        "instruction": "Retrieve images or text relevant to the user query."
      },
      {
        "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"
      },
      {
        "text": "A woman shares a joyful moment with her golden retriever.",
        "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"
      }
    ]
  }'
```

## Request schema

`/v1/embeddings` accepts:
- `model`: must be `Qwen/Qwen3-VL-Embedding-2B`
- `input`: string, object, or list of either
- `encoding_format`: `float` or `base64`
- `dimensions`: optional integer in range `[1, 2048]`

Input object supports:
- `text`
- `image` (URL or local path)
- `instruction`
- `video`
- `fps`
- `max_frames`

The response follows OpenAI-style embedding format:
- `object: "list"`
- `data: [{ object: "embedding", index, embedding }]`
- `model`
- `usage`
