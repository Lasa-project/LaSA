import base64
import json
import os
import re
import sys

from openai import OpenAI

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def get_client(base_url=None, api_key=None, api_key_env="OPENAI_API_KEY", base_url_env="OPENAI_BASE_URL"):
    if api_key is None:
        api_key = os.environ.get(api_key_env, "EMPTY")
    if base_url is None:
        base_url = os.environ.get(base_url_env, DEFAULT_BASE_URL)
    return OpenAI(api_key=api_key, base_url=base_url)


def encode_video_base64(video_path):
    with open(video_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def text_completion(client, model, prompt, temperature=0.6, top_p=0.9, system=None):
    messages = []
    if system is not None:
        messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
    messages.append(
        {
            "role": "user",
            "content": [{"type": "text", "text": prompt}],
        }
    )
    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        top_p=top_p,
    )
    return completion.model_dump()


def video_completion(client, model, prompt, base64_video, temperature=0.6, top_p=0.9, system=None):
    messages = []
    if system is not None:
        messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
    messages.append(
        {
            "role": "user",
            "content": [
                {
                    "type": "video_url",
                    "video_url": {"url": f"data:video/mp4;base64,{base64_video}"},
                },
                {"type": "text", "text": prompt},
            ],
        }
    )
    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        top_p=top_p,
    )
    return completion.model_dump()


def get_completion_content(completion):
    return completion["choices"][0]["message"]["content"]


def extract_last_json_block(text):
    if not text:
        return None
    stack = []
    start_idx = None
    blocks = []
    for i, ch in enumerate(text):
        if ch == "{":
            if not stack:
                start_idx = i
            stack.append(ch)
        elif ch == "}":
            if stack:
                stack.pop()
                if not stack and start_idx is not None:
                    blocks.append(text[start_idx : i + 1])
                    start_idx = None
    return blocks[-1] if blocks else None


def extract_json_from_text(text):
    if not text:
        return None
    cleaned = text.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            pass
    block = extract_last_json_block(cleaned)
    if block:
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            pass
    return None


def extract_field_from_text(text, field):
    parsed = extract_json_from_text(text)
    if isinstance(parsed, dict) and field in parsed:
        return parsed[field]
    if not text:
        return None
    patterns = [
        fr'"{field}"\s*:\s*"([^"]+)"',
        fr"'{field}'\s*:\s*'([^']+)'",
        fr"{field}\s*:\s*\"([^\"]+)\"",
        fr"{field}\s*:\s*([^,\}}]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()
    return None


def read_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def append_jsonl(path, record):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def record_key(record):
    for key in ("id", "name", "video_id", "video_name", "video", "key"):
        if key in record and record[key] not in (None, ""):
            return str(record[key])
    return None
