"""Vision critic utilities: model availability checks and multimodal inference."""

import base64
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import requests

from src.config import settings

logger = logging.getLogger(__name__)

VISION_FALLBACK_PRIORITY: List[str] = [
    "qwen3-vl",       # preferred: best multimodal understanding
    "qwen2.5vl:7b",   # first fallback: solid 7B vision model
    "qwen2.5vl:3b",   # second fallback: lighter weight
    "gemma3:4b",      # last resort: no native image support in all versions
]

_FAILURE_REPORT: Dict[str, Any] = {
    "looks_like_requested_object": False,
    "score": 0,
    "visual_summary": "Vision critic failed or was unavailable.",
    "missing_parts": [],
    "wrong_parts": [],
    "scale_or_position_issues": [],
    "camera_or_lighting_issues": [],
    "repair_instructions": [],
    "pass_conditions": [],
    "error": "",
}


def image_to_base64(image_path: str) -> str:
    """Read an image file and return its base64-encoded string."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def check_ollama_model_available(model_name: str) -> Dict[str, Any]:
    """
    Check whether an Ollama model is available locally.

    Returns a dict with keys:
      available (bool), model (str), error (str|None)
    """
    try:
        response = requests.get(
            f"{settings.ollama_base_url}/api/tags",
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()
        installed = [m.get("name", "") for m in data.get("models", [])]
        available = any(
            m == model_name or m.startswith(model_name + ":")
            for m in installed
        )
        if available:
            return {"available": True, "model": model_name, "error": None}
        else:
            return {
                "available": False,
                "model": model_name,
                "error": (
                    f"Vision model '{model_name}' is not available locally. "
                    f"Run `ollama pull {model_name}` or choose another installed "
                    f"vision model such as qwen2.5vl:7b."
                ),
            }
    except Exception as exc:
        return {
            "available": False,
            "model": model_name,
            "error": f"Could not reach Ollama API to check model availability: {exc}",
        }


def choose_available_vision_model(
    preferred_model: str,
    auto_fallback: bool,
) -> Dict[str, Any]:
    """
    Determine the vision model to use.

    If preferred_model is available, return it.
    If auto_fallback is True, walk the VISION_FALLBACK_PRIORITY list.
    Otherwise return an error dict.

    Returns:
      {"model": str, "available": bool, "error": str|None}
    """
    check = check_ollama_model_available(preferred_model)
    if check["available"]:
        return {"model": preferred_model, "available": True, "error": None}

    if not auto_fallback:
        return {
            "model": preferred_model,
            "available": False,
            "error": check["error"],
        }

    for fallback in VISION_FALLBACK_PRIORITY:
        if fallback == preferred_model:
            continue
        fb_check = check_ollama_model_available(fallback)
        if fb_check["available"]:
            logger.info(
                "Vision model '%s' unavailable; auto-falling back to '%s'.",
                preferred_model,
                fallback,
            )
            return {"model": fallback, "available": True, "error": None}

    return {
        "model": preferred_model,
        "available": False,
        "error": (
            f"Vision model '{preferred_model}' is not available and no fallback "
            f"models were found locally. Install one with: "
            + " | ".join(f"`ollama pull {m}`" for m in VISION_FALLBACK_PRIORITY)
        ),
    }


def invoke_vision_model(
    user_prompt: str,
    image_path: str,
    executed_actions: List[Dict[str, Any]],
    parsed_intent: Dict[str, Any],
    model_name: str,
) -> Dict[str, Any]:
    """
    Send the preview image and context to the vision model via Ollama's chat API.

    Returns a parsed vision report dict, or a structured failure dict on error.
    """
    if not Path(image_path).exists():
        err = f"Preview image not found at: {image_path}"
        logger.error(err)
        report = dict(_FAILURE_REPORT)
        report["error"] = err
        return report

    try:
        image_b64 = image_to_base64(image_path)
    except Exception as exc:
        report = dict(_FAILURE_REPORT)
        report["error"] = f"Failed to read preview image: {exc}"
        return report

    actions_summary = json.dumps(
        [
            {
                "tool_name": a.get("action", {}).get("tool_name"),
                "name": a.get("action", {}).get("arguments", {}).get("name")
                or a.get("action", {}).get("arguments", {}).get("object_name"),
            }
            for a in (executed_actions or [])
        ],
        indent=2,
    )

    prompt_text = f"""You are a strict visual validator for Blender-generated 3D scenes.

You will receive:
1. The original user request.
2. A rendered preview image of the Blender scene.
3. The parsed intent.
4. The executed action list.

Your job is to decide whether the image visually satisfies the request.

Return ONLY valid JSON. No markdown. No explanation.

Schema:
{{
  "looks_like_requested_object": true,
  "score": 0,
  "visual_summary": "string",
  "missing_parts": ["string"],
  "wrong_parts": ["string"],
  "scale_or_position_issues": ["string"],
  "camera_or_lighting_issues": ["string"],
  "repair_instructions": ["string"],
  "pass_conditions": ["string"]
}}

Scoring:
0 = completely wrong
1 = barely related
2 = some correct primitives but not recognizable
3 = recognizable but missing important parts
4 = mostly correct
5 = clearly satisfies the request

Strict visual rules:
- For a car, require an elongated body, cabin/top structure, four wheels, and clear vehicle proportions.
- If the render is just a cube, cylinder, and sphere mixture, score at most 2.
- If fewer than four wheels are visible or implied for a car, score at most 3.
- For a chair, require seat, backrest, and legs.
- For a table, require tabletop and legs.
- For a robot, require head/body/limbs.
- For a room, require floor/walls plus the requested furniture or objects.
- If the image is blank, too dark, overexposed, or camera is not framing the object, report camera_or_lighting_issues.
- Be concrete. Say what to add, remove, resize, rotate, recolor, or reposition.
- Do not say vague things like "make it better."
- Do not write Blender code.
- Do not propose abstract art changes unless the user asked for abstract style.

Scene-understanding emphasis:
- Judge the rendered image, not the action list alone.
- Check whether the shape silhouette matches the requested object.
- Check whether major visible parts are present.
- Check whether the object proportions are plausible.
- Check whether spatial arrangement makes sense.
- Check whether camera and lighting make the result inspectable.

Original user request: {user_prompt}

Parsed intent: {json.dumps(parsed_intent, indent=2)}

Executed actions summary:
{actions_summary}
"""

    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": prompt_text,
                "images": [image_b64],
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0,
            "top_p": 1,
        },
    }

    try:
        response = requests.post(
            f"{settings.ollama_base_url}/api/chat",
            json=payload,
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
        raw_content = data.get("message", {}).get("content", "")
        return parse_vision_json(raw_content)
    except requests.exceptions.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else "unknown"
        err = f"Vision model HTTP error {status_code}: {exc}"
        if exc.response is not None:
            try:
                body = exc.response.json()
                err += f" — {body.get('error', '')}"
            except Exception:
                pass
        logger.error(err)
        report = dict(_FAILURE_REPORT)
        report["error"] = err
        return report
    except Exception as exc:
        err = f"Vision model invocation failed: {exc}"
        logger.error(err)
        report = dict(_FAILURE_REPORT)
        report["error"] = err
        return report


def parse_vision_json(raw_response: str) -> Dict[str, Any]:
    """
    Parse the JSON output from the vision model response.

    Handles markdown fences and leading/trailing text.
    Falls back to a structured failure dict if parsing fails.
    """
    text = raw_response.strip()

    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    obj_start = text.find("{")
    obj_end = text.rfind("}")
    if obj_start != -1 and obj_end != -1 and obj_end > obj_start:
        try:
            parsed = json.loads(text[obj_start : obj_end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    report = dict(_FAILURE_REPORT)
    report["error"] = f"Failed to parse vision model JSON. Raw: {raw_response[:500]}"
    return report
