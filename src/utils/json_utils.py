import json
import re
from typing import Any, Optional


def extract_json(text: str) -> Optional[Any]:
    """
    Extract JSON from LLM output, handling markdown fences and extra text.
    
    Args:
        text: Raw LLM output that may contain JSON
        
    Returns:
        Parsed JSON object or None if parsing fails
    """
    # Try to parse as-is first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Remove markdown code fences
    text = text.strip()
    
    # Remove ```json and ``` fences
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    
    if text.endswith("```"):
        text = text[:-3]
    
    text = text.strip()
    
    # Try parsing again
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Try to find JSON object boundaries
    # Look for first { and last }
    obj_start = text.find("{")
    obj_end = text.rfind("}")
    
    if obj_start != -1 and obj_end != -1 and obj_end > obj_start:
        json_str = text[obj_start:obj_end + 1]
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass
    
    # Try to find JSON array boundaries
    arr_start = text.find("[")
    arr_end = text.rfind("]")
    
    if arr_start != -1 and arr_end != -1 and arr_end > arr_start:
        json_str = text[arr_start:arr_end + 1]
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass
    
    return None


def safe_json_loads(text: str, default: Any = None) -> Any:
    """
    Safely parse JSON with a fallback default value.
    
    Args:
        text: String to parse as JSON
        default: Default value if parsing fails
        
    Returns:
        Parsed JSON or default value
    """
    result = extract_json(text)
    return result if result is not None else default
