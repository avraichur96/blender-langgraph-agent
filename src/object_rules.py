"""Deterministic object validators for well-known 3D object families."""

from typing import Any, Dict, List

_REQUIRED_PARTS: Dict[str, List[str]] = {
    "car": [
        "Car_Body",
        "Car_Cabin",
        "Wheel_FL",
        "Wheel_FR",
        "Wheel_BL",
        "Wheel_BR",
        "Key_Light",
        "Camera",
    ],
    "chair": [
        "Chair_Seat",
        "Chair_Backrest",
        "Leg_FL",
        "Leg_FR",
        "Leg_BL",
        "Leg_BR",
        "Key_Light",
        "Camera",
    ],
    "table": [
        "Table_Top",
        "Leg_FL",
        "Leg_FR",
        "Leg_BL",
        "Leg_BR",
        "Key_Light",
        "Camera",
    ],
    "robot": [
        "Robot_Torso",
        "Robot_Head",
        "Arm_L",
        "Arm_R",
        "Leg_L",
        "Leg_R",
        "Key_Light",
        "Camera",
    ],
}

_FAMILY_KEYWORDS: Dict[str, List[str]] = {
    "car": ["car", "vehicle", "automobile", "truck", "van", "sports car"],
    "chair": ["chair", "seat", "stool", "armchair"],
    "table": ["table", "desk", "workbench", "counter"],
    "robot": ["robot", "android", "humanoid", "mech"],
}


def infer_object_family(parsed_intent: Dict[str, Any], user_prompt: str) -> str:
    """
    Infer the object family from parsed intent and user prompt text.

    Returns one of the known family keys or 'unknown'.
    """
    haystack = user_prompt.lower()
    main_subject = (parsed_intent or {}).get("main_subject", "").lower()
    objects_list = " ".join((parsed_intent or {}).get("objects", [])).lower()
    full_text = f"{haystack} {main_subject} {objects_list}"

    for family, keywords in _FAMILY_KEYWORDS.items():
        if any(kw in full_text for kw in keywords):
            return family

    return "unknown"


def required_parts_for_object_family(family: str) -> List[str]:
    """Return the list of required object names for the given family."""
    return list(_REQUIRED_PARTS.get(family, []))


def validate_executed_actions_for_family(
    family: str,
    executed_actions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Deterministically check whether the executed actions created
    the required parts for the given object family.

    Returns:
      {
        "passed": bool,
        "family": str,
        "missing_required_parts": [str],
        "repair_instructions": [str],
      }
    """
    required = required_parts_for_object_family(family)

    if not required:
        return {
            "passed": True,
            "family": family,
            "missing_required_parts": [],
            "repair_instructions": [],
        }

    created_names: set[str] = set()
    for entry in (executed_actions or []):
        action = entry.get("action", {})
        args = action.get("arguments", {})
        name = args.get("name") or args.get("object_name")
        if name:
            created_names.add(name)

    missing = [p for p in required if p not in created_names]
    passed = len(missing) == 0

    repair_instructions: List[str] = []
    if missing:
        repair_instructions.append(
            f"Create missing required {family} parts: {', '.join(missing)}."
        )

    return {
        "passed": passed,
        "family": family,
        "missing_required_parts": missing,
        "repair_instructions": repair_instructions,
    }
