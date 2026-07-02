"""Repair Planner node for the LangGraph agent."""

import json
import logging
from src.state import AgentState
from src.llm import invoke_llm
from src.utils.json_utils import safe_json_loads

logger = logging.getLogger(__name__)

REPAIR_PLANNER_SYSTEM = """You are repairing a Blender scene based on validation reports.

Return ONLY a valid JSON array of additional Blender actions. No markdown. No explanation.

Allowed tool_name values:
- create_cube
- create_sphere
- create_cylinder
- create_cone
- create_plane
- set_location
- set_rotation
- set_scale
- set_material
- create_camera
- create_light
- run_blender_python

Rules:
- Do not repeat actions that already succeeded unless you are correcting size, position, rotation, or material.
- Add missing required parts first.
- Use exact object names from repair instructions.
- For a car, ensure:
  - Car_Body exists and is elongated (scale [2.0, 1.0, 0.5] cube at z=0.5).
  - Car_Cabin exists (scale [1.2, 0.9, 0.4] cube on top of body at z=1.1).
  - Wheel_FL, Wheel_FR, Wheel_BL, Wheel_BR exist as black cylinders.
  - Wheels are rotated 90 degrees on X axis so they appear as side-facing discs.
  - Headlight_L and Headlight_R as small white spheres at front of body.
  - Camera frames the object from the front-side angle.
  - Key_Light exists.
- If the current scene is primitive soup, repair it by adding the missing car structure instead of explaining.
- Prefer simple primitive actions.
- Do not output commentary.

Expected create_cylinder wheel format:
{
  "action_id": "create_wheel_fl",
  "tool_name": "create_cylinder",
  "arguments": {
    "name": "Wheel_FL",
    "location": [0.9, -0.72, 0.42],
    "radius": 0.35,
    "depth": 0.22,
    "vertices": 32
  },
  "reason": "Add the missing front-left wheel.",
  "expected_effect": "Creates one black wheel on the car."
}

Expected set_rotation wheel format (rotate to face sideways):
{
  "action_id": "set_rotation_wheel_fl",
  "tool_name": "set_rotation",
  "arguments": {
    "name": "Wheel_FL",
    "rotation": [1.5708, 0, 0]
  },
  "reason": "Rotate wheel so it looks like a wheel on the car side.",
  "expected_effect": "Wheel cylinder faces outward correctly."
}

Expected set_material format:
{
  "action_id": "set_wheel_fl_material",
  "tool_name": "set_material",
  "arguments": {
    "object_name": "Wheel_FL",
    "material_name": "Black_Rubber",
    "color": [0.005, 0.005, 0.005, 1],
    "roughness": 0.7,
    "metallic": 0.0
  },
  "reason": "Make the wheel black.",
  "expected_effect": "Applies rubber-like material."
}
"""


def repair_planner_node(state: AgentState) -> AgentState:
    """
    Generate additional Blender actions to repair validation failures.

    Uses the text validator report, deterministic object rule report,
    and vision critic report to produce a concrete action list.
    """
    logger.info("=" * 60)
    logger.info("REPAIR PLANNER NODE - START")
    logger.info("=" * 60)

    user_prompt = state.get("user_prompt", "")
    parsed_intent = state.get("parsed_intent") or {}
    scene_plan = state.get("scene_plan") or {}
    executed_actions = state.get("executed_actions") or []
    validation_report = state.get("validation_report") or {}
    object_rule_report = state.get("object_rule_report") or {}
    vision_report = state.get("vision_report") or {}

    repair_count = state.get("repair_count", 0)

    user_message = f"""Original user request:
{user_prompt}

Parsed intent:
{json.dumps(parsed_intent, indent=2)}

Current scene plan:
{json.dumps(scene_plan, indent=2)}

Executed actions (summarised):
{json.dumps(
    [
        {
            "tool_name": a.get("action", {}).get("tool_name"),
            "name": (
                a.get("action", {}).get("arguments", {}).get("name")
                or a.get("action", {}).get("arguments", {}).get("object_name")
            ),
            "success": a.get("result", {}).get("success"),
        }
        for a in executed_actions
    ],
    indent=2,
)}

Text/action validation report:
{json.dumps(validation_report, indent=2)}

Deterministic object validation report:
{json.dumps(object_rule_report, indent=2)}

Vision critic report:
{json.dumps(vision_report, indent=2)}
"""

    logger.info("Invoking LLM for repair planning...")
    response = invoke_llm(REPAIR_PLANNER_SYSTEM, user_message)
    logger.info(f"LLM response received. Length: {len(response)} characters")
    logger.debug(f"Raw repair plan response: {response[:800]}")

    repair_plan = safe_json_loads(response, default=[])

    if not repair_plan or not isinstance(repair_plan, list):
        logger.warning("Failed to parse repair plan — using empty list.")
        repair_plan = []
        state["errors"].append(f"Repair planning failed. Raw response: {response[:300]}")
    else:
        logger.info(f"Repair plan contains {len(repair_plan)} actions.")

    state["repair_plan"] = repair_plan

    new_tool_plan = list(repair_plan)
    state["tool_plan"] = new_tool_plan

    state["repair_count"] = repair_count + 1

    logger.info(f"Repair count incremented to {state['repair_count']}")
    logger.info("REPAIR PLANNER NODE - END")
    logger.info("=" * 60)

    return state
