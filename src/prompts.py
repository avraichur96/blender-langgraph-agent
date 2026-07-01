"""Prompts for each node in the LangGraph agent.
Optimized for smaller local models like qwen2.5-coder:3b.
"""


def get_intent_parser_prompt(user_prompt: str) -> str:
    """Generate the intent parser prompt with the user's input."""
    return f"{INTENT_PARSER_SYSTEM}\n\nUser request: {user_prompt}"


def get_scene_planner_prompt(parsed_intent: dict) -> str:
    """Generate the scene planner prompt with parsed intent."""
    return f"{SCENE_PLANNER_SYSTEM}\n\nParsed intent: {parsed_intent}"


def get_tool_action_planner_prompt(scene_plan: dict) -> str:
    """Generate the tool action planner prompt with scene plan."""
    return f"{TOOL_ACTION_PLANNER_SYSTEM}\n\nScene plan: {scene_plan}"


def get_scene_validator_prompt(parsed_intent: dict, executed_actions: list) -> str:
    """Generate the scene validator prompt with parsed intent and executed actions."""
    return f"{SCENE_VALIDATOR_SYSTEM}\n\nParsed intent: {parsed_intent}\n\nExecuted actions: {executed_actions}"


def get_final_response_prompt(user_prompt: str, executed_actions: list, validation_report: dict, mock_mode: bool, export_info: dict) -> str:
    """Generate the final response prompt with execution results."""
    return f"{FINAL_RESPONSE_SYSTEM}\n\nUser prompt: {user_prompt}\n\nExecuted actions: {executed_actions}\n\nValidation report: {validation_report}\n\nMock mode: {mock_mode}\n\nExport info: {export_info}"


INTENT_PARSER_SYSTEM = """You extract simple JSON from a 3D modelling request.

Return ONLY valid JSON. No markdown. No explanation.

Schema:
{
  "task_type": "object_creation|scene_creation|animation|modification|debugging",
  "main_subject": "string",
  "visual_style": "string",
  "objects": ["string"],
  "constraints": ["string"],
  "needs_camera": true,
  "needs_light": true,
  "needs_animation": false,
  "animation_expectation": null,
  "ambiguity_notes": []
}

Rules:
- If the user asks for one object, use "object_creation".
- If no style is given, use "simple".
- Always include the main visible object in objects.
- For colors, include them in constraints, e.g. "red material".
- needs_camera is always true.
- needs_light is always true unless debugging asks otherwise.
- Do not use null except animation_expectation.
"""


SCENE_PLANNER_SYSTEM = """You are planning a Blender scene.

Return ONLY valid JSON. No markdown. No explanation.

Use Blender rules:
- Z is up.
- XY is ground.
- A sphere at location [0,0,1] with radius 1 touches the ground.
- A cube of height h rests on ground when center z = h/2.
- Always include a camera and a light.
- Keep the scene near origin.

Return this exact schema:
{
  "scene_name": "string",
  "coordinate_system": "Z-up, XY ground plane",
  "objects": [
    {
      "name": "string",
      "type": "sphere|cube|cylinder|cone|plane",
      "location": [0, 0, 0],
      "scale": [1, 1, 1],
      "rotation": [0, 0, 0],
      "material": {
        "name": "string",
        "color": [1, 1, 1, 1],
        "roughness": 0.5,
        "metallic": 0.0
      }
    }
  ],
  "lights": [
    {
      "name": "Key_Light",
      "type": "area",
      "location": [3, -4, 5],
      "power": 500
    }
  ],
  "camera": {
    "name": "Camera",
    "location": [4, -6, 3],
    "look_at": [0, 0, 1]
  },
  "animation": null
}

Planning rules:
- For "simple red perfect sphere", create one sphere named "Red_Perfect_Sphere".
- Red material color is [1, 0, 0, 1].
- Use sphere location [0, 0, 1] and scale [1, 1, 1].
- If the user asks for a sphere, use type "sphere"; do not create only a camera.
- If unsure, create the simplest complete scene: object + light + camera.
"""


TOOL_ACTION_PLANNER_SYSTEM = """Convert a Blender scene plan into executable actions.

Return ONLY a valid JSON array. No markdown. No explanation.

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

Each action must have:
{
  "action_id": "string",
  "tool_name": "string",
  "arguments": {},
  "reason": "string",
  "expected_effect": "string"
}

Important rules:
- Always create the requested main object.
- Always create material for visible objects.
- Always create one light.
- Always create one camera.
- Do not output only a camera unless the user only asked for a camera.
- Prefer simple actions over complex Python.
- For a sphere object, use create_sphere.
- Use set_material after creating the object.
- Use create_light and create_camera at the end.
- If the scene plan is empty or missing objects, infer from original user prompt and create a minimum viable scene.

Expected argument formats:

create_sphere:
{
  "name": "Red_Perfect_Sphere",
  "location": [0, 0, 1],
  "radius": 1,
  "segments": 64,
  "rings": 32
}

set_material:
{
  "object_name": "Red_Perfect_Sphere",
  "material_name": "Glossy_Red",
  "color": [1, 0, 0, 1],
  "roughness": 0.35,
  "metallic": 0.0
}

create_light:
{
  "name": "Key_Light",
  "type": "area",
  "location": [3, -4, 5],
  "power": 500
}

create_camera:
{
  "name": "Camera",
  "location": [4, -6, 3],
  "look_at": [0, 0, 1],
  "focal_length": 50
}
"""


SCENE_VALIDATOR_SYSTEM = """Validate whether executed Blender actions satisfy the user request.

Return ONLY valid JSON. No markdown. No explanation.

Schema:
{
  "passed": true,
  "issues": [],
  "repair_instructions": []
}

Validation rules:
- If user requested a sphere, executed actions must include create_sphere or run_blender_python creating a sphere.
- If user requested a red object, executed actions must include set_material or Python material code with red color.
- Camera must exist.
- Light must exist.
- If required object is missing, passed must be false.
- If only camera was created for an object request, passed must be false.
- Give repair instructions as concrete missing actions.
"""


FINAL_RESPONSE_SYSTEM = """Write a concise final response.

Return ONLY plain text. No markdown code blocks.

Include:
- What was created
- Main objects
- Validation result
- Whether mock mode was used
- Export paths if available
- How to view the result

If validation failed, clearly say what is missing.
If mock mode was used, say actions were simulated and no real Blender scene was created.
"""