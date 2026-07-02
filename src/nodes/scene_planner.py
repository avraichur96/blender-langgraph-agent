"""Scene Planner node for the LangGraph agent."""

import logging
from src.state import AgentState
from src.llm import invoke_llm
from src.prompts import get_scene_planner_prompt
from src.utils.json_utils import safe_json_loads

logger = logging.getLogger(__name__)


def scene_planner_node(state: AgentState) -> AgentState:
    """
    Create a detailed scene construction plan based on parsed intent.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with scene plan
    """
    logger.info("="*60)
    logger.info("SCENE PLANNER NODE - START")
    logger.info("="*60)
    
    parsed_intent = state["parsed_intent"]
    logger.info(f"Parsed intent: {parsed_intent}")
    
    # Generate prompt and invoke LLM
    logger.info("Generating scene planner prompt...")
    prompt = get_scene_planner_prompt(parsed_intent)
    logger.info("Invoking LLM for scene planning...")
    response = invoke_llm(prompt, f"Parsed intent: {parsed_intent}")
    logger.info(f"LLM response received. Length: {len(response)} characters")
    logger.info(f"LLM raw response: {response[:500]}...")
    
    # Parse JSON response
    logger.info("Parsing JSON response...")
    scene_plan = safe_json_loads(response, default={})
    logger.info(f"Parsed scene plan: {scene_plan}")
    
    # Validate that we got a reasonable scene plan
    if not scene_plan or not isinstance(scene_plan, dict):
        logger.warning("Failed to parse scene plan, using fallback")
        scene_plan = {
            "coordinate_system": "Z-up, XY ground plane",
            "object_decomposition": [],
            "primitive_shapes": [],
            "object_hierarchy": [],
            "transforms": [],
            "materials": [],
            "lighting": [],
            "camera": {},
            "animation": None
        }
        state["errors"].append(f"Scene planning failed. Raw response: {response}")
        logger.error(f"Scene planning error added to state")
    else:
        logger.info("Scene plan parsed successfully")
    
    state["scene_plan"] = scene_plan
    
    logger.info("SCENE PLANNER NODE - END")
    logger.info("="*60)
    
    return state
