"""Tool Action Planner node for the LangGraph agent."""

import logging
from src.state import AgentState
from src.llm import invoke_llm
from src.prompts import get_tool_action_planner_prompt
from src.utils.json_utils import safe_json_loads

logger = logging.getLogger(__name__)


def tool_action_planner_node(state: AgentState) -> AgentState:
    """
    Convert the scene plan into executable Blender MCP actions.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with tool plan
    """
    logger.info("="*60)
    logger.info("TOOL ACTION PLANNER NODE - START")
    logger.info("="*60)
    
    scene_plan = state["scene_plan"]
    logger.info(f"Scene plan: {scene_plan}")
    
    # Generate prompt and invoke LLM
    logger.info("Generating tool action planner prompt...")
    prompt = get_tool_action_planner_prompt(scene_plan)
    logger.info("Invoking LLM for tool action planning...")
    response = invoke_llm(prompt, f"Scene plan: {scene_plan}")
    logger.info(f"LLM response received. Length: {len(response)} characters")
    logger.debug(f"LLM raw response: {response[:500]}...")
    
    # Parse JSON response (expecting an array)
    logger.info("Parsing JSON response...")
    tool_plan = safe_json_loads(response, default=[])
    logger.info(f"Parsed tool plan with {len(tool_plan)} actions")
    
    # Validate that we got a reasonable tool plan
    if not tool_plan or not isinstance(tool_plan, list):
        logger.warning("Failed to parse tool plan, using fallback")
        tool_plan = []
        state["errors"].append(f"Tool action planning failed. Raw response: {response}")
        logger.error(f"Tool action planning error added to state")
    else:
        logger.info(f"Tool plan parsed successfully with {len(tool_plan)} actions")
        for i, action in enumerate(tool_plan):
            logger.debug(f"Action {i}: {action}")
    
    state["tool_plan"] = tool_plan
    
    logger.info("TOOL ACTION PLANNER NODE - END")
    logger.info("="*60)
    
    return state
