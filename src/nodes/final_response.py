"""Final Response Composer node for the LangGraph agent."""

import json
import logging
from src.state import AgentState
from src.llm import invoke_llm
from src.prompts import get_final_response_prompt

logger = logging.getLogger(__name__)


def final_response_node(state: AgentState) -> AgentState:
    """
    Compose a final response for the user based on executed actions and validation.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with final answer
    """
    logger.info("="*60)
    logger.info("FINAL RESPONSE NODE - START")
    logger.info("="*60)
    
    user_prompt = state["user_prompt"]
    executed_actions = state.get("executed_actions") or []
    validation_report = state.get("validation_report") or {}
    mock_mode = state["mock_mode"]
    export_info = state.get("export_info") or {}
    vision_report = state.get("vision_report") or {}
    object_rule_report = state.get("object_rule_report") or {}
    visual_score = state.get("visual_score")
    vision_model = state.get("vision_model", "")
    vision_model_error = state.get("vision_model_error", "")
    repair_count = state.get("repair_count", 0)
    repair_plan = state.get("repair_plan") or []
    final_scene_passed = state.get("final_scene_passed", False)
    enable_vision_critic = state.get("enable_vision_critic", False)

    logger.info(f"User prompt: {user_prompt}")
    logger.info(f"Number of executed actions: {len(executed_actions)}")
    logger.info(f"Mock mode: {mock_mode}")
    logger.info(f"Export info: {export_info}")
    logger.info(f"Vision score: {visual_score}, model: {vision_model}, repairs: {repair_count}")

    # Build enriched user message for the LLM
    user_message = f"""User prompt: {user_prompt}

Executed actions count: {len(executed_actions)}

Mock mode: {mock_mode}

Text/action validation report:
{json.dumps(validation_report, indent=2)}

Deterministic object rule report:
{json.dumps(object_rule_report, indent=2)}

Vision critic enabled: {enable_vision_critic}
Vision model used: {vision_model or "N/A"}
Vision model error: {vision_model_error or "None"}
Visual score: {visual_score if visual_score is not None else "N/A"}/5
Vision report:
{json.dumps(vision_report, indent=2)}

Repair iterations performed: {repair_count}
Repair plan actions: {len(repair_plan)}

Final scene passed all validators: {final_scene_passed}

Export info:
{json.dumps(export_info, indent=2)}
"""

    # Generate prompt and invoke LLM
    logger.info("Generating final response prompt...")
    prompt = get_final_response_prompt(user_prompt, executed_actions, validation_report, mock_mode, export_info)
    logger.info("Invoking LLM for final response...")
    response = invoke_llm(prompt, user_message)
    logger.info(f"LLM response received. Length: {len(response)} characters")
    logger.debug(f"LLM raw response: {response[:500]}...")
    
    state["final_answer"] = response
    logger.info("Final answer generated")
    
    logger.info("FINAL RESPONSE NODE - END")
    logger.info("="*60)
    
    return state
