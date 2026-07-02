"""Intent Parser node for the LangGraph agent."""

import logging
from src.state import AgentState
from src.llm import invoke_llm
from src.prompts import get_intent_parser_prompt
from src.utils.json_utils import safe_json_loads

logger = logging.getLogger(__name__)


def intent_parser_node(state: AgentState) -> AgentState:
    """
    Parse the user's intent from their natural language prompt.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with parsed intent
    """
    logger.info("="*60)
    logger.info("INTENT PARSER NODE - START")
    logger.info("="*60)
    
    user_prompt = state["user_prompt"]
    logger.info(f"User prompt: {user_prompt}")
    
    # Generate prompt and invoke LLM
    logger.info("Generating intent parser prompt...")
    prompt = get_intent_parser_prompt(user_prompt)
    logger.info("Invoking LLM for intent parsing...")
    response = invoke_llm(prompt, user_prompt)
    logger.info(f"LLM response received. Length: {len(response)} characters")
    logger.debug(f"LLM raw response: {response[:500]}...")
    
    # Parse JSON response
    logger.info("Parsing JSON response...")
    parsed_intent = safe_json_loads(response, default={})
    logger.info(f"Parsed intent: {parsed_intent}")
    
    # Validate that we got a reasonable intent
    if not parsed_intent or not isinstance(parsed_intent, dict):
        logger.warning("Failed to parse intent, using fallback")
        parsed_intent = {
            "task_type": "object_creation",
            "main_subject": "unknown",
            "visual_style": "unknown",
            "objects": [],
            "constraints": [],
            "camera_expectation": "default camera",
            "lighting_expectation": "default lighting",
            "animation_expectation": None,
            "ambiguity_notes": ["Failed to parse intent properly"]
        }
        state["errors"].append(f"Intent parsing failed. Raw response: {response}")
        logger.error(f"Intent parsing error added to state")
    else:
        logger.info("Intent parsed successfully")
    
    state["parsed_intent"] = parsed_intent
    
    logger.info("INTENT PARSER NODE - END")
    logger.info("="*60)
    
    return state
