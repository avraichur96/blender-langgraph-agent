"""Scene Validator node for the LangGraph agent."""

import logging
from src.state import AgentState
from src.llm import invoke_llm
from src.prompts import get_scene_validator_prompt
from src.utils.json_utils import safe_json_loads

logger = logging.getLogger(__name__)


def scene_validator_node(state: AgentState) -> AgentState:
    """
    Validate whether the executed actions satisfy the user's intent.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with validation report
    """
    logger.info("="*60)
    logger.info("SCENE VALIDATOR NODE - START")
    logger.info("="*60)
    
    parsed_intent = state["parsed_intent"]
    executed_actions = state["executed_actions"]
    logger.info(f"Parsed intent: {parsed_intent}")
    logger.info(f"Number of executed actions: {len(executed_actions)}")
    
    # Generate prompt and invoke LLM
    logger.info("Generating scene validator prompt...")
    prompt = get_scene_validator_prompt(parsed_intent, executed_actions)
    logger.info("Invoking LLM for validation...")
    response = invoke_llm(prompt, f"Parsed intent: {parsed_intent}\n\nExecuted actions: {executed_actions}")
    logger.info(f"LLM response received. Length: {len(response)} characters")
    logger.debug(f"LLM raw response: {response[:500]}...")
    
    # Parse JSON response
    logger.info("Parsing JSON response...")
    validation_report = safe_json_loads(response, default={})
    logger.info(f"Parsed validation report: {validation_report}")
    
    # Validate that we got a reasonable validation report
    if not validation_report or not isinstance(validation_report, dict):
        logger.warning("Failed to parse validation report, using fallback")
        validation_report = {
            "passed": False,
            "issues": ["Validation parsing failed"],
            "repair_instructions": ["Check executed actions manually"]
        }
        state["errors"].append(f"Validation failed. Raw response: {response}")
        logger.error(f"Validation error added to state")
    else:
        validation_passed = validation_report.get("passed", False)
        logger.info(f"Validation passed: {validation_passed}")
        if not validation_passed:
            issues = validation_report.get("issues", [])
            logger.warning(f"Validation issues: {issues}")
    
    state["validation_report"] = validation_report
    
    logger.info("SCENE VALIDATOR NODE - END")
    logger.info("="*60)
    
    return state
