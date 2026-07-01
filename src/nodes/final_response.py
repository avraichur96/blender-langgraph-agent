"""Final Response Composer node for the LangGraph agent."""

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
    executed_actions = state["executed_actions"]
    validation_report = state["validation_report"]
    mock_mode = state["mock_mode"]
    export_info = state["export_info"]
    
    logger.info(f"User prompt: {user_prompt}")
    logger.info(f"Number of executed actions: {len(executed_actions)}")
    logger.info(f"Mock mode: {mock_mode}")
    logger.info(f"Export info: {export_info}")
    
    # Generate prompt and invoke LLM
    logger.info("Generating final response prompt...")
    prompt = get_final_response_prompt(user_prompt, executed_actions, validation_report, mock_mode, export_info)
    logger.info("Invoking LLM for final response...")
    response = invoke_llm(prompt, "")
    logger.info(f"LLM response received. Length: {len(response)} characters")
    logger.debug(f"LLM raw response: {response[:500]}...")
    
    state["final_answer"] = response
    logger.info("Final answer generated")
    
    logger.info("FINAL RESPONSE NODE - END")
    logger.info("="*60)
    
    return state
