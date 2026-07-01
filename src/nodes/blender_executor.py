"""Blender Executor node for the LangGraph agent."""

import logging
from src.state import AgentState
from src.blender_mcp_client import get_client, reset_client

logger = logging.getLogger(__name__)


def blender_executor_node(state: AgentState) -> AgentState:
    """
    Execute the tool plan using Blender MCP client.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with executed actions
    """
    logger.info("="*60)
    logger.info("BLENDER EXECUTOR NODE - START")
    logger.info("="*60)
    
    tool_plan = state["tool_plan"]
    mock_mode = state["mock_mode"]
    logger.info(f"Mock mode: {mock_mode}")
    logger.info(f"Tool plan has {len(tool_plan)} actions to execute")
    
    # Reset client to ensure clean state
    logger.info("Resetting Blender MCP client...")
    reset_client()
    
    # Get client with appropriate mock mode
    logger.info(f"Getting Blender MCP client (mock={mock_mode})...")
    client = get_client(mock_mode=mock_mode)
    
    # Connect to Blender
    logger.info("Connecting to Blender...")
    connection_result = client.connect()
    logger.info(f"Connection result: {connection_result}")
    
    executed_actions = []
    
    # Execute each action in the tool plan
    logger.info("Executing tool plan actions...")
    for i, action in enumerate(tool_plan):
        logger.info(f"Executing action {i+1}/{len(tool_plan)}")
        tool_name = action.get("tool_name")
        logger.debug(f"Tool name: {tool_name}")
        logger.debug(f"Action details: {action}")
        
        if tool_name == "run_blender_python":
            # Handle Python execution
            code = action.get("arguments", {}).get("code", "")
            logger.info(f"Executing Python code ({len(code)} characters)")
            result = client.run_python_in_blender(code)
        else:
            # Handle standard tool execution
            logger.info(f"Executing tool: {tool_name}")
            result = client.execute_action(action)
        
        logger.info(f"Action {i+1} result: {result}")
        executed_actions.append({
            "action": action,
            "result": result
        })
    
    logger.info(f"Executed {len(executed_actions)} actions successfully")
    state["executed_actions"] = executed_actions
    
    logger.info("BLENDER EXECUTOR NODE - END")
    logger.info("="*60)
    
    return state
