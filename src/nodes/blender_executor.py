"""Blender Executor node for the LangGraph agent."""

import logging
from src.state import AgentState
from src.blender_mcp_client import get_client, reset_client

logger = logging.getLogger(__name__)


def blender_executor_node(state: AgentState) -> AgentState:
    """
    Execute the tool plan using Blender MCP client.

    On the first pass (repair_count == 0), resets the client and starts fresh.
    On repair passes (repair_count > 0), appends to the existing executed_actions
    so the Blender scene is extended rather than replaced.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with executed actions
    """
    logger.info("="*60)
    logger.info("BLENDER EXECUTOR NODE - START")
    logger.info("="*60)
    
    tool_plan = state.get("tool_plan") or []
    mock_mode = state["mock_mode"]
    repair_count = state.get("repair_count", 0)
    is_repair_pass = repair_count > 0

    logger.info(f"Mock mode: {mock_mode}")
    logger.info(f"Tool plan has {len(tool_plan)} actions to execute")
    logger.info(f"Repair pass: {is_repair_pass} (repair_count={repair_count})")

    if is_repair_pass:
        # Reuse existing client (preserves Blender scene state in real mode)
        logger.info("Repair pass — reusing existing Blender MCP client.")
        client = get_client(mock_mode=mock_mode)
    else:
        # First pass — reset client for a clean start
        logger.info("Initial pass — resetting Blender MCP client.")
        reset_client()
        client = get_client(mock_mode=mock_mode)

    # Connect to Blender
    logger.info("Connecting to Blender...")
    connection_result = client.connect()
    logger.info(f"Connection result: {connection_result}")

    # On repair pass, accumulate on top of previous executed_actions
    if is_repair_pass:
        executed_actions = list(state.get("executed_actions") or [])
    else:
        executed_actions = []

    # Execute each action in the tool plan
    logger.info("Executing tool plan actions...")
    for i, action in enumerate(tool_plan):
        logger.info(f"Executing action {i+1}/{len(tool_plan)}")
        tool_name = action.get("tool_name")
        logger.debug(f"Tool name: {tool_name}")
        logger.debug(f"Action details: {action}")
        
        if tool_name == "run_blender_python":
            code = action.get("arguments", {}).get("code", "")
            logger.info(f"Executing Python code ({len(code)} characters)")
            result = client.run_python_in_blender(code)
        else:
            logger.info(f"Executing tool: {tool_name}")
            result = client.execute_action(action)
        
        logger.info(f"Action {i+1} result: {result}")
        executed_actions.append({
            "action": action,
            "result": result
        })
    
    logger.info(f"Total executed actions after this pass: {len(executed_actions)}")
    state["executed_actions"] = executed_actions
    
    logger.info("BLENDER EXECUTOR NODE - END")
    logger.info("="*60)
    
    return state
