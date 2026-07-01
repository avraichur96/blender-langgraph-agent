"""LangGraph StateGraph definition for the Blender agent."""

from typing import Literal
from langgraph.graph import StateGraph, END
from src.state import AgentState

# Import all node functions
from src.nodes.intent_parser import intent_parser_node
from src.nodes.scene_planner import scene_planner_node
from src.nodes.tool_action_planner import tool_action_planner_node
from src.nodes.blender_executor import blender_executor_node
from src.nodes.scene_validator import scene_validator_node
from src.nodes.scene_exporter import scene_exporter_node
from src.nodes.final_response import final_response_node


def should_retry(state: AgentState) -> Literal["tool_action_planner", "scene_exporter"]:
    """
    Determine whether to retry tool action planning or proceed to scene export.
    
    Args:
        state: Current agent state
        
    Returns:
        Next node name
    """
    validation_report = state["validation_report"]
    retry_count = state["retry_count"]
    
    # Check if validation failed and we haven't exceeded retry limit
    if validation_report and not validation_report.get("passed", True) and retry_count < 1:
        return "tool_action_planner"
    
    # Otherwise proceed to scene export
    return "scene_exporter"


def create_graph() -> StateGraph:
    """
    Create the LangGraph StateGraph for the Blender agent.
    
    Returns:
        Compiled StateGraph
    """
    # Create the graph
    graph = StateGraph(AgentState)
    
    # Add all nodes
    graph.add_node("intent_parser", intent_parser_node)
    graph.add_node("scene_planner", scene_planner_node)
    graph.add_node("tool_action_planner", tool_action_planner_node)
    graph.add_node("blender_executor", blender_executor_node)
    graph.add_node("scene_validator", scene_validator_node)
    graph.add_node("scene_exporter", scene_exporter_node)
    graph.add_node("final_response", final_response_node)
    
    # Define the edges (linear flow)
    graph.set_entry_point("intent_parser")
    graph.add_edge("intent_parser", "scene_planner")
    graph.add_edge("scene_planner", "tool_action_planner")
    graph.add_edge("tool_action_planner", "blender_executor")
    graph.add_edge("blender_executor", "scene_validator")
    
    # Add conditional edge for retry logic
    graph.add_conditional_edges(
        "scene_validator",
        should_retry,
        {
            "tool_action_planner": "tool_action_planner",
            "scene_exporter": "scene_exporter"
        }
    )
    
    # Scene export to final response
    graph.add_edge("scene_exporter", "final_response")
    
    # Final node leads to END
    graph.add_edge("final_response", END)
    
    # Compile the graph
    return graph.compile()


def run_agent(user_prompt: str, mock_mode: bool = True) -> AgentState:
    """
    Run the Blender agent with a user prompt.
    
    Args:
        user_prompt: Natural language prompt from the user
        mock_mode: Whether to run in mock mode (no actual Blender connection)
        
    Returns:
        Final agent state
    """
    # Initialize state
    initial_state: AgentState = {
        "user_prompt": user_prompt,
        "parsed_intent": None,
        "scene_plan": None,
        "tool_plan": None,
        "executed_actions": None,
        "validation_report": None,
        "final_answer": None,
        "errors": [],
        "retry_count": 0,
        "mock_mode": mock_mode,
        "export_info": None,
        "run_id": None
    }
    
    # Create and run the graph
    graph = create_graph()
    final_state = graph.invoke(initial_state)
    
    return final_state
