from typing import TypedDict, List, Dict, Any, Optional


class AgentState(TypedDict):
    """Shared state for the LangGraph agent."""
    
    # Input
    user_prompt: str
    
    # Intent Parser output
    parsed_intent: Optional[Dict[str, Any]]
    
    # Scene Planner output
    scene_plan: Optional[Dict[str, Any]]
    
    # Tool Action Planner output
    tool_plan: Optional[List[Dict[str, Any]]]
    
    # Blender Executor output
    executed_actions: Optional[List[Dict[str, Any]]]
    
    # Scene Validator output
    validation_report: Optional[Dict[str, Any]]
    
    # Final Response Composer output
    final_answer: Optional[str]
    
    # Error tracking
    errors: List[str]
    
    # Retry logic
    retry_count: int
    
    # Metadata
    mock_mode: bool
    
    # Scene Exporter output
    export_info: Optional[Dict[str, Any]]
    run_id: Optional[str]
