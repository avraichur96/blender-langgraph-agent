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
    
    # Scene Validator output (text/action)
    validation_report: Optional[Dict[str, Any]]
    
    # Final Response Composer output
    final_answer: Optional[str]
    
    # Error tracking
    errors: List[str]
    
    # Retry logic (legacy, kept for compat)
    retry_count: int
    
    # Metadata
    mock_mode: bool
    
    # Scene Exporter output
    export_info: Optional[Dict[str, Any]]
    run_id: Optional[str]

    # Vision critic fields
    preview_image_path: Optional[str]
    vision_report: Optional[Dict[str, Any]]
    repair_plan: Optional[List[Dict[str, Any]]]
    visual_score: Optional[int]
    repair_count: int
    max_repairs: int
    final_scene_passed: bool
    vision_model: str
    vision_model_error: Optional[str]
    enable_vision_critic: bool

    # Deterministic object rule report
    object_rule_report: Optional[Dict[str, Any]]
