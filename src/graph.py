"""LangGraph StateGraph definition for the Blender agent."""

import logging
from typing import Literal
from langgraph.graph import StateGraph, END
from src.state import AgentState
from src.config import settings

# Import all node functions
from src.nodes.intent_parser import intent_parser_node
from src.nodes.scene_planner import scene_planner_node
from src.nodes.tool_action_planner import tool_action_planner_node
from src.nodes.blender_executor import blender_executor_node
from src.nodes.scene_validator import scene_validator_node
from src.nodes.scene_exporter import scene_exporter_node
from src.nodes.final_response import final_response_node
from src.nodes.vision_critic_node import vision_critic_node
from src.nodes.repair_planner import repair_planner_node
from src.object_rules import infer_object_family, validate_executed_actions_for_family

logger = logging.getLogger(__name__)


def object_rule_validator_node(state: AgentState) -> AgentState:
    """
    Deterministic object rule validator node.

    Infers the object family from the user prompt and parsed intent,
    then checks whether the executed actions created all required parts.
    """
    logger.info("=" * 60)
    logger.info("OBJECT RULE VALIDATOR NODE - START")
    logger.info("=" * 60)

    user_prompt = state.get("user_prompt", "")
    parsed_intent = state.get("parsed_intent") or {}
    executed_actions = state.get("executed_actions") or []

    family = infer_object_family(parsed_intent, user_prompt)
    logger.info(f"Inferred object family: {family}")

    report = validate_executed_actions_for_family(family, executed_actions)
    logger.info(f"Object rule report: {report}")

    state["object_rule_report"] = report

    logger.info("OBJECT RULE VALIDATOR NODE - END")
    logger.info("=" * 60)
    return state


def should_repair_or_finish(state: AgentState) -> Literal["repair_planner", "final_response"]:
    """
    Routing function after validators.

    Returns 'repair_planner' if any validator failed and repair budget remains,
    otherwise returns 'final_response'.
    """
    deterministic_passed = (state.get("object_rule_report") or {}).get("passed", True)
    text_passed = (state.get("validation_report") or {}).get("passed", True)

    enable_vision_critic = state.get("enable_vision_critic", False)
    vision_report = state.get("vision_report") or {}
    vision_passed = True

    if enable_vision_critic and vision_report and not vision_report.get("error"):
        vision_passed = (
            vision_report.get("looks_like_requested_object") is True
            and int(vision_report.get("score", 0)) >= 4
        )

    all_passed = deterministic_passed and text_passed and vision_passed
    state["final_scene_passed"] = all_passed

    logger.info(
        "Routing check — deterministic: %s, text: %s, vision: %s → all_passed: %s",
        deterministic_passed,
        text_passed,
        vision_passed,
        all_passed,
    )

    if all_passed:
        return "final_response"

    repair_count = state.get("repair_count", 0)
    max_repairs = state.get("max_repairs", settings.max_repair_loops)

    if repair_count < max_repairs:
        logger.info("Routing to repair_planner (repair %d/%d)", repair_count + 1, max_repairs)
        return "repair_planner"

    logger.info("Repair budget exhausted — routing to final_response.")
    return "final_response"


def create_graph() -> StateGraph:
    """
    Create the LangGraph StateGraph for the Blender agent.

    Architecture:
      intent_parser → scene_planner → tool_action_planner → blender_executor
      → scene_exporter → scene_validator → object_rule_validator → vision_critic
      → [repair_planner → blender_executor → scene_exporter →
         scene_validator → object_rule_validator → vision_critic]  (≤ max_repairs)
      → final_response → END

    Returns:
        Compiled StateGraph
    """
    graph = StateGraph(AgentState)

    # Register all nodes
    graph.add_node("intent_parser", intent_parser_node)
    graph.add_node("scene_planner", scene_planner_node)
    graph.add_node("tool_action_planner", tool_action_planner_node)
    graph.add_node("blender_executor", blender_executor_node)
    graph.add_node("scene_exporter", scene_exporter_node)
    graph.add_node("scene_validator", scene_validator_node)
    graph.add_node("object_rule_validator", object_rule_validator_node)
    graph.add_node("vision_critic", vision_critic_node)
    graph.add_node("repair_planner", repair_planner_node)
    graph.add_node("final_response", final_response_node)

    # Initial linear flow
    graph.set_entry_point("intent_parser")
    graph.add_edge("intent_parser", "scene_planner")
    graph.add_edge("scene_planner", "tool_action_planner")
    graph.add_edge("tool_action_planner", "blender_executor")
    graph.add_edge("blender_executor", "scene_exporter")
    graph.add_edge("scene_exporter", "scene_validator")
    graph.add_edge("scene_validator", "object_rule_validator")
    graph.add_edge("object_rule_validator", "vision_critic")

    # After all validators decide: repair or finish
    graph.add_conditional_edges(
        "vision_critic",
        should_repair_or_finish,
        {
            "repair_planner": "repair_planner",
            "final_response": "final_response",
        },
    )

    # Repair loop: repair_planner → executor → exporter → validators → decision
    graph.add_edge("repair_planner", "blender_executor")

    # Final response → END
    graph.add_edge("final_response", END)

    return graph.compile()


def run_agent(
    user_prompt: str,
    mock_mode: bool = True,
    enable_vision_critic: bool = None,
    vision_model: str = None,
    max_repairs: int = None,
) -> AgentState:
    """
    Run the Blender agent with a user prompt.

    Args:
        user_prompt: Natural language prompt from the user
        mock_mode: Whether to run in mock mode (no actual Blender connection)
        enable_vision_critic: Override ENABLE_VISION_CRITIC setting
        vision_model: Override VISION_MODEL setting
        max_repairs: Override MAX_REPAIR_LOOPS setting

    Returns:
        Final agent state
    """
    resolved_enable_vision = (
        enable_vision_critic
        if enable_vision_critic is not None
        else settings.enable_vision_critic
    )
    resolved_vision_model = vision_model or settings.vision_model
    resolved_max_repairs = max_repairs if max_repairs is not None else settings.max_repair_loops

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
        "run_id": None,
        # Vision critic fields
        "preview_image_path": None,
        "vision_report": None,
        "repair_plan": None,
        "visual_score": None,
        "repair_count": 0,
        "max_repairs": resolved_max_repairs,
        "final_scene_passed": False,
        "vision_model": resolved_vision_model,
        "vision_model_error": None,
        "enable_vision_critic": resolved_enable_vision,
        # Object rule report
        "object_rule_report": None,
    }

    graph = create_graph()
    final_state = graph.invoke(initial_state)

    return final_state
