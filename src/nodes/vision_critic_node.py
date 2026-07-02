"""Vision Critic node for the LangGraph agent."""

import logging
from src.state import AgentState
from src.config import settings
from src.vision_critic import choose_available_vision_model, invoke_vision_model

logger = logging.getLogger(__name__)


def vision_critic_node(state: AgentState) -> AgentState:
    """
    Run the vision critic on the rendered preview image.

    Checks model availability, sends image + context to the vision LLM,
    and stores the structured report in state.
    """
    logger.info("=" * 60)
    logger.info("VISION CRITIC NODE - START")
    logger.info("=" * 60)

    enable_vision_critic = state.get("enable_vision_critic", settings.enable_vision_critic)

    if not enable_vision_critic:
        logger.info("Vision critic disabled — skipping.")
        logger.info("VISION CRITIC NODE - END (skipped)")
        logger.info("=" * 60)
        return state

    preview_image_path = state.get("preview_image_path")
    if not preview_image_path:
        msg = "No preview_image_path in state — skipping vision critic."
        logger.warning(msg)
        state["vision_model_error"] = msg
        state["errors"].append(msg)
        logger.info("VISION CRITIC NODE - END (no image)")
        logger.info("=" * 60)
        return state

    from pathlib import Path
    if not Path(preview_image_path).exists():
        msg = f"Preview image does not exist at '{preview_image_path}' — skipping vision critic."
        logger.warning(msg)
        state["vision_model_error"] = msg
        state["errors"].append(msg)
        logger.info("VISION CRITIC NODE - END (image missing)")
        logger.info("=" * 60)
        return state

    preferred_model = state.get("vision_model") or settings.vision_model
    auto_fallback = settings.vision_model_auto_fallback

    logger.info(f"Preferred vision model: {preferred_model}, auto_fallback={auto_fallback}")

    model_check = choose_available_vision_model(preferred_model, auto_fallback)

    if not model_check["available"]:
        err = model_check["error"]
        logger.error(f"Vision model unavailable: {err}")
        state["vision_model_error"] = err
        state["errors"].append(f"Vision critic skipped: {err}")
        logger.info("VISION CRITIC NODE - END (model unavailable)")
        logger.info("=" * 60)
        return state

    selected_model = model_check["model"]
    state["vision_model"] = selected_model
    logger.info(f"Using vision model: {selected_model}")

    user_prompt = state.get("user_prompt", "")
    parsed_intent = state.get("parsed_intent") or {}
    executed_actions = state.get("executed_actions") or []

    logger.info(f"Invoking vision model on image: {preview_image_path}")
    vision_report = invoke_vision_model(
        user_prompt=user_prompt,
        image_path=preview_image_path,
        executed_actions=executed_actions,
        parsed_intent=parsed_intent,
        model_name=selected_model,
    )

    if vision_report.get("error"):
        logger.warning(f"Vision model returned error: {vision_report['error']}")
        state["vision_model_error"] = vision_report["error"]
        state["errors"].append(f"Vision critic error: {vision_report['error']}")

    score = vision_report.get("score", 0)
    try:
        state["visual_score"] = int(score)
    except (TypeError, ValueError):
        state["visual_score"] = 0

    state["vision_report"] = vision_report

    logger.info(f"Vision score: {state['visual_score']}/5")
    logger.info(f"Looks like requested object: {vision_report.get('looks_like_requested_object')}")
    logger.info("VISION CRITIC NODE - END")
    logger.info("=" * 60)

    return state
