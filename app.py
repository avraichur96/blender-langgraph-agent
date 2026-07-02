"""Streamlit UI for the Blender LangGraph Agent."""

import logging
import streamlit as st
import json
from pathlib import Path
from src.graph import run_agent
from src.config import settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# Sample prompts
SAMPLE_PROMPTS = [
    "Create a low-poly car.",
    "Create a red sports car with four black wheels and yellow headlights.",
    "Create a simple chair.",
    "Create a wooden table.",
    "Create a robot made of primitive shapes.",
    "Create a small bedroom with a bed, desk, window, and lamp.",
    "Create a solar system scene with orbit paths.",
    "Create a rotating product display stand with a camera and lights."
]

VISION_MODEL_INSTALL_CMDS = [
    ("qwen3-vl",      "ollama pull qwen3-vl"),
    ("qwen2.5vl:7b",  "ollama pull qwen2.5vl:7b"),
    ("qwen2.5vl:3b",  "ollama pull qwen2.5vl:3b"),
    ("gemma3:4b",     "ollama pull gemma3:4b"),
]


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Blender LangGraph Agent",
        page_icon="🎨",
        layout="wide"
    )
    
    st.title("🎨 Blender LangGraph Agent")
    st.markdown("A deterministic LangGraph agent for 3D modelling with Blender MCP")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("Configuration")

        # Main model
        model_name = st.text_input(
            "Ollama Main Model",
            value=settings.ollama_model,
            help="Ollama model used for scene planning and repair (e.g. qwen2.5-coder:3b)"
        )

        # Mock mode checkbox
        mock_mode = st.checkbox(
            "Mock Mode",
            value=settings.blender_mcp_mock,
            help="Simulate actions without a real Blender connection"
        )

        st.divider()
        st.header("Vision Critic")

        enable_vision_critic = st.checkbox(
            "Enable Vision Critic",
            value=settings.enable_vision_critic,
            help="Send the rendered preview to a vision-language model for visual validation"
        )

        vision_model = st.text_input(
            "Vision Model",
            value=settings.vision_model,
            help="Ollama vision model (e.g. qwen3-vl, qwen2.5vl:7b)"
        )

        auto_fallback = st.checkbox(
            "Auto-fallback to next available vision model",
            value=settings.vision_model_auto_fallback,
            help="If the selected vision model is unavailable, try qwen3-vl → qwen2.5vl:7b → qwen2.5vl:3b → gemma3:4b"
        )

        max_repairs = st.number_input(
            "Max Repair Loops",
            min_value=0,
            max_value=2,
            value=settings.max_repair_loops,
            step=1,
            help="How many visual repair iterations to allow (0 = disabled, max 2)"
        )

        with st.expander("Install vision models"):
            st.caption("Run these in a terminal to pull models locally:")
            for _model, _cmd in VISION_MODEL_INSTALL_CMDS:
                st.code(_cmd, language="bash")

        st.divider()

        # Sample prompts
        st.header("Sample Prompts")
        selected_prompt = st.selectbox(
            "Select a sample prompt",
            [""] + SAMPLE_PROMPTS,
            help="Choose a pre-defined prompt to get started"
        )
    
    # Main content area
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.header("Input")
        
        # Text area for prompt
        user_prompt = st.text_area(
            "Your 3D Modelling Request",
            value=selected_prompt,
            height=150,
            placeholder="Describe what you want to create in Blender...",
            help="Enter a natural language description of the 3D scene or object you want to create"
        )
        
        # Run button
        run_button = st.button(
            "Run Agent",
            type="primary",
            use_container_width=True,
            disabled=not user_prompt.strip()
        )
        
        # Display current configuration
        cfg_lines = [
            f"Main model: {model_name}",
            f"Mock mode: {mock_mode}",
            f"Vision critic: {'on' if enable_vision_critic else 'off'}",
            f"Vision model: {vision_model}",
            f"Max repairs: {max_repairs}",
        ]
        st.info("\n".join(cfg_lines))
    
    with col2:
        st.header("Output")
        
        if run_button and user_prompt.strip():
            with st.spinner("Running agent... This may take a moment."):
                try:
                    # Run the agent
                    result = run_agent(
                        user_prompt,
                        mock_mode=mock_mode,
                        enable_vision_critic=enable_vision_critic,
                        vision_model=vision_model,
                        max_repairs=int(max_repairs),
                    )
                    
                    # Display results in expandable sections
                    display_results(result)
                    
                except Exception as e:
                    st.error(f"Error running agent: {str(e)}")
                    st.exception(e)
        else:
            st.info("Enter a prompt and click 'Run Agent' to start.")


def display_export_info(result):
    """Display export information and preview images."""
    export_info = result.get("export_info")
    mock_mode = result.get("mock_mode", True)
    
    if not export_info:
        st.warning("No export information available")
        return
    
    # Display run ID
    st.subheader(f"Run ID: {export_info.get('run_id', 'N/A')}")
    
    # Display mode
    if mock_mode:
        st.info("Mock mode was enabled - files were simulated, not actually created")
    else:
        st.success("Real mode - files were created in Blender")
        st.info("Open Blender to inspect the live scene")
    
    # Display file paths
    st.subheader("Exported Files")
    
    if export_info.get("blend_file"):
        st.text(f"📁 .blend file: {export_info['blend_file']}")
    
    if export_info.get("glb_file"):
        st.text(f"📁 .glb file: {export_info['glb_file']}")
        st.caption("Can be opened in a GLB viewer or imported into Blender")
    
    if export_info.get("preview_file"):
        preview_path = Path(export_info['preview_file'])
        if preview_path.exists():
            st.text(f"📁 Preview image: {export_info['preview_file']}")
            try:
                st.image(str(preview_path), caption="Scene Preview", use_column_width=True)
            except Exception as e:
                st.warning(f"Could not load preview image: {e}")
        else:
            st.text(f"📁 Preview image: {export_info['preview_file']} (not yet generated)")
    
    if export_info.get("result_json"):
        st.text(f"📁 Result JSON: {export_info['result_json']}")
    
    # Display execution count
    executed_actions = result.get("executed_actions", [])
    st.subheader("Execution Summary")
    st.text(f"Actions executed: {len(executed_actions)}")
    
    # Display validation status
    validation = result.get("validation_report", {})
    if validation:
        if validation.get("passed"):
            st.success("✓ Validation passed")
        else:
            st.error("✗ Validation failed")


def display_results(result):
    """Display the agent results in organized sections."""
    
    # Parsed Intent
    with st.expander("📋 Parsed Intent", expanded=True):
        if result.get("parsed_intent"):
            st.json(result["parsed_intent"])
        else:
            st.warning("No parsed intent available")
    
    # Scene Plan
    with st.expander("🏗️ Scene Plan", expanded=True):
        if result.get("scene_plan"):
            st.json(result["scene_plan"])
        else:
            st.warning("No scene plan available")
    
    # Tool Plan
    with st.expander("🔧 Tool Plan", expanded=True):
        if result.get("tool_plan"):
            for i, action in enumerate(result["tool_plan"], 1):
                st.subheader(f"Action {i}")
                st.json(action)
        else:
            st.warning("No tool plan available")
    
    # Executed Actions
    with st.expander("⚡ Executed Actions", expanded=True):
        if result.get("executed_actions"):
            for i, exec_action in enumerate(result["executed_actions"], 1):
                st.subheader(f"Execution {i}")
                st.json(exec_action)
        else:
            st.warning("No executed actions available")
    
    # Validation Report
    with st.expander("✅ Validation Report", expanded=True):
        if result.get("validation_report"):
            validation = result["validation_report"]
            
            # Display pass/fail status
            if validation.get("passed"):
                st.success("Validation Passed")
            else:
                st.error("Validation Failed")
            
            # Display issues
            if validation.get("issues"):
                st.subheader("Issues")
                for issue in validation["issues"]:
                    st.warning(f"- {issue}")
            
            # Display repair instructions
            if validation.get("repair_instructions"):
                st.subheader("Repair Instructions")
                for instruction in validation["repair_instructions"]:
                    st.info(f"- {instruction}")
            
            st.json(validation)
        else:
            st.warning("No validation report available")
    
    # Preview / Outputs
    with st.expander("🖼️ Preview / Outputs", expanded=True):
        display_export_info(result)

    # Deterministic Object Rule Report
    with st.expander("🔩 Deterministic Object Rule Report", expanded=True):
        display_object_rule_report(result)

    # Vision Critic Report
    with st.expander("👁️ Vision Critic Report", expanded=True):
        display_vision_report(result)

    # Repair Plan
    if result.get("repair_plan"):
        with st.expander(f"🔧 Repair Plan ({result.get('repair_count', 0)} iteration(s))", expanded=False):
            st.json(result["repair_plan"])

    # Final Answer
    with st.expander("📝 Final Answer", expanded=True):
        if result.get("final_answer"):
            st.markdown(result["final_answer"])
        else:
            st.warning("No final answer available")

    # Errors
    if result.get("errors"):
        with st.expander("❌ Errors"):
            for error in result["errors"]:
                st.error(error)


def display_object_rule_report(result):
    """Display the deterministic object rule validation report."""
    report = result.get("object_rule_report")
    if not report:
        st.info("No deterministic object rule report available (object family not recognised or not applicable).")
        return

    family = report.get("family", "unknown")
    passed = report.get("passed", False)
    missing = report.get("missing_required_parts", [])

    st.caption(f"Object family detected: **{family}**")
    if passed:
        st.success(f"✓ All required parts present for '{family}'")
    else:
        st.error(f"✗ Missing required parts for '{family}'")
        for part in missing:
            st.warning(f"  — {part}")

    if report.get("repair_instructions"):
        for instr in report["repair_instructions"]:
            st.info(instr)

    with st.expander("Full object rule report JSON", expanded=False):
        st.json(report)


def display_vision_report(result):
    """Display the vision critic report and metadata."""
    enable_vision = result.get("enable_vision_critic", False)
    vision_model = result.get("vision_model", "")
    vision_model_error = result.get("vision_model_error", "")
    vision_report = result.get("vision_report")
    visual_score = result.get("visual_score")
    repair_count = result.get("repair_count", 0)

    if not enable_vision:
        st.info("Vision critic was disabled for this run.")
        return

    if vision_model_error:
        st.error(f"Vision model error: {vision_model_error}")

    if vision_model:
        st.caption(f"Vision model used: **{vision_model}**")

    if visual_score is not None:
        score_color = "🟢" if visual_score >= 4 else ("🟡" if visual_score >= 2 else "🔴")
        st.metric("Visual Score", f"{visual_score}/5", delta=None)
        st.write(f"{score_color} Score {visual_score}/5")

    if repair_count:
        st.info(f"Repair loop ran {repair_count} iteration(s).")

    final_passed = result.get("final_scene_passed", False)
    if final_passed:
        st.success("✓ Final scene passed all validators")
    else:
        st.warning("✗ Final scene did not pass all validators (repair budget may have been exhausted)")

    if not vision_report:
        st.info("No vision report available.")
        return

    if vision_report.get("error"):
        st.error(f"Vision report error: {vision_report['error']}")
        return

    # Preview image inline
    preview_path = result.get("preview_image_path") or (
        (result.get("export_info") or {}).get("preview_file")
    )
    if preview_path and Path(preview_path).exists():
        st.image(str(preview_path), caption="Rendered Preview (used by vision critic)", use_column_width=True)

    st.write(f"**Looks like requested object:** {vision_report.get('looks_like_requested_object')}")
    st.write(f"**Visual summary:** {vision_report.get('visual_summary', '')}")

    if vision_report.get("missing_parts"):
        st.subheader("Missing parts")
        for p in vision_report["missing_parts"]:
            st.warning(f"  — {p}")

    if vision_report.get("wrong_parts"):
        st.subheader("Wrong parts")
        for p in vision_report["wrong_parts"]:
            st.warning(f"  — {p}")

    if vision_report.get("scale_or_position_issues"):
        st.subheader("Scale / position issues")
        for p in vision_report["scale_or_position_issues"]:
            st.warning(f"  — {p}")

    if vision_report.get("camera_or_lighting_issues"):
        st.subheader("Camera / lighting issues")
        for p in vision_report["camera_or_lighting_issues"]:
            st.warning(f"  — {p}")

    if vision_report.get("repair_instructions"):
        st.subheader("Vision repair instructions")
        for instr in vision_report["repair_instructions"]:
            st.info(f"  — {instr}")

    with st.expander("Full vision report JSON", expanded=False):
        st.json(vision_report)


if __name__ == "__main__":
    main()
