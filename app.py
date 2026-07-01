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
    "Create a low-poly car with four wheels and glowing headlights.",
    "Create a small bedroom with a bed, desk, window, and lamp.",
    "Create a solar system scene with orbit paths.",
    "Create a robot made of simple primitives.",
    "Create a rotating product display stand with a camera and lights."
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
        
        # Model name
        model_name = st.text_input(
            "Ollama Model",
            value=settings.ollama_model,
            help="Name of the Ollama model to use"
        )
        
        # Mock mode checkbox
        mock_mode = st.checkbox(
            "Mock Mode",
            value=settings.blender_mcp_mock,
            help="When enabled, actions are simulated without actual Blender connection"
        )
        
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
        st.info(f"Model: {model_name}\nMock Mode: {mock_mode}")
    
    with col2:
        st.header("Output")
        
        if run_button and user_prompt.strip():
            with st.spinner("Running agent... This may take a moment."):
                try:
                    # Run the agent
                    result = run_agent(user_prompt, mock_mode=mock_mode)
                    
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


if __name__ == "__main__":
    main()
