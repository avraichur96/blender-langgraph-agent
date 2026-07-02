"""Scene Exporter node for the LangGraph agent."""

import json
import logging
from pathlib import Path
from src.state import AgentState
from src.blender_mcp_client import get_client
from src.utils.file_utils import create_output_directory, get_run_id

logger = logging.getLogger(__name__)


def scene_exporter_node(state: AgentState) -> AgentState:
    """
    Export the Blender scene to various formats.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with export information
    """
    logger.info("="*60)
    logger.info("SCENE EXPORTER NODE - START")
    logger.info("="*60)
    
    mock_mode = state["mock_mode"]
    executed_actions = state["executed_actions"]
    validation_report = state["validation_report"]
    logger.info(f"Mock mode: {mock_mode}")
    logger.info(f"Number of executed actions: {len(executed_actions)}")
    
    # Generate run ID and create output directory
    logger.info("Generating run ID and creating output directory...")
    run_id = get_run_id()
    output_dir = create_output_directory()
    output_dir_str = str(output_dir)
    logger.info(f"Run ID: {run_id}")
    logger.info(f"Output directory: {output_dir_str}")
    
    state["run_id"] = run_id
    
    export_info = {
        "run_id": run_id,
        "output_dir": output_dir_str,
        "mock_mode": mock_mode,
        "blend_file": None,
        "glb_file": None,
        "preview_file": None,
        "result_json": None
    }
    
    # Get Blender MCP client
    logger.info("Getting Blender MCP client...")
    client = get_client(mock_mode=mock_mode)
    
    if mock_mode:
        logger.info("Running in mock mode - saving result.json only")
        # In mock mode, save result.json with planned and executed actions
        result_json_path = output_dir / "result.json"
        result_data = {
            "run_id": run_id,
            "user_prompt": state["user_prompt"],
            "parsed_intent": state["parsed_intent"],
            "scene_plan": state["scene_plan"],
            "tool_plan": state["tool_plan"],
            "executed_actions": executed_actions,
            "validation_report": validation_report,
            "mock_mode": True
        }
        
        logger.info(f"Saving result.json to {result_json_path}")
        with open(result_json_path, 'w') as f:
            json.dump(result_data, f, indent=2)
        
        export_info["result_json"] = str(result_json_path)
        export_info["blend_file"] = str(output_dir / "scene.blend")
        export_info["glb_file"] = str(output_dir / "scene.glb")
        export_info["preview_file"] = str(output_dir / "preview.png")
        
        # Record mock export
        logger.info("Recording mock export...")
        client.export_scene(output_dir_str, run_id)
        
    else:
        logger.info("Running in real mode - performing actual exports")
        # In real mode, perform actual exports
        # Save .blend file
        logger.info("Saving .blend file...")
        save_result = client.save_blend_file(output_dir_str)
        if save_result.get("success"):
            export_info["blend_file"] = save_result.get("blend_file")
            logger.info(f"Blend file saved: {export_info['blend_file']}")
        else:
            logger.warning("Failed to save blend file")
        
        # Export GLB
        logger.info("Exporting GLB file...")
        export_result = client.export_scene(output_dir_str, run_id)
        if export_result.get("success"):
            export_info["glb_file"] = export_result.get("glb_file")
            logger.info(f"GLB file exported: {export_info['glb_file']}")
        else:
            logger.warning("Failed to export GLB file")
        
        # Render preview
        logger.info("Rendering preview...")
        render_result = client.render_preview(output_dir_str)
        if render_result.get("success"):
            export_info["preview_file"] = render_result.get("preview_file")
            logger.info(f"Preview rendered: {export_info['preview_file']}")
        else:
            logger.warning("Failed to render preview")
        
        # Save result.json
        result_json_path = output_dir / "result.json"
        result_data = {
            "run_id": run_id,
            "user_prompt": state["user_prompt"],
            "parsed_intent": state["parsed_intent"],
            "scene_plan": state["scene_plan"],
            "tool_plan": state["tool_plan"],
            "executed_actions": executed_actions,
            "validation_report": validation_report,
            "mock_mode": False,
            "export_info": export_info
        }
        
        logger.info(f"Saving result.json to {result_json_path}")
        with open(result_json_path, 'w') as f:
            json.dump(result_data, f, indent=2)
        
        export_info["result_json"] = str(result_json_path)
    
    logger.info(f"Export info: {export_info}")
    state["export_info"] = export_info

    # Expose preview path for vision critic (only if the file actually exists)
    preview_file = export_info.get("preview_file")
    if preview_file and Path(preview_file).exists():
        state["preview_image_path"] = preview_file
        logger.info(f"preview_image_path set to: {preview_file}")
    else:
        state["preview_image_path"] = None
        if preview_file:
            logger.info(f"Preview file path set but file does not exist yet: {preview_file}")

    logger.info("SCENE EXPORTER NODE - END")
    logger.info("="*60)

    return state
