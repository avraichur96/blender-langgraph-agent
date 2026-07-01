"""Blender MCP client with mock mode support."""

import socket
import json
import logging
from typing import Dict, Any, Optional
from src.config import settings

logger = logging.getLogger(__name__)


class BlenderMCPClient:
    """Client for interacting with Blender MCP server."""
    
    def __init__(self, mock_mode: Optional[bool] = None):
        """
        Initialize the Blender MCP client.
        
        Args:
            mock_mode: Override the default mock mode setting
        """
        self.mock_mode = mock_mode if mock_mode is not None else settings.blender_mcp_mock
        self._recorded_actions: list[Dict[str, Any]] = []
    
    def _send_command(self, command_type: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Send a JSON command to the Blender MCP socket server and return the response.
        
        Args:
            command_type: The command type string
            params: Optional parameters dict
            
        Returns:
            Parsed JSON response dict
        """
        host = settings.blender_mcp_host or "localhost"
        port = settings.blender_mcp_port or 9876
        payload = {"type": command_type}
        if params:
            payload["params"] = params
        message = json.dumps(payload)
        logger.debug(f"Sending to Blender ({host}:{port}): {message[:200]}")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(30)
            s.connect((host, port))
            s.sendall(message.encode("utf-8"))
            chunks = []
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                try:
                    response = json.loads(b"".join(chunks).decode("utf-8"))
                    break
                except json.JSONDecodeError:
                    continue
        logger.debug(f"Blender response: {str(response)[:200]}")
        return response

    def connect(self) -> Dict[str, Any]:
        """
        Connect to Blender MCP server.
        
        Returns:
            Connection status and information
        """
        if self.mock_mode:
            return {
                "status": "connected",
                "mode": "mock",
                "message": "Running in mock mode - no actual Blender connection"
            }
        
        try:
            response = self._send_command("get_scene_info")
            return {
                "status": "connected",
                "mode": "real",
                "message": "Connected to Blender MCP server",
                "scene_info": response.get("result")
            }
        except Exception as e:
            logger.error(f"Failed to connect to Blender MCP: {e}")
            return {
                "status": "error",
                "mode": "real",
                "message": f"Could not connect to Blender MCP at {settings.blender_mcp_host}:{settings.blender_mcp_port} - {e}"
            }
    
    def execute_action(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute a single action through Blender MCP.
        
        Args:
            action: Action dictionary with tool_name, arguments, etc.
            
        Returns:
            Result of the action execution
        """
        if self.mock_mode:
            self._recorded_actions.append(action)
            return {
                "success": True,
                "action_id": action.get("action_id"),
                "tool_name": action.get("tool_name"),
                "mode": "mock",
                "message": f"Mock execution of {action.get('tool_name')}"
            }
        
        try:
            tool_name = action.get("tool_name", "")
            arguments = action.get("arguments", {})
            response = self._send_command(tool_name, arguments)
            return {
                "success": response.get("status") == "success",
                "action_id": action.get("action_id"),
                "tool_name": tool_name,
                "mode": "real",
                "result": response.get("result"),
                "message": response.get("message", "")
            }
        except Exception as e:
            logger.error(f"Failed to execute action {action.get('tool_name')}: {e}")
            return {
                "success": False,
                "action_id": action.get("action_id"),
                "tool_name": action.get("tool_name"),
                "mode": "real",
                "message": str(e)
            }
    
    def run_python_in_blender(self, code: str) -> Dict[str, Any]:
        """
        Execute Python code in Blender.
        
        Args:
            code: Python code to execute
            
        Returns:
            Result of the Python execution
        """
        if self.mock_mode:
            self._recorded_actions.append({
                "action_id": "python_execution",
                "tool_name": "run_blender_python",
                "code": code,
                "mode": "mock"
            })
            return {
                "success": True,
                "mode": "mock",
                "message": "Mock Python execution"
            }
        
        try:
            response = self._send_command("execute_code", {"code": code})
            return {
                "success": response.get("status") == "success",
                "mode": "real",
                "result": response.get("result"),
                "message": response.get("message", "")
            }
        except Exception as e:
            logger.error(f"Failed to run Python in Blender: {e}")
            return {
                "success": False,
                "mode": "real",
                "message": str(e)
            }
    
    def get_scene_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the current Blender scene.
        
        Returns:
            Scene information including objects, camera, lights, etc.
        """
        if self.mock_mode:
            return {
                "mode": "mock",
                "objects": [],
                "cameras": [],
                "lights": [],
                "materials": [],
                "message": "Mock scene summary"
            }
        
        try:
            response = self._send_command("get_scene_info")
            result = response.get("result", {})
            return {
                "mode": "real",
                "objects": result.get("objects", []),
                "cameras": result.get("cameras", []),
                "lights": result.get("lights", []),
                "materials": result.get("materials", []),
                "raw": result
            }
        except Exception as e:
            logger.error(f"Failed to get scene summary: {e}")
            return {
                "mode": "real",
                "objects": [],
                "cameras": [],
                "lights": [],
                "materials": [],
                "error": str(e)
            }
    
    def get_recorded_actions(self) -> list[Dict[str, Any]]:
        """
        Get all actions recorded during mock mode.
        
        Returns:
            List of recorded actions
        """
        return self._recorded_actions.copy()
    
    def clear_recorded_actions(self) -> None:
        """Clear the recorded actions history."""
        self._recorded_actions.clear()
    
    def export_scene(self, output_dir: str, run_id: str) -> Dict[str, Any]:
        """
        Export the Blender scene to various formats.
        
        Args:
            output_dir: Directory to save exports
            run_id: Run ID for file naming
            
        Returns:
            Export result with file paths
        """
        if self.mock_mode:
            return {
                "success": True,
                "mode": "mock",
                "blend_file": f"{output_dir}/scene.blend",
                "glb_file": f"{output_dir}/scene.glb",
                "preview_file": f"{output_dir}/preview.png",
                "message": "Mock export - files would be saved in real mode"
            }
        
        try:
            export_code = self.get_export_python_code(output_dir, run_id)
            response = self._send_command("execute_code", {"code": export_code})
            return {
                "success": response.get("status") == "success",
                "mode": "real",
                "blend_file": f"{output_dir}/scene.blend",
                "glb_file": f"{output_dir}/scene.glb",
                "preview_file": f"{output_dir}/preview.png",
                "message": response.get("message", "Scene exported")
            }
        except Exception as e:
            logger.error(f"Failed to export scene: {e}")
            return {
                "success": False,
                "mode": "real",
                "message": str(e)
            }
    
    def render_preview(self, output_dir: str) -> Dict[str, Any]:
        """
        Render a preview image of the current scene.
        
        Args:
            output_dir: Directory to save the preview
            
        Returns:
            Render result with file path
        """
        if self.mock_mode:
            return {
                "success": True,
                "mode": "mock",
                "preview_file": f"{output_dir}/preview.png",
                "message": "Mock render - preview would be generated in real mode"
            }
        
        try:
            render_code = f'''import bpy
from pathlib import Path
Path("{output_dir}").mkdir(parents=True, exist_ok=True)
if bpy.context.scene.camera is None:
    bpy.ops.object.camera_add(location=(6, -6, 4), rotation=(1.1, 0, 0.78))
    bpy.context.scene.camera = bpy.context.object
bpy.context.scene.render.resolution_x = 1280
bpy.context.scene.render.resolution_y = 720
bpy.context.scene.render.filepath = "{output_dir}/preview.png"
bpy.ops.render.render(write_still=True)
'''
            response = self._send_command("execute_code", {"code": render_code})
            return {
                "success": response.get("status") == "success",
                "mode": "real",
                "preview_file": f"{output_dir}/preview.png",
                "message": response.get("message", "Preview rendered")
            }
        except Exception as e:
            logger.error(f"Failed to render preview: {e}")
            return {
                "success": False,
                "mode": "real",
                "message": str(e)
            }
    
    def save_blend_file(self, output_dir: str) -> Dict[str, Any]:
        """
        Save the current Blender scene as a .blend file.
        
        Args:
            output_dir: Directory to save the file
            
        Returns:
            Save result with file path
        """
        if self.mock_mode:
            return {
                "success": True,
                "mode": "mock",
                "blend_file": f"{output_dir}/scene.blend",
                "message": "Mock save - .blend file would be saved in real mode"
            }
        
        try:
            save_code = f'''import bpy
from pathlib import Path
Path("{output_dir}").mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath="{output_dir}/scene.blend")
'''
            response = self._send_command("execute_code", {"code": save_code})
            return {
                "success": response.get("status") == "success",
                "mode": "real",
                "blend_file": f"{output_dir}/scene.blend",
                "message": response.get("message", "Scene saved")
            }
        except Exception as e:
            logger.error(f"Failed to save blend file: {e}")
            return {
                "success": False,
                "mode": "real",
                "message": str(e)
            }
    
    def get_export_python_code(self, output_dir: str, run_id: str) -> str:
        """
        Generate Python code for exporting the Blender scene.
        
        This code can be used with run_blender_python to perform exports
        when higher-level MCP tools are not available.
        
        Args:
            output_dir: Directory to save exports
            run_id: Run ID for file naming
            
        Returns:
            Python code string for export operations
        """
        code = f'''import bpy
from pathlib import Path

output_dir = Path("{output_dir}")
output_dir.mkdir(parents=True, exist_ok=True)

# Ensure camera exists and is active
if bpy.context.scene.camera is None:
    bpy.ops.object.camera_add(location=(6, -6, 4), rotation=(1.1, 0, 0.78))
    bpy.context.scene.camera = bpy.context.object

# Set render resolution
bpy.context.scene.render.resolution_x = 1280
bpy.context.scene.render.resolution_y = 720

# Save .blend
bpy.ops.wm.save_as_mainfile(filepath=str(output_dir / "scene.blend"))

# Export GLB
bpy.ops.export_scene.gltf(
    filepath=str(output_dir / "scene.glb"),
    export_format="GLB"
)

# Render preview
bpy.context.scene.render.filepath = str(output_dir / "preview.png")
bpy.ops.render.render(write_still=True)
'''
        return code


# Global client instance
_client: Optional[BlenderMCPClient] = None


def get_client(mock_mode: Optional[bool] = None) -> BlenderMCPClient:
    """
    Get the global Blender MCP client instance.
    
    Args:
        mock_mode: Override the default mock mode setting
        
    Returns:
        BlenderMCPClient instance
    """
    global _client
    if _client is None:
        _client = BlenderMCPClient(mock_mode=mock_mode)
    return _client


def reset_client() -> None:
    """Reset the global client instance."""
    global _client
    _client = None
