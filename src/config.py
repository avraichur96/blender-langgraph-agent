from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application configuration settings."""
    
    # Ollama Configuration
    ollama_model: str = "qwen2.5-coder:3b"
    ollama_base_url: str = "http://localhost:11434"
    
    # LLM Generation Settings (deterministic)
    temperature: float = 0.0
    top_p: float = 1.0
    
    # Blender MCP Configuration
    blender_mcp_mock: bool = True
    blender_mcp_host: Optional[str] = "localhost"
    blender_mcp_port: Optional[int] = 9876
    
    # LangChain Configuration
    langchain_tracing_v2: bool = False
    langchain_api_key: Optional[str] = None
    langchain_project: str = "blender-langgraph-agent"

    # Vision Critic Configuration
    vision_model: str = "qwen3-vl"
    enable_vision_critic: bool = True
    max_repair_loops: int = 1
    vision_model_auto_fallback: bool = False

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"


# Global settings instance
settings = Settings()
