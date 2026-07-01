"""File and directory utilities for export operations."""

import os
from pathlib import Path
from datetime import datetime
from typing import Optional


def create_output_directory() -> Path:
    """
    Create a timestamped output directory for the current run.
    
    Returns:
        Path to the created output directory
    """
    # Create outputs directory if it doesn't exist
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)
    
    # Create timestamped run directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = outputs_dir / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    
    return run_dir


def get_run_id() -> str:
    """
    Generate a unique run ID based on current timestamp.
    
    Returns:
        Run ID string
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_outputs_dir() -> Path:
    """
    Ensure the outputs directory exists.
    
    Returns:
        Path to the outputs directory
    """
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)
    return outputs_dir


def file_exists(filepath: str) -> bool:
    """
    Check if a file exists.
    
    Args:
        filepath: Path to the file
        
    Returns:
        True if file exists, False otherwise
    """
    return Path(filepath).exists()
