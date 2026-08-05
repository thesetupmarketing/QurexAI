import os
from pathlib import Path

class FileOperations:
    """
    Handles local file system operations (read, write, delete) securely.
    """
    def __init__(self, workspace_root: str = None):
        if workspace_root is None:
            # Default to the project root
            self.workspace_root = Path(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        else:
            self.workspace_root = Path(workspace_root)
            
    def _is_safe_path(self, path: Path) -> bool:
        """Ensures the path is within the workspace root to prevent directory traversal."""
        try:
            path.resolve().relative_to(self.workspace_root.resolve())
            return True
        except ValueError:
            return False
            
    def read_file(self, filepath: str) -> str:
        """Reads the content of a file."""
        target = self.workspace_root / filepath
        if not self._is_safe_path(target):
            return "Error: Path is outside the permitted workspace."
        if not target.exists():
            return "Error: File does not exist."
            
        try:
            with open(target, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            return f"Error reading file: {e}"

    def write_file(self, filepath: str, content: str) -> str:
        """Writes content to a file (creates or overwrites)."""
        target = self.workspace_root / filepath
        if not self._is_safe_path(target):
            return "Error: Path is outside the permitted workspace."
            
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, 'w', encoding='utf-8') as f:
                f.write(content)
            return f"Successfully wrote to {filepath}"
        except Exception as e:
            return f"Error writing file: {e}"
            
    def list_directory(self, dirpath: str = ".") -> str:
        """Lists files and folders in a directory."""
        target = self.workspace_root / dirpath
        if not self._is_safe_path(target):
            return "Error: Path is outside the permitted workspace."
        if not target.exists() or not target.is_dir():
            return "Error: Directory does not exist."
            
        try:
            items = list(target.iterdir())
            result = [f"{'[DIR]' if p.is_dir() else '[FILE]'} {p.name}" for p in items]
            return "\n".join(result) if result else "Directory is empty."
        except Exception as e:
            return f"Error listing directory: {e}"
