import os

class FileReader:
    """Phase 1: Reads local files and documents."""
    def read_text_file(self, filepath: str) -> str:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"{filepath} not found.")
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
            
    def read_directory(self, dirpath: str) -> list[str]:
        contents = []
        for root, _, files in os.walk(dirpath):
            for file in files:
                if file.endswith('.txt') or file.endswith('.md'):
                    contents.append(self.read_text_file(os.path.join(root, file)))
        return contents
