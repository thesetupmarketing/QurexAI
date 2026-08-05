import re

class DataCleaner:
    """Phase 1: Cleans raw data by removing duplicates and garbage data."""
    def __init__(self):
        self.seen_texts = set()
        
    def clean_text(self, text: str) -> str:
        # Basic garbage removal (HTML tags, weird characters)
        clean = re.sub(r'<[^>]+>', '', text)
        clean = re.sub(r'[^\w\s\.,!\?]', '', clean)
        # Normalize whitespace
        clean = ' '.join(clean.split())
        return clean
        
    def process(self, raw_data: list[str]) -> list[str]:
        cleaned_data = []
        for item in raw_data:
            clean_item = self.clean_text(item)
            if clean_item and clean_item not in self.seen_texts:
                self.seen_texts.add(clean_item)
                cleaned_data.append(clean_item)
        return cleaned_data
