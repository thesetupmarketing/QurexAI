import urllib.request
import urllib.parse
import json


class WebSearchSensor:
    """Provides live knowledge lookup via Wikipedia for Retrieval-Augmented Generation."""

    def search(self, query: str) -> str:
        """Search Wikipedia for the given query and return a short extract."""
        try:
            if not query or not query.strip():
                return ""

            # Step 1: Find the most relevant Wikipedia page title
            search_url = (
                "https://en.wikipedia.org/w/api.php"
                f"?action=query&list=search"
                f"&srsearch={urllib.parse.quote(query.strip())}"
                f"&utf8=&format=json&srlimit=1"
            )
            req1 = urllib.request.Request(
                search_url, headers={"User-Agent": "QurexAI/1.0"}
            )
            with urllib.request.urlopen(req1, timeout=3) as resp:
                search_data = json.loads(resp.read().decode())

            results = search_data.get("query", {}).get("search", [])
            if not results:
                return ""

            best_title = results[0]["title"]

            # Step 2: Fetch the plain-text extract for that page
            extract_url = (
                "https://en.wikipedia.org/w/api.php"
                f"?action=query&prop=extracts"
                f"&exsentences=3&exlimit=1"
                f"&titles={urllib.parse.quote(best_title)}"
                f"&explaintext=1&format=json"
            )
            req2 = urllib.request.Request(
                extract_url, headers={"User-Agent": "QurexAI/1.0"}
            )
            with urllib.request.urlopen(req2, timeout=3) as resp:
                extract_data = json.loads(resp.read().decode())

            pages = extract_data.get("query", {}).get("pages", {})
            for page_id, page in pages.items():
                if page_id == "-1":
                    return ""
                return page.get("extract", "").strip()

            return ""

        except Exception as e:
            print(f"WebSearch Error: {e}")
            return ""
