# src/emoji_mapper.py
import os
import json

# Base = project root (one level above src/)
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DEFAULT_PATH = os.path.join(BASE_DIR, "mappings", "emoji_mapping.json")


class EmojiMapper:
    def __init__(self, path: str = None):
        # Resolve path: prefer provided path, otherwise use DEFAULT_PATH
        if path:
            # if a relative path was passed, make it relative to BASE_DIR
            if not os.path.isabs(path):
                path = os.path.join(BASE_DIR, path)
        else:
            path = DEFAULT_PATH

        if not os.path.exists(path):
            raise FileNotFoundError(f"Emoji mapping not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            self.map = json.load(f)

    def get_emoji(self, emotion):
        info = self.map.get(emotion)
        if not info:
            return "🙂"
        # if stored as dict with 'emojis' key or as list, handle both
        if isinstance(info, dict):
            emojis = info.get("emojis") or info.get("list") or []
        elif isinstance(info, list):
            emojis = info
        else:
            emojis = [str(info)]
        return emojis[0] if emojis else "🙂"

    def get_emoji_with_description(self, emotion):
        info = self.map.get(emotion)
        if not info:
            return {"emoji": "🙂", "description": "unknown"}
        if isinstance(info, dict):
            return {"emoji": (info.get("emojis") or ["🙂"])[0], "description": info.get("description","")}
        if isinstance(info, list):
            return {"emoji": info[0], "description": ""}
        return {"emoji": str(info), "description": ""}
