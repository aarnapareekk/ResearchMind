import mimetypes
import os
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


class VisionAnalyzer:
    """Analyze a single image figure and return a concise academic caption."""

    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-2.5-flash"):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")

        self.model = model
        self.client = genai.Client(api_key=self.api_key)

    def analyze_image(self, image_path: str) -> str:
        """Return a concise academic caption for an image file."""
        if not image_path:
            raise ValueError("image_path is required")

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        if not os.path.isfile(image_path):
            raise ValueError(f"Path is not a file: {image_path}")

        mime_type, _ = mimetypes.guess_type(image_path)
        if not mime_type or not mime_type.startswith("image/"):
            raise ValueError("VisionAnalyzer only supports image files")

        with open(image_path, "rb") as fh:
            image_bytes = fh.read()

        prompt = (
            "Analyze this figure from a research paper and write a concise academic caption. "
            "Describe the main visual content, structure, or result in one clear sentence."
        )

        response = self.client.models.generate_content(
            model=self.model,
            contents=[
                prompt,
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            ],
        )

        caption = getattr(response, "text", "") or ""
        return caption.strip() or "No caption generated."
