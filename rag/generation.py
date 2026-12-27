import os

from rag.prompts import build_prompt

DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")


class MissingApiKeyError(RuntimeError):
    pass


class GeminiGenerator:
    def __init__(self, api_key=None, model_name=DEFAULT_GEMINI_MODEL):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.model_name = model_name
        if not self.api_key:
            raise MissingApiKeyError("GEMINI_API_KEY is not configured")
        from google import genai

        self.client = genai.Client(api_key=self.api_key)

    def generate(self, question, evidence):
        prompt = build_prompt(question, evidence)
        interaction = self.client.interactions.create(
            model=self.model_name,
            input=prompt,
            store=False,
        )
        text = getattr(interaction, "output_text", None)
        if not text:
            raise RuntimeError("Gemini returned an empty response")
        return text.strip()
