import os
from dotenv import load_dotenv
from groq import Groq  # pip install groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")  # Change variable name

class _LLMResponse:
    def __init__(self, text: str):
        self.text = text
        self.content = text

class GroqClient:
    def __init__(self):
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env")
        
        self._client = Groq(api_key=api_key)
        print("[OK] Shared Groq LLM initialized")

    def _call(self, prompt: str) -> _LLMResponse:
        try:
            response = self._client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            content = response.choices[0].message.content or ""
            return _LLMResponse(str(content))
        except Exception as exc:
            print(f"[ERROR] Groq call failed: {exc}")
            return _LLMResponse(f"Error: {exc}")

    def invoke(self, prompt: str) -> _LLMResponse:
        return self._call(prompt)

    def generate(self, prompt: str) -> _LLMResponse:
        return self._call(prompt)

GeminiClient = GroqClient  # backward-compat alias
llm = GroqClient()