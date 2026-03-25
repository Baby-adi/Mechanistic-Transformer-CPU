"""
Google Gemini provider for cloud-based LLM inference.

Requires GEMINI_API_KEY environment variable.
"""
import os
from typing import List, Optional

try:
    import google.generativeai as genai
except ImportError:
    raise ImportError(
        "google-generativeai not installed"
    )


class GeminiProvider:
    """
    LLM provider using Google's Gemini API.
    """

    DEFAULT_MODEL = "gemini-2.5-flash"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        temperature: float = 0.0
    ):
        """
        Initialize Gemini provider.

        Args:
            model: Model name (e.g., "gemini-2.5-flash")
            api_key: Gemini API key (defaults to GEMINI_API_KEY env var)
            temperature: Sampling temperature (0.0 for deterministic)
        """
        self.model_name = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.temperature = temperature

        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")

        # Configure Gemini
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(model_name=self.model_name)

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        Generate text from prompt.

        Args:
            prompt: User prompt
            system_prompt: Optional system instruction

        Returns:
            Generated text
        """
        # Build full prompt with system context
        full_prompt = ""
        if system_prompt:
            full_prompt += f"{system_prompt}\n\n"
        full_prompt += prompt

        response = self.model.generate_content(
            full_prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=self.temperature
            )
        )

        return response.text.strip()

    def compile_task(self, user_prompt: str, system_prompt: str) -> List[str]:
        """
        Compile natural language intent into N-ISA instructions.

        Args:
            user_prompt: Natural language request
            system_prompt: N-ISA system prompt

        Returns:
            List of N-ISA instruction strings
        """
        print(f"[Gemini/{self.model_name}] Compiling: '{user_prompt[:50]}...'")

        response = self.generate(user_prompt, system_prompt)

        # Parse instructions from response
        program = []
        for line in response.split('\n'):
            line = line.strip()
            if line and not line.startswith("//") and not line.startswith("```"):
                line = line.replace("`", "").strip()
                if line:
                    program.append(line)

        print(f"[Gemini] Generated {len(program)} instructions.")
        return program
