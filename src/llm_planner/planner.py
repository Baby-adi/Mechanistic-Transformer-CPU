"""
Unified LLM Planner supporting multiple providers:
- Ollama (local/cloud): Default, no API key needed
- Gemini (Google): Requires GEMINI_API_KEY
"""
import os
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

from .prompts import N_ISA_SYSTEM_PROMPT, YIELD_CONTEXT_PROMPT


class LLMPlanner:
    """
    Unified LLM Planner for the Hybrid Neuro-Symbolic Architecture.

    Automatically selects provider based on LLM_PROVIDER env var:
    - "ollama": Local/cloud open-source models (default)
    - "gemini": Google's Gemini API
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        provider: Optional[str] = None
    ):
        """
        Initialize LLM Planner.

        Args:
            model_name: Model name (e.g., "llama3.2", "gemini-2.5-flash")
            provider: "ollama" or "gemini" (auto-detected if not specified)
        """
        self.provider_name = provider or os.environ.get("LLM_PROVIDER", "ollama")
        self.model_name = model_name

        # Initialize the appropriate provider
        if self.provider_name == "ollama":
            self._init_ollama()
        elif self.provider_name == "gemini":
            self._init_gemini()
        else:
            raise ValueError(f"Unknown provider: {self.provider_name}. Use 'ollama' or 'gemini'.")

    def _init_ollama(self):
        """Initialize Ollama provider."""
        from .providers.ollama import OllamaProvider

        self.model_name = self.model_name or "llama3.2"
        self.provider = OllamaProvider(
            model=self.model_name,
            temperature=0.0
        )
        print(f"[LLM Planner] Using Ollama with model: {self.model_name}")

    def _init_gemini(self):
        """Initialize Gemini provider."""
        import google.generativeai as genai

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not found.")

        genai.configure(api_key=api_key)
        self.model_name = self.model_name or "gemini-2.5-flash"
        self.provider = genai.GenerativeModel(
            model_name=self.model_name,
            system_instruction=N_ISA_SYSTEM_PROMPT
        )
        self._is_gemini = True
        print(f"[LLM Planner] Using Gemini with model: {self.model_name}")

    def compile_task(self, user_prompt: str) -> List[str]:
        """
        Compile natural language intent into N-ISA instructions.
        """
        print(f"[LLM Planner] Compiling intent: '{user_prompt}'...")

        if self.provider_name == "ollama":
            return self.provider.compile_task(user_prompt, N_ISA_SYSTEM_PROMPT)
        else:
            # Gemini path
            response = self.provider.generate_content(
                user_prompt,
                generation_config=self._gemini_generation_config(temperature=0.0)
            )
            return self._parse_program(response.text)

    def yield_plan(self, cpu_state: dict, execution_history: list, user_intent: str) -> List[str]:
        """
        Handle YIELD: Generate next instructions based on CPU state.
        """
        print(f"[LLM Planner] Handling YIELD at PC={cpu_state['pc']}...")

        if self.provider_name == "ollama":
            return self.provider.yield_plan(
                cpu_state, execution_history, user_intent, YIELD_CONTEXT_PROMPT
            )
        else:
            # Gemini path
            context = YIELD_CONTEXT_PROMPT.format(
                pc=cpu_state['pc'],
                registers=cpu_state['registers'],
                stack=cpu_state['stack'],
                history='\n'.join(f"  {i}: {inst}" for i, inst in enumerate(execution_history[-10:])),
                intent=user_intent
            )
            response = self.provider.generate_content(
                context,
                generation_config=self._gemini_generation_config(temperature=0.1)
            )
            return self._parse_program(response.text)

    def _gemini_generation_config(self, temperature: float = 0.0):
        """Create Gemini generation config."""
        import google.generativeai as genai
        return genai.types.GenerationConfig(temperature=temperature)

    def _parse_program(self, text: str) -> List[str]:
        """Parse N-ISA instructions from text."""
        program = []
        for line in text.split('\n'):
            line = line.strip()
            if line and not line.startswith("//"):
                program.append(line)
        return program


# Factory function for convenience
def create_planner(
    provider: Optional[str] = None,
    model: Optional[str] = None
) -> LLMPlanner:
    """
    Create an LLM Planner with specified configuration.

    Args:
        provider: "ollama" or "gemini" (default: from env or "ollama")
        model: Model name (e.g., "llama3.2", "mistral", "gemini-2.5-flash")

    Examples:
        # Ollama with default model (llama3.2)
        planner = create_planner()

        # Ollama with specific model
        planner = create_planner(provider="ollama", model="codellama")

        # Gemini
        planner = create_planner(provider="gemini", model="gemini-2.5-flash")
    """
    return LLMPlanner(model_name=model, provider=provider)


# --- Testing the LLM Compiler ---
if __name__ == "__main__":
    # Default: Ollama (no API key needed)
    planner = create_planner()

    intent = "Create a program that counts down from 3 to 0 in register R1, then halts."
    compiled_code = planner.compile_task(intent)

    print("\n--- Compiled N-ISA Program ---")
    for i, inst in enumerate(compiled_code):
        print(f"{i}: {inst}")

    print("\n--- Testing Gemini Provider ---")
    gemini_planner = create_planner(provider="gemini")
    compiled_code2 = gemini_planner.compile_task(intent)
    print("\n--- Compiled N-ISA Program (Gemini) ---")
    for i, inst in enumerate(compiled_code2):
        print(f"{i}: {inst}")