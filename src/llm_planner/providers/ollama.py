"""
Ollama provider for local/cloud LLM inference.

Configure OLLAMA_HOST environment variable to point to your Ollama instance:
- Local: http://localhost:11434 (default)
- Cloud/Remote: http://your-server:11434
"""
import os
from typing import List, Optional

try:
    import ollama
except ImportError:
    raise ImportError(
        "Ollama client not installed. Run: pip install ollama"
    )


class OllamaProvider:
    """
    LLM provider using Ollama API for local or cloud-hosted models.

    This provider supports the Hybrid Neuro-Symbolic Architecture by
    enabling deterministic compilation with locally-hosted or cloud-based
    open-source models, without relying on proprietary APIs.
    """

    DEFAULT_MODEL = "llama3.2"
    DEFAULT_HOST = "http://localhost:11434"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: Optional[str] = None,
        temperature: float = 0.0,
        num_predict: int = 256
    ):
        """
        Initialize Ollama provider.

        Args:
            model: Model name (e.g., "llama3.2", "mistral", "codellama")
            host: Ollama server URL (defaults to OLLAMA_HOST env var or localhost)
            temperature: Sampling temperature (0.0 for deterministic)
            num_predict: Maximum tokens to generate
        """
        self.model = model
        self.host = host or os.environ.get("OLLAMA_HOST", self.DEFAULT_HOST)
        self.temperature = temperature
        self.num_predict = num_predict

        # Configure Ollama client
        self.client = ollama.Client(host=self.host)

        # Verify model is available
        self._ensure_model_available()

    def _ensure_model_available(self):
        """Check if model is available, pull if not."""
        try:
            self.client.show(self.model)
        except ollama.ResponseError:
            print(f"[Ollama] Model '{self.model}' not found. Pulling...")
            self.client.pull(self.model)
            print(f"[Ollama] Model '{self.model}' ready.")

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        Generate text from prompt.

        Args:
            prompt: User prompt
            system_prompt: Optional system instruction

        Returns:
            Generated text
        """
        # Combine system and user prompt for models that work better with generate API
        full_prompt = ""
        if system_prompt:
            full_prompt += f"{system_prompt}\n\n"
        full_prompt += f"User request: {prompt}\n\nN-ISA instructions:"

        # Use generate API instead of chat - works better with deepseek-r1
        response = self.client.generate(
            model=self.model,
            prompt=full_prompt,
            options={
                "temperature": self.temperature,
                "num_predict": self.num_predict,
            }
        )

        return response["response"].strip()

    def compile_task(self, user_prompt: str, system_prompt: str) -> List[str]:
        """
        Compile natural language intent into N-ISA instructions.

        Args:
            user_prompt: Natural language request
            system_prompt: N-ISA system prompt

        Returns:
            List of N-ISA instruction strings
        """
        print(f"[Ollama/{self.model}] Compiling: '{user_prompt[:50]}...'")

        response = self.generate(user_prompt, system_prompt)

        # Parse instructions from response
        program = []
        for line in response.split('\n'):
            line = line.strip()
            if line and not line.startswith("//") and not line.startswith("```"):
                # Clean up any markdown formatting
                line = line.replace("`", "").strip()
                if line:
                    program.append(line)

        print(f"[Ollama] Generated {len(program)} instructions.")
        return program

    def yield_plan(
        self,
        cpu_state: dict,
        execution_history: List[str],
        user_intent: str,
        system_prompt: str
    ) -> List[str]:
        """
        Generate next instructions based on CPU state (YIELD protocol).

        Args:
            cpu_state: Current CPU state dict
            execution_history: Previous instructions executed
            user_intent: Original user request
            system_prompt: YIELD context prompt

        Returns:
            List of new N-ISA instructions
        """
        print(f"[Ollama/{self.model}] Handling YIELD at PC={cpu_state['pc']}...")

        # Build context
        context = f"""CPU STATE:
- PC: {cpu_state['pc']}
- Registers: {cpu_state['registers']}
- Stack: {cpu_state['stack']}

EXECUTION HISTORY:
"""
        for i, inst in enumerate(execution_history[-10:]):
            context += f"  {i}: {inst}\n"

        context += f"\nORIGINAL INTENT: {user_intent}"

        # Combine with system prompt
        full_system = system_prompt + "\n\n" + context

        response = self.generate(
            "Generate the next N-ISA instructions based on the current state.",
            full_system
        )

        # Parse instructions
        new_instructions = []
        for line in response.split('\n'):
            line = line.strip()
            if line and not line.startswith("//") and not line.startswith("```"):
                line = line.replace("`", "").strip()
                if line:
                    new_instructions.append(line)

        print(f"[Ollama] Generated {len(new_instructions)} new instructions.")
        return new_instructions


# Factory function for easy instantiation
def create_ollama_planner(
    model: str = "llama3.2",
    host: Optional[str] = None,
    temperature: float = 0.0
) -> "OllamaProvider":
    """Create an Ollama provider with specified configuration."""
    return OllamaProvider(model=model, host=host, temperature=temperature)
