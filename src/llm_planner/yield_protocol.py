"""
YIELD Protocol Implementation

Handles the handoff between deterministic CPU and probabilistic LLM planner.
"""
import json
from typing import Callable, Optional


class YIELDProtocol:
    """
    YIELD (Yielding Execution and Instruction Loading via Delegation)

    The protocol defines the handoff mechanism where the deterministic
    transformer CPU serializes its state and pauses execution to allow
    an external LLM to analyze and provide the next N-ISA instructions.
    """

    def __init__(self, llm_provider: Optional[Callable] = None):
        """
        Args:
            llm_provider: Callable that takes a prompt string and returns
                         LLM response (list of N-ISA instructions)
        """
        self.llm_provider = llm_provider
        self.handoff_count = 0
        self.history = []

    def format_prompt(self, cpu_state: dict, user_intent: str = "") -> str:
        """
        Format CPU state and intent into LLM prompt.

        Returns structured prompt for LLM consumption.
        """
        prompt = """You are a neural CPU compiler. The hardware state is provided below.
        Your task: Generate the next N-ISA instruction(s) to progress toward the user's goal.

        N-ISA INSTRUCTION SET:
        - ADD Rdest Rsrc1 Rsrc2    : Rdest = Rsrc1 + Rsrc2
        - SUB Rdest Rsrc1 Rsrc2    : Rdest = Rsrc1 - Rsrc2
        - AND Rdest Rsrc1 Rsrc2    : Rdest = Rsrc1 AND Rsrc2
        - OR Rdest Rsrc1 Rsrc2     : Rdest = Rsrc1 OR Rsrc2
        - XOR Rdest Rsrc1 Rsrc2    : Rdest = Rsrc1 XOR Rsrc2
        - NOT Rdest Rsrc           : Rdest = NOT Rsrc
        - MOV Rdest Rsrc           : Rdest = Rsrc
        - LOAD value Rdest         : Rdest = value
        - PUSH Rsrc                : Push Rsrc to stack
        - POP Rdest                : Pop stack to Rdest
        - CALL line                : Call subroutine at line
        - RET                      : Return from subroutine
        - JMP line                 : Jump to line
        - JEQ R1 R2 line           : Jump if R1 == R2
        - JNE R1 R2 line           : Jump if R1 != R2
        - YIELD                    : Pause for external input
        - HALT                     : Stop execution

        """

        # Add current CPU state
        prompt += "=" * 50 + "\n"
        prompt += "CURRENT CPU STATE:\n"
        prompt += f"  PC (Program Counter): {cpu_state['pc']}\n"
        prompt += f"  Stack Pointer: {cpu_state['stack_pointer']}\n"
        prompt += "  Registers:\n"
        for reg, val in cpu_state['registers'].items():
            if val != 0 or reg == 'R15':
                prompt += f"    {reg} = {int(val)}\n"

        if cpu_state.get('stack_contents'):
            prompt += f"  Stack (top): {cpu_state['stack_contents'][-3:]}\n"

        prompt += f"  Next Instruction: {cpu_state['next_instruction']}\n"
        prompt += "=" * 50 + "\n\n"

        if user_intent:
            prompt += f"USER GOAL: {user_intent}\n\n"

        prompt += "Provide the next N-ISA instruction(s) as a comma-separated list:\n"
        prompt += "Example: LOAD 10 R0, ADD R0 R1 R2, HALT\n"
        prompt += "\nResponse: "

        return prompt

    def parse_llm_response(self, response: str) -> list[str]:
        """
        Parse LLM response into list of N-ISA instructions.

        Handles various response formats:
        - "ADD R1 R2 R3, LOAD 5 R0"
        - ["ADD R1 R2 R3", "LOAD 5 R0"]
        - ADD R1 R2 R3\nLOAD 5 R0
        """
        if not response or not isinstance(response, str):
            return []

        # Remove brackets and quotes if present
        response = response.strip().strip('[]"\'')

        # Split by comma or newline
        if ',' in response:
            instructions = [i.strip() for i in response.split(',')]
        elif '\n' in response:
            instructions = [i.strip() for i in response.split('\n')]
        else:
            instructions = [response.strip()]

        # Filter out empty strings and comments
        valid_instructions = []
        for instr in instructions:
            instr = instr.strip()
            if instr and not instr.startswith('#') and not instr.startswith('//'):
                valid_instructions.append(instr)

        return valid_instructions

    def execute_handoff(self, cpu, user_intent: str = "") -> dict:
        """
        Execute complete YIELD handoff cycle.

        1. Serialize CPU state
        2. Format prompt
        3. Call LLM provider
        4. Parse response
        5. Load new instructions into CPU

        Returns:
            dict with handoff details
        """
        if self.llm_provider is None:
            raise RuntimeError("No LLM provider configured for YIELD protocol")

        # Step 1: Serialize state
        cpu_state = cpu.serialize_state()

        # Step 2: Format prompt
        prompt = self.format_prompt(cpu_state, user_intent)

        # Step 3: Call LLM
        llm_response = self.llm_provider(prompt)

        # Step 4: Parse response
        new_instructions = self.parse_llm_response(llm_response)

        # Step 5: Load into CPU
        cpu.load_state_from_llm_response(new_instructions)

        # Record handoff
        self.handoff_count += 1
        self.history.append({
            'handoff_id': self.handoff_count,
            'state': cpu_state,
            'intent': user_intent,
            'prompt': prompt,
            'response': llm_response,
            'instructions': new_instructions
        })

        return {
            'handoff_id': self.handoff_count,
            'new_instructions': new_instructions,
            'cpu_state': cpu_state
        }

    def get_history(self) -> list[dict]:
        """Get full handoff history."""
        return self.history

    def save_history(self, filepath: str):
        """Save handoff history to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=2)


# Simple Ollama-compatible provider
def create_ollama_provider(model="llama3.2", base_url="http://localhost:11434"):
    """
    Create LLM provider function for Ollama API.
    """
    import requests

    def ollama_provider(prompt: str) -> str:
        try:
            response = requests.post(
                f"{base_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False
                }
            )
            response.raise_for_status()
            return response.json().get("response", "")
        except Exception as e:
            return f"HALT  # Error: {str(e)}"

    return ollama_provider


# Mock provider for testing
def create_mock_provider(fixed_response: str = "HALT"):
    """Create mock LLM provider that always returns fixed response."""
    def mock_provider(prompt: str) -> str:
        return fixed_response
    return mock_provider
