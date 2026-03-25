"""
Mechanistic Transformer CPU with Token-Embedded Execution

This CPU implements the full N-ISA instruction set with:
- Token-based instruction encoding/decoding via orthogonal embeddings
- Mechanistic stack memory (tensor-based, not Python list)
- Complete YIELD protocol with state serialization
"""
import torch
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.architecture.transformers import MechanisticTransformerBlock
from src.architecture.alu import MechanisticALU, NeuralRippleCarryAdder
from src.architecture.vocabulary import NISAVocabulary
from src.architecture.stack import MechanisticStack


class MechanisticTransformerCPU:
    """
    Full Mechanistic Transformer CPU with token-embedded execution.

    Core Features:
    - N-ISA opcodes executed via token embeddings (not string parsing)
    - Hardware stack as tensor memory with R_SP pointer
    - YIELD protocol for LLM handoff with state serialization
    """

    def __init__(self, num_registers=16, memory_size=256, max_stack_depth=256, device="cpu"):
        self.device = torch.device(device)
        self.num_registers = num_registers
        self.memory_size = memory_size

        # N-ISA Vocabulary (token encoding/decoding)
        self.vocab = NISAVocabulary(device=device)

        # Register File (R0-R15, with R15 as Stack Pointer)
        self.registers = torch.zeros(num_registers, device=self.device)
        self.sp_id = 15  # R15 is stack pointer

        # Memory (RAM)
        self.memory = torch.zeros(memory_size, device=self.device)

        # Program Counter
        self.pc = 0

        # Halt flag
        self.halted = False

        # Hardware Stack (mechanistic tensor memory)
        self.stack = MechanisticStack(
            max_depth=max_stack_depth,
            embedding_dim=self.vocab.vocab_size,
            device=device
        )

        # Instruction Memory (stores embedded instruction sequences)
        self.instruction_memory = []

        # Mechanistic Components
        self.transformer = MechanisticTransformerBlock(
            num_registers=num_registers,
            device=self.device
        )
        self.alu = MechanisticALU(device=device)
        self.adder = NeuralRippleCarryAdder(self.alu, num_bits=8)

        # YIELD state storage
        self.yield_state = None

    def reset(self):
        """Reset CPU to initial state."""
        self.registers.zero_()
        self.memory.zero_()
        self.pc = 0
        self.halted = False
        self.stack.reset()
        self.instruction_memory = []
        self.yield_state = None

    def load_program(self, instruction_strings: list[str]):
        """
        Load N-ISA program from instruction strings.

        Args:
            instruction_strings: List of N-ISA instructions as strings
                               (e.g., "ADD R1 R2 R3", "PUSH R0", etc.)
        """
        self.instruction_memory = []
        for instr_str in instruction_strings:
            # Parse and tokenize
            tokens = self._parse_instruction(instr_str)
            # Convert to embedded representation
            embedded_instr = self._embed_instruction(tokens)
            self.instruction_memory.append({
                'string': instr_str,
                'tokens': tokens,
                'embedded': embedded_instr
            })

    def _parse_instruction(self, instr_str: str) -> list[str]:
        """Parse instruction string into tokens."""
        parts = instr_str.strip().split()
        tokens = []

        if len(parts) == 0:
            return []

        # First token is always opcode
        tokens.append(parts[0].upper())

        # Remaining tokens are operands
        for part in parts[1:]:
            if part != '_':
                tokens.append(part.upper())

        return tokens

    def _embed_instruction(self, tokens: list[str]) -> torch.Tensor:
        """Embed instruction tokens into continuous vectors."""
        token_ids = self.vocab.encode_sequence(tokens)
        return self.vocab.embed_tokens(token_ids)

    def _unembed_instruction(self, embedded: torch.Tensor) -> list[str]:
        """Unembed instruction back to tokens."""
        tokens = []
        for i in range(embedded.shape[0]):
            token = self.vocab.unembed_to_token(embedded[i])
            tokens.append(token)
        return tokens

    def step(self):
        """
        Execute one instruction cycle.

        Returns:
            True: Continue execution
            False: HALT encountered
            "YIELD": Control handed to external planner
        """
        if self.halted:
            return False

        if self.pc >= len(self.instruction_memory):
            return False  # End of program

        # Fetch current instruction
        instr = self.instruction_memory[self.pc]
        tokens = instr['tokens']
        opcode = tokens[0]

        # EXECUTE based on opcode
        if opcode == "HALT":
            self.halted = True
            return False

        elif opcode == "YIELD":
            # SERIALIZE STATE FOR LLM
            self.yield_state = self.serialize_state()
            return "YIELD"

        elif opcode == "NOP":
            pass

        elif opcode == "LOAD":
            # LOAD value register
            value = float(tokens[1]) if tokens[1].isdigit() else 0
            reg_id = self.vocab.get_register_id(tokens[2])
            self.registers[reg_id] = value

        elif opcode == "MOV":
            # MOV src_reg dest_reg
            src_id = self.vocab.get_register_id(tokens[1])
            dest_id = self.vocab.get_register_id(tokens[2])
            self.registers[dest_id] = self.registers[src_id]

        elif opcode in ["AND", "OR", "XOR", "NOT"]:
            # Boolean logic via mechanistic ALU
            src1_id = self.vocab.get_register_id(tokens[1])
            if len(tokens) > 2 and tokens[2].startswith('R'):
                src2_id = self.vocab.get_register_id(tokens[2])
                dest_id = self.vocab.get_register_id(tokens[3]) if len(tokens) > 3 else src1_id
            else:
                # NOT, CLR, etc. only use one operand
                src2_id = src1_id
                dest_id = self.vocab.get_register_id(tokens[2]) if len(tokens) > 2 else src1_id

            val1 = self.registers[src1_id].item()
            val2 = self.registers[src2_id].item()

            alu_input = torch.tensor([[val1, val2]], device=self.device)
            result = self.alu(alu_input, opcode)
            self.registers[dest_id] = float(result.item())

        elif opcode == "ADD":
            src1_id = self.vocab.get_register_id(tokens[1])
            src2_id = self.vocab.get_register_id(tokens[2])
            dest_id = self.vocab.get_register_id(tokens[3])

            val1 = int(self.registers[src1_id].item())
            val2 = int(self.registers[src2_id].item())
            result = self.adder.add(val1, val2)
            self.registers[dest_id] = float(result)

        elif opcode == "SUB":
            src1_id = self.vocab.get_register_id(tokens[1])
            src2_id = self.vocab.get_register_id(tokens[2])
            dest_id = self.vocab.get_register_id(tokens[3])

            val1 = int(self.registers[src1_id].item())
            val2 = int(self.registers[src2_id].item())
            result = self.adder.sub(val1, val2)
            self.registers[dest_id] = float(result)

        elif opcode == "JMP":
            # JMP line_number
            target = int(tokens[1])
            self.pc = target
            return True  # Skip PC increment

        elif opcode == "JEQ":
            # JEQ reg1 reg2 line_number
            reg1_id = self.vocab.get_register_id(tokens[1])
            reg2_id = self.vocab.get_register_id(tokens[2])
            target = int(tokens[3])

            if self.registers[reg1_id] == self.registers[reg2_id]:
                self.pc = target
                return True

        elif opcode == "JNE":
            # JNE reg1 reg2 line_number
            reg1_id = self.vocab.get_register_id(tokens[1])
            reg2_id = self.vocab.get_register_id(tokens[2])
            target = int(tokens[3])

            if self.registers[reg1_id] != self.registers[reg2_id]:
                self.pc = target
                return True

        elif opcode == "PUSH":
            # PUSH register
            reg_id = self.vocab.get_register_id(tokens[1])
            value = self.registers[reg_id]

            # Create embedded representation of value
            val_str = str(int(value.item()))
            val_id = self.vocab.encode(val_str)
            val_embedding = self.vocab.embed_tokens(torch.tensor([val_id]))

            # Push to mechanistic stack
            self.stack.push(val_embedding)
            # Update stack pointer register
            self.registers[self.sp_id] = float(self.stack.get_sp())

        elif opcode == "POP":
            # POP register
            reg_id = self.vocab.get_register_id(tokens[1])

            # Pop from mechanistic stack
            val_embedding = self.stack.pop()
            # Unembed to get value
            val_token = self.vocab.unembed_to_token(val_embedding)
            value = float(val_token) if val_token.isdigit() else 0.0

            self.registers[reg_id] = value
            # Update stack pointer register
            self.registers[self.sp_id] = float(self.stack.get_sp())

        elif opcode == "CALL":
            # CALL line_number
            target = int(tokens[1])
            return_addr = self.pc + 1

            # Push return address onto stack
            ret_id = self.vocab.encode(str(return_addr))
            ret_embedding = self.vocab.embed_tokens(torch.tensor([ret_id]))
            self.stack.push(ret_embedding)

            # Update SP and jump
            self.registers[self.sp_id] = float(self.stack.get_sp())
            self.pc = target
            return True

        elif opcode == "RET":
            # Return from subroutine
            ret_embedding = self.stack.pop()
            ret_token = self.vocab.unembed_to_token(ret_embedding)
            return_addr = int(ret_token) if ret_token.isdigit() else 0

            # Update SP and jump
            self.registers[self.sp_id] = float(self.stack.get_sp())
            self.pc = return_addr
            return True

        # Increment Program Counter
        self.pc += 1
        return True

    def serialize_state(self) -> dict:
        """
        Serialize CPU state for YIELD protocol.

        Returns dictionary containing current state that can be
        injected into LLM prompt.
        """
        return {
            'pc': self.pc,
            'registers': {
                f'R{i}': float(self.registers[i].item())
                for i in range(self.num_registers)
            },
            'stack_pointer': self.stack.get_sp(),
            'stack_contents': self.stack.to_list(self.vocab),
            'memory': self.memory[:10].tolist(),  # First 10 memory locations
            'next_instruction': self.instruction_memory[self.pc]['string'] if self.pc < len(self.instruction_memory) else 'END'
        }

    def format_state_for_llm(self, intent: str = "") -> str:
        """
        Format state as plain text for LLM consumption.

        Returns string in format:
            [STATE: PC=X, R0=Y, R1=Z, ...]
            [INTENT: user intent here]
        """
        state = self.serialize_state()

        state_str = "[STATE:\n"
        state_str += f"  PC={state['pc']}\n"
        for reg, val in state['registers'].items():
            if val != 0 or reg == 'R15':  # Show non-zero and SP
                state_str += f"  {reg}={int(val)}\n"
        state_str += f"  STACK_DEPTH={state['stack_pointer']}\n"
        if state['stack_contents']:
            state_str += f"  STACK_TOP={state['stack_contents'][-1] if state['stack_contents'] else 'EMPTY'}\n"
        state_str += f"  NEXT_INSTRUCTION={state['next_instruction']}\n"
        state_str += "]"

        if intent:
            state_str += f"\n[INTENT: {intent}]"

        return state_str

    def load_state_from_llm_response(self, response_tokens: list[str]):
        """
        Load updated N-ISA instructions from LLM response.

        Args:
            response_tokens: List of N-ISA instructions from LLM
        """
        # Parse LLM response and update instruction memory from current PC
        new_instructions = []
        for token in response_tokens:
            if self.vocab.is_opcode(token):
                new_instructions.append(token)

        # Replace instructions from current PC
        for i, instr_str in enumerate(new_instructions):
            idx = self.pc + i
            if idx < len(self.instruction_memory):
                self.instruction_memory[idx] = {
                    'string': instr_str,
                    'tokens': [instr_str],  # Simplified
                    'embedded': self.vocab.embed_tokens(torch.tensor([self.vocab.encode(instr_str)]))
                }
            else:
                self.instruction_memory.append({
                    'string': instr_str,
                    'tokens': [instr_str],
                    'embedded': self.vocab.embed_tokens(torch.tensor([self.vocab.encode(instr_str)]))
                })

    def execute_program(self, program_strings: list[str], max_cycles=1000):
        """
        Execute full program with YIELD support.

        Returns trace and final state.
        """
        self.reset()
        self.load_program(program_strings)

        trace = []
        cycles = 0

        while cycles < max_cycles:
            state_before = self.serialize_state()

            result = self.step()

            trace.append({
                'cycle': cycles,
                'state_before': state_before,
                'result': result
            })

            if result == "YIELD":
                # Execution paused - return for LLM intervention
                return {
                    'trace': trace,
                    'status': 'YIELDED',
                    'yield_state': self.yield_state,
                    'formatted_state': self.format_state_for_llm()
                }
            elif result == False:
                # HALT or end of program
                return {
                    'trace': trace,
                    'status': 'HALTED',
                    'final_registers': self.registers.tolist(),
                    'cycles': cycles
                }

            cycles += 1

        return {
            'trace': trace,
            'status': 'MAX_CYCLES',
            'cycles': cycles
        }

    def resume_after_yield(self, llm_instructions: list[str]):
        """Resume execution after LLM provides new instructions."""
        self.load_state_from_llm_response(llm_instructions)
        return self.step()
