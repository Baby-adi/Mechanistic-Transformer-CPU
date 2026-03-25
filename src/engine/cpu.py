import torch
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from architecture.transformers import MechanisticTransformerBlock
from architecture.alu import MechanisticALU, NeuralRippleCarryAdder
from engine.n_isa import NISACompiler


class TransformerCPU:
    """
    The Virtual Machine that executes N-ISA code using the Mechanistic Transformer.

    This CPU implements a von Neumann architecture where:
    - Registers and Memory form the "Context Tape" (RAM)
    - The Transformer block acts as the execution unit
    - The ALU (Feed-Forward Network) performs deterministic boolean/logic operations
    """
    def __init__(self, num_registers=4, memory_size=16, device="cpu"):
        self.device = torch.device(device)
        self.num_registers = num_registers
        self.memory_size = memory_size

        # State Arrays (The "Context Tape")
        self.registers = torch.zeros(num_registers, device=self.device)
        self.memory = torch.zeros(memory_size, device=self.device)
        self.pc = 0
        self.halted = False

        # Stack for subroutine support (R15 is stack pointer, grows downward)
        self.stack = []
        self.sp_register = 15 if num_registers > 15 else num_registers - 1

        # Hardware Layer: Mechanistic Transformer
        self.transformer = MechanisticTransformerBlock(
            num_registers=num_registers,
            device=self.device
        )

        # Direct ALU access for arithmetic operations
        self.alu = MechanisticALU(device=self.device)
        self.adder = NeuralRippleCarryAdder(self.alu, num_bits=8)

    def reset(self):
        """Reset CPU state to initial conditions."""
        self.registers.zero_()
        self.memory.zero_()
        self.pc = 0
        self.halted = False
        self.stack = []

    def step(self, instruction_str):
        """
        Execute a single instruction cycle.

        The instruction cycle follows classic fetch-decode-execute:
        1. Decode: Parse N-ISA instruction
        2. Execute: Route through Transformer hardware or native execution
        3. Write-back: Update registers/memory
        4. PC Update: Advance program counter (unless branch)

        Returns:
            True: Execution continues normally
            False: HALT encountered
            "YIELD": Control handed to LLM Planner
        """
        if self.halted:
            return False

        # 1. Decode
        inst = NISACompiler.parse(instruction_str)
        op = inst["opcode"]

        # 2. Execute
        if op == "HALT":
            self.halted = True
            return False

        elif op == "YIELD":
            # Hand control back to the LLM Planner
            return "YIELD"

        elif op == "NOP":
            # No operation - just increment PC (done automatically at end)
            pass

        elif op == "LOAD":
            # LOAD [Value] _ [Reg]
            dest_id = NISACompiler.reg_to_id(inst["dest"])
            self.registers[dest_id] = float(inst["arg1"])

        elif op == "MOV":
            # MOV [RegSrc] _ [RegDest]
            src_id = NISACompiler.reg_to_id(inst["arg1"])
            dest_id = NISACompiler.reg_to_id(inst["dest"])
            self.registers[dest_id] = self.registers[src_id]

        elif op in ["AND", "OR", "XOR", "NOT"]:
            # Route through Mechanistic Transformer Hardware
            arg1_id = NISACompiler.reg_to_id(inst["arg1"])
            arg2_id = 0 if inst["arg2"] == "_" else NISACompiler.reg_to_id(inst["arg2"])
            dest_id = NISACompiler.reg_to_id(inst["dest"])

            # Get values from registers
            val1 = self.registers[arg1_id].item()
            val2 = self.registers[arg2_id].item()

            # Route through ALU (pure boolean gates)
            alu_input = torch.tensor([[val1, val2]], device=self.device)
            result = self.alu(alu_input, op)

            # Write-back
            self.registers[dest_id] = float(result.item())

        elif op == "ADD":
            # ADD [RegA] [RegB] [RegDest]
            # MECHANISTIC: Uses Neural Ripple Carry Adder (pure boolean gates)
            arg1_id = NISACompiler.reg_to_id(inst["arg1"])
            arg2_id = NISACompiler.reg_to_id(inst["arg2"])
            dest_id = NISACompiler.reg_to_id(inst["dest"])

            # Convert to integers
            val1 = int(self.registers[arg1_id].item())
            val2 = int(self.registers[arg2_id].item())

            # Execute through neural ripple-carry adder
            result = self.adder.add(val1, val2)

            # Write-back
            self.registers[dest_id] = float(result)

        elif op == "SUB":
            # SUB [RegA] [RegB] [RegDest]
            # MECHANISTIC: Uses Neural Ripple Carry Adder with two's complement
            arg1_id = NISACompiler.reg_to_id(inst["arg1"])
            arg2_id = NISACompiler.reg_to_id(inst["arg2"])
            dest_id = NISACompiler.reg_to_id(inst["dest"])

            # Convert to integers
            val1 = int(self.registers[arg1_id].item())
            val2 = int(self.registers[arg2_id].item())

            # Execute through neural ripple-carry subtractor
            result = self.adder.sub(val1, val2)

            # Write-back
            self.registers[dest_id] = float(result)

        elif op == "JEQ":
            # JEQ [Reg1] [Reg2] [LineNumber]
            # Jump to line if Reg1 == Reg2
            val1 = self.registers[NISACompiler.reg_to_id(inst["arg1"])]
            val2 = self.registers[NISACompiler.reg_to_id(inst["arg2"])]
            if val1 == val2:
                self.pc = int(inst["dest"])
                return True  # Skip standard PC increment

        elif op == "PUSH":
            # PUSH [Reg] _ _
            # Push register value onto stack
            src_id = NISACompiler.reg_to_id(inst["arg1"])
            value = self.registers[src_id].item()
            self.stack.append(value)
            # Update stack pointer if using dedicated register
            if self.sp_register < self.num_registers:
                self.registers[self.sp_register] = len(self.stack)

        elif op == "POP":
            # POP [Reg] _ _
            # Pop value from stack into register
            if self.stack:
                value = self.stack.pop()
                dest_id = NISACompiler.reg_to_id(inst["arg1"])
                self.registers[dest_id] = value
                # Update stack pointer
                if self.sp_register < self.num_registers:
                    self.registers[self.sp_register] = len(self.stack)

        elif op == "CALL":
            # CALL [LineNumber] _ _
            # Call subroutine at line number
            return_addr = self.pc + 1
            self.stack.append(return_addr)
            self.pc = int(inst["arg1"])
            # Update stack pointer
            if self.sp_register < self.num_registers:
                self.registers[self.sp_register] = len(self.stack)
            return True  # Skip standard PC increment

        elif op == "RET":
            # RET _ _ _
            # Return from subroutine
            if self.stack:
                return_addr = int(self.stack.pop())
                self.pc = return_addr
                # Update stack pointer
                if self.sp_register < self.num_registers:
                    self.registers[self.sp_register] = len(self.stack)
                return True  # Skip standard PC increment

        # 3. Increment Program Counter
        self.pc += 1
        return True

    def execute_program(self, program, max_cycles=1000):
        """
        Execute a full N-ISA program.

        Args:
            program: List of N-ISA instruction strings
            max_cycles: Maximum execution cycles to prevent infinite loops

        Returns:
            dict with execution results
        """
        self.reset()
        trace = []
        cycles = 0

        while not self.halted and self.pc < len(program) and cycles < max_cycles:
            instruction = program[self.pc]

            # Record pre-execution state
            state_before = {
                'pc': self.pc,
                'registers': self.registers.clone().tolist(),
                'instruction': instruction
            }

            # Execute instruction
            result = self.step(instruction)

            # Record post-execution state
            trace.append({
                **state_before,
                'result': result,
                'registers_after': self.registers.clone().tolist()
            })

            if result == "YIELD":
                break
            elif result == False:  # HALT
                break

            cycles += 1

        return {
            'trace': trace,
            'final_registers': self.registers.tolist(),
            'cycles': cycles,
            'halted': self.halted,
            'pc': self.pc
        }

    def print_state(self):
        """Print current CPU state."""
        print(f"PC: {self.pc:02d} | Regs: {self.registers.tolist()} | Stack: {self.stack}")

    def get_state_dict(self):
        """Get serializable CPU state."""
        return {
            'pc': self.pc,
            'registers': self.registers.tolist(),
            'memory': self.memory.tolist(),
            'stack': self.stack,
            'halted': self.halted
        }

    def load_state_dict(self, state):
        """Load CPU state from dict."""
        self.pc = state['pc']
        self.registers = torch.tensor(state['registers'], device=self.device)
        self.memory = torch.tensor(state['memory'], device=self.device)
        self.stack = state['stack']
        self.halted = state['halted']
