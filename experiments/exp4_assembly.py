"""
Experiment 4: Full Assembly Program Execution

Demonstrates running complete N-ISA assembly programs on the
Transformer CPU including arithmetic, control flow, and stack operations.
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.engine.cpu import TransformerCPU


def run_countdown_program():
    """
    Countdown from 5 to 0 using a loop.
    Demonstrates: LOAD, SUB, JEQ, unconditional jump, HALT
    """
    print("=" * 60)
    print("EXPERIMENT 4: Full Assembly Program (Countdown Loop)")
    print("=" * 60)

    cpu = TransformerCPU(num_registers=8, device="cpu")
    cpu.reset()

    # Countdown program: R1 counts from 5 to 0
    program = [
        "LOAD 5 _ R1",   # 0: Initialize counter to 5
        "LOAD 1 _ R2",   # 1: Constant 1 for decrement
        "LOAD 0 _ R0",   # 2: R0 = 0 (for comparison)
        "JEQ R1 R0 8",   # 3: If counter == 0, jump to halt (line 8)
        "SUB R1 R2 R1",  # 4: counter = counter - 1
        "JEQ R0 R0 3",   # 5: Unconditional jump back to line 3
        "NOP _ _ _",     # 6: Padding
        "NOP _ _ _",     # 7: Padding
        "HALT _ _ _",    # 8: Halt
    ]

    print("\nProgram:")
    for i, inst in enumerate(program):
        print(f"  {i:02d}: {inst}")

    print("\nExecution trace:")
    cycles = 0
    max_cycles = 50

    while not cpu.halted and cycles < max_cycles:
        inst = program[cpu.pc]
        print(f"  PC={cpu.pc:02d}: {inst:20s} | ", end="")
        cpu.step(inst)
        print(f"Regs=[{', '.join(f'{r:.0f}' for r in cpu.registers[:4])}]")
        cycles += 1

    print("\n" + "=" * 60)
    if cpu.halted:
        print(f"COUNTDOWN COMPLETE: R1 = {int(cpu.registers[1].item())}")
        print(f"Executed in {cycles} cycles")
    else:
        print("EXECUTION TIMEOUT")
    print("=" * 60)

    return cpu.halted and int(cpu.registers[1].item()) == 0


if __name__ == "__main__":
    success = run_countdown_program()
    sys.exit(0 if success else 1)
