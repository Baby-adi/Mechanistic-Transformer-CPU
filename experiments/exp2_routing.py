"""
Experiment 2: Token Routing via Attention Mechanism

Demonstrates how the transformer routes instructions through
different computational paths based on opcode embeddings.
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from src.architecture.transformers import MechanisticTransformerBlock


def demonstrate_routing():
    """Show how different opcodes activate different attention patterns."""
    print("=" * 60)
    print("EXPERIMENT 2: Token Routing via Attention")
    print("=" * 60)

    # Test instructions to route
    test_cases = [
        ("ADD R1 R2 R3", "Arithmetic: ADD two registers"),
        ("AND R1 R2 R3", "Logic: AND operation"),
        ("LOAD 5 _ R1", "Data movement: LOAD immediate value"),
    ]

    print("\nRouting different instruction types through attention mechanism:\n")

    # Initialize transformer
    transformer = MechanisticTransformerBlock(num_registers=4, d_model=64, num_heads=4)
    transformer.eval()

    # Initialize register values
    registers = torch.tensor([0.0, 5.0, 10.0, 0.0])

    for instruction, description in test_cases:
        print(f"Instruction: {instruction}")
        print(f"  Type: {description}")

        # Process through transformer
        with torch.no_grad():
            output = transformer(instruction_str=instruction, register_values=registers)

        # Show routing results
        if isinstance(output, dict):
            print(f"  Opcode: {output.get('opcode', 'N/A')}")
            print(f"  Args: {output.get('args', [])}")
            print(f"  Registers updated: {output.get('next_pc', 'N/A')}")
        print()

    print("=" * 60)
    print("TOKEN ROUTING DEMONSTRATED")
    print("=" * 60)


if __name__ == "__main__":
    demonstrate_routing()
