"""
Experiment 1: Mechanistic Boolean Gates

Validates that the ALU correctly implements AND, OR, XOR, NOT
using deterministic PyTorch tensor operations (no training required).
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from src.architecture.alu import MechanisticALU


def test_boolean_gates():
    """Test all boolean gates with truth tables."""
    print("=" * 60)
    print("EXPERIMENT 1: Mechanistic Boolean Gates")
    print("=" * 60)

    alu = MechanisticALU()

    # Test AND gate truth table
    print("\n--- AND Gate ---")
    and_tests = [
        ([0.0, 0.0], 0.0),
        ([0.0, 1.0], 0.0),
        ([1.0, 0.0], 0.0),
        ([1.0, 1.0], 1.0),
    ]
    all_passed = True
    for inputs, expected in and_tests:
        result = alu(torch.tensor(inputs), "AND").item()
        status = "✓" if result == expected else "✗"
        print(f"  {status} AND({int(inputs[0])}, {int(inputs[1])}) = {int(result)} (expected {int(expected)})")
        if result != expected:
            all_passed = False

    # Test OR gate truth table
    print("\n--- OR Gate ---")
    or_tests = [
        ([0.0, 0.0], 0.0),
        ([0.0, 1.0], 1.0),
        ([1.0, 0.0], 1.0),
        ([1.0, 1.0], 1.0),
    ]
    for inputs, expected in or_tests:
        result = alu(torch.tensor(inputs), "OR").item()
        status = "✓" if result == expected else "✗"
        print(f"  {status} OR({int(inputs[0])}, {int(inputs[1])}) = {int(result)} (expected {int(expected)})")
        if result != expected:
            all_passed = False

    # Test XOR gate truth table
    print("\n--- XOR Gate ---")
    xor_tests = [
        ([0.0, 0.0], 0.0),
        ([0.0, 1.0], 1.0),
        ([1.0, 0.0], 1.0),
        ([1.0, 1.0], 0.),
    ]
    for inputs, expected in xor_tests:
        result = alu(torch.tensor(inputs), "XOR").item()
        status = "✓" if result == expected else "✗"
        print(f"  {status} XOR({int(inputs[0])}, {int(inputs[1])}) = {int(result)} (expected {int(expected)})")
        if result != expected:
            all_passed = False

    # Test NOT gate
    print("\n--- NOT Gate ---")
    not_tests = [
        ([0.0, 0.0], 1.0),
        ([1.0, 0.0], 0.0),
    ]
    for inputs, expected in not_tests:
        result = alu(torch.tensor(inputs), "NOT").item()
        status = "✓" if result == expected else "✗"
        print(f"  {status} NOT({int(inputs[0])}) = {int(result)} (expected {int(expected)})")
        if result != expected:
            all_passed = False

    print("\n" + "=" * 60)
    if all_passed:
        print("✅ ALL BOOLEAN GATES OPERATING CORRECTLY")
    else:
        print("❌ SOME TESTS FAILED")
    print("=" * 60)

    return all_passed


if __name__ == "__main__":
    success = test_boolean_gates()
    sys.exit(0 if success else 1)
