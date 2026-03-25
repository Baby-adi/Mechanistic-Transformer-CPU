import torch
import unittest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.architecture.transformers import MechanisticTransformerBlock, tokenize, detokenize, VOCABULARY


class TestTokenVocabulary(unittest.TestCase):
    """Tests for the N-ISA token vocabulary."""

    def test_opcodes_in_vocab(self):
        """Core opcodes should be in vocabulary."""
        opcodes = ['ADD', 'SUB', 'AND', 'OR', 'XOR', 'NOT', 'LOAD', 'MOV', 'JEQ', 'HALT', 'YIELD']
        for op in opcodes:
            self.assertIn(op, VOCABULARY, f"{op} not in vocabulary")

    def test_registers_in_vocab(self):
        """Registers R0-R15 should be in vocabulary."""
        for i in range(16):
            self.assertIn(f'R{i}', VOCABULARY, f"R{i} not in vocabulary")

    def test_tokenize_roundtrip(self):
        """Tokenizing and detokenizing should preserve instruction."""
        inst = "ADD R1 R2 R3"
        tokens = tokenize(inst)
        reconstructed = detokenize(tokens)
        self.assertEqual(inst, reconstructed)


class TestMechanisticTransformerTokenExecution(unittest.TestCase):
    """
    Tests for the token-based Mechanistic Transformer.

    This validates Methodology A: Token-Embedded Autoregressive Execution.
    The Transformer processes N-ISA instructions as token sequences through
    proper embedding, attention routing, and unembedding layers.
    """

    def setUp(self):
        self.transformer = MechanisticTransformerBlock(num_registers=4, device="cpu")
        # Initial State: R0=0.0, R1=1.0, R2=1.0, R3=0.0
        self.memory_state = torch.tensor([0.0, 1.0, 1.0, 0.0])

    def test_tokenize_instruction(self):
        """Test that instructions are properly tokenized."""
        tokens = tokenize("ADD R1 R2 R3")
        self.assertEqual(len(tokens), 4)
        self.assertEqual(tokens[0], VOCABULARY['ADD'])
        self.assertEqual(tokens[1], VOCABULARY['R1'])
        self.assertEqual(tokens[2], VOCABULARY['R2'])
        self.assertEqual(tokens[3], VOCABULARY['R3'])

    def test_forward_and_logic(self):
        """Test AND logic through token-based execution."""
        # R1=1.0 AND R2=1.0 should equal 1.0
        result = self.transformer.forward("AND R1 R2 R3", self.memory_state)
        self.assertEqual(result['opcode'], 'AND')
        self.assertEqual(result['result_value'], 1.0)

    def test_forward_xor_logic(self):
        """Test XOR logic: 1 XOR 1 = 0."""
        result = self.transformer.forward("XOR R1 R2 R3", self.memory_state)
        self.assertEqual(result['opcode'], 'XOR')
        self.assertEqual(result['result_value'], 0.0)

    def test_forward_or_logic(self):
        """Test OR logic with different inputs."""
        # R0=0.0 OR R3=0.0 = 0.0
        result = self.transformer.forward("OR R0 R3 R3", self.memory_state)
        self.assertEqual(result['result_value'], 0.0)

        # R1=1.0 OR R3=0.0 = 1.0
        result = self.transformer.forward("OR R1 R3 R3", self.memory_state)
        self.assertEqual(result['result_value'], 1.0)

    def test_mechanistic_add(self):
        """Test neural ripple-carry addition through token execution."""
        # Set up registers: R1=5, R2=7, expect R3=12
        memory = torch.tensor([0.0, 5.0, 7.0, 0.0])
        result = self.transformer.forward("ADD R1 R2 R3", memory)
        self.assertEqual(result['opcode'], 'ADD')
        self.assertEqual(result['result_value'], 12)

    def test_mechanistic_sub(self):
        """Test neural ripple-carry subtraction through token execution."""
        # Set up registers: R1=10, R2=3, expect R3=7
        memory = torch.tensor([0.0, 10.0, 3.0, 0.0])
        result = self.transformer.forward("SUB R1 R2 R3", memory)
        self.assertEqual(result['opcode'], 'SUB')
        self.assertEqual(result['result_value'], 7)

    def test_execute_sequence(self):
        """Test executing a sequence of instructions."""
        instructions = [
            "LOAD 5 _ R1",
            "LOAD 3 _ R2",
            "ADD R1 R2 R3"
        ]

        result = self.transformer.execute_sequence(instructions)
        trace = result['trace']

        self.assertEqual(len(trace), 3)
        # Final register state should have R3 = 8 (5 + 3)
        self.assertEqual(result['final_registers'][3], 8.0)


class TestLegacyAPI(unittest.TestCase):
    """
    Tests for backward compatibility with the old function-call API.
    These tests ensure the Transformer can still be called with explicit arguments.
    """

    def setUp(self):
        self.transformer = MechanisticTransformerBlock(num_registers=4, device="cpu")
        self.memory_state = torch.tensor([0.0, 1.0, 1.0, 0.0])

    def test_legacy_and(self):
        """Test backward-compatible AND call."""
        result = self.transformer(opcode="AND", arg1_id=1, arg2_id=2, memory_state=self.memory_state)
        self.assertEqual(result, 1.0)

    def test_legacy_xor(self):
        """Test backward-compatible XOR call."""
        result = self.transformer(opcode="XOR", arg1_id=1, arg2_id=2, memory_state=self.memory_state)
        self.assertEqual(result, 0.0)


if __name__ == '__main__':
    unittest.main()
