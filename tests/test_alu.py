import torch
import unittest
import sys
import os

# Ensure src is in the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.architecture.alu import MechanisticALU, NeuralRippleCarryAdder


class TestMechanisticALU(unittest.TestCase):
    """Tests for the mechanistic boolean logic gates (AND, OR, NOT, XOR)."""

    def setUp(self):
        self.alu = MechanisticALU(device="cpu")
        self.truth_table_inputs = torch.tensor([
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0]
        ])

    def test_and_gate(self):
        """AND gate: outputs 1 only when both inputs are 1."""
        expected = torch.tensor([0.0, 0.0, 0.0, 1.0])
        result = self.alu(self.truth_table_inputs, "AND")
        self.assertTrue(torch.allclose(result, expected), f"AND failed. Got {result}")

    def test_or_gate(self):
        """OR gate: outputs 1 when at least one input is 1."""
        expected = torch.tensor([0.0, 1.0, 1.0, 1.0])
        result = self.alu(self.truth_table_inputs, "OR")
        self.assertTrue(torch.allclose(result, expected), f"OR failed. Got {result}")

    def test_not_gate(self):
        """NOT gate: inverts the first input."""
        expected = torch.tensor([1.0, 1.0, 0.0, 0.0])
        result = self.alu(self.truth_table_inputs, "NOT")
        self.assertTrue(torch.allclose(result, expected), f"NOT failed. Got {result}")

    def test_xor_gate(self):
        """XOR gate: outputs 1 when inputs differ."""
        expected = torch.tensor([0.0, 1.0, 1.0, 0.0])
        result = self.alu(self.truth_table_inputs, "XOR")
        self.assertTrue(torch.allclose(result, expected), f"XOR failed. Got {result}")

    def test_vectorized_execution(self):
        """Test batch processing of bitwise operations."""
        a = torch.tensor([1.0, 0.0, 1.0, 0.0])
        b = torch.tensor([1.0, 1.0, 0.0, 0.0])
        inputs = torch.stack([a, b], dim=-1)
        expected = torch.tensor([1.0, 0.0, 0.0, 0.0])

        result = self.alu(inputs, "AND")
        self.assertTrue(torch.allclose(result, expected), f"Vectorized AND failed. Got {result}")


class TestNeuralRippleCarryAdder(unittest.TestCase):
    """
    Tests for the Neural Ripple Carry Adder.

    This is the core of Methodology A: The Mechanistic Transformer Architecture.
    Unlike traditional neural networks that approximate arithmetic, this adder
    uses mechanistic boolean gates to achieve 100% deterministic bitwise arithmetic.
    """

    def setUp(self):
        self.alu = MechanisticALU(device="cpu")
        self.adder = NeuralRippleCarryAdder(self.alu, num_bits=8)

    def test_add_zero(self):
        """Adding zero should return the same number."""
        self.assertEqual(self.adder.add(0, 0), 0)
        self.assertEqual(self.adder.add(5, 0), 5)
        self.assertEqual(self.adder.add(0, 7), 7)

    def test_add_small_numbers(self):
        """Test addition of small numbers (no overflow)."""
        self.assertEqual(self.adder.add(3, 5), 8)
        self.assertEqual(self.adder.add(10, 20), 30)
        self.assertEqual(self.adder.add(1, 1), 2)

    def test_add_commutative(self):
        """Addition should be commutative: a + b = b + a."""
        for a in [5, 10, 25]:
            for b in [3, 7, 12]:
                self.assertEqual(self.adder.add(a, b), self.adder.add(b, a))

    def test_add_full_range(self):
        """Test addition across the 8-bit range."""
        for a in range(0, 100, 10):
            for b in range(0, 50, 10):
                expected = (a + b) % 256  # 8-bit wraparound
                result = self.adder.add(a, b)
                self.assertEqual(result, expected, f"Failed: {a} + {b}")

    def test_sub_zero(self):
        """Subtracting zero should return the same number."""
        self.assertEqual(self.adder.sub(5, 0), 5)
        self.assertEqual(self.adder.sub(0, 0), 0)

    def test_sub_identity(self):
        """Subtracting a number from itself should return zero."""
        self.assertEqual(self.adder.sub(5, 5), 0)
        self.assertEqual(self.adder.sub(100, 100), 0)
        self.assertEqual(self.adder.sub(255, 255), 0)

    def test_sub_positive_result(self):
        """Test subtraction that yields positive results."""
        self.assertEqual(self.adder.sub(10, 3), 7)
        self.assertEqual(self.adder.sub(50, 20), 30)
        self.assertEqual(self.adder.sub(100, 1), 99)

    def test_sub_twos_complement_wraparound(self):
        """
        Test subtraction that wraps around (two's complement).
        In 8-bit: 3 - 5 = -2 = 254 (as unsigned)
        """
        result = self.adder.sub(3, 5)
        self.assertEqual(result, 254)  # -2 in two's complement (8-bit)

    def test_add_sub_inverse(self):
        """Addition and subtraction should be inverse operations."""
        a, b = 42, 17
        sum_result = self.adder.add(a, b)
        # sum - b should equal a
        recovered = self.adder.sub(sum_result, b)
        self.assertEqual(recovered, a)


if __name__ == '__main__':
    unittest.main()
