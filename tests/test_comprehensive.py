"""
Comprehensive Test Suite: 35+ Unit Tests Across 5 Categories

Category 1: Boolean Logic Gates (Tests 1-8)
Category 2: Neural Ripple Carry Adder (Tests 9-14)
Category 3: Attention Routing (Tests 15-22)
Category 4: Stack Architecture (Tests 23-28)
Category 5: Token Embedding/Unembedding (Tests 29-35+)
"""
import torch
import unittest
import sys
import os
import random

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.architecture.alu import MechanisticALU, NeuralRippleCarryAdder
from src.architecture.attention import MechanisticAttention
from src.architecture.vocabulary import NISAVocabulary
from src.architecture.stack import MechanisticStack


class TestCategory1_BooleanGates(unittest.TestCase):
    """Category 1: Boolean Logic Gate Truth Tables (8 tests)"""

    def setUp(self):
        self.alu = MechanisticALU(device="cpu")
        self.truth_table_full = torch.tensor([
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0]
        ])

    def test_01_gate_and(self):
        """AND gate: outputs 1 only when both inputs are 1."""
        expected = torch.tensor([0.0, 0.0, 0.0, 1.0])
        result = self.alu(self.truth_table_full, "AND")
        self.assertTrue(torch.allclose(result, expected), f"AND gate failed: {result}")

    def test_02_gate_or(self):
        """OR gate: outputs 1 when at least one input is 1."""
        expected = torch.tensor([0.0, 1.0, 1.0, 1.0])
        result = self.alu(self.truth_table_full, "OR")
        self.assertTrue(torch.allclose(result, expected), f"OR gate failed: {result}")

    def test_03_gate_not(self):
        """NOT gate: inverts the first input."""
        expected = torch.tensor([1.0, 1.0, 0.0, 0.0])
        result = self.alu(self.truth_table_full, "NOT")
        self.assertTrue(torch.allclose(result, expected), f"NOT gate failed: {result}")

    def test_04_gate_xor(self):
        """XOR gate: outputs 1 when inputs differ."""
        expected = torch.tensor([0.0, 1.0, 1.0, 0.0])
        result = self.alu(self.truth_table_full, "XOR")
        self.assertTrue(torch.allclose(result, expected), f"XOR gate failed: {result}")

    def test_05_gate_nand_derived(self):
        """NAND derived as NOT(AND): outputs 0 only when both inputs are 1."""
        _and = self.alu(self.truth_table_full, "AND")
        nand = self.alu(torch.stack([_and, torch.zeros(4)], dim=-1), "NOT")
        expected = torch.tensor([1.0, 1.0, 1.0, 0.0])
        self.assertTrue(torch.allclose(nand, expected), f"Derived NAND failed: {nand}")

    def test_06_gate_nor_derived(self):
        """NOR derived as NOT(OR)."""
        _or = self.alu(self.truth_table_full, "OR")
        nor = self.alu(torch.stack([_or, torch.zeros(4)], dim=-1), "NOT")
        expected = torch.tensor([1.0, 0.0, 0.0, 0.0])
        self.assertTrue(torch.allclose(nor, expected), f"Derived NOR failed: {nor}")

    def test_07_gate_xnor_derived(self):
        """XNOR derived as NOT(XOR)."""
        _xor = self.alu(self.truth_table_full, "XOR")
        xnor = self.alu(torch.stack([_xor, torch.zeros(4)], dim=-1), "NOT")
        expected = torch.tensor([1.0, 0.0, 0.0, 1.0])
        self.assertTrue(torch.allclose(xnor, expected), f"Derived XNOR failed: {xnor}")

    def test_08_gate_vectorized_batch(self):
        """Test batch processing of boolean operations."""
        batch_size = 100
        a = torch.randint(0, 2, (batch_size,), dtype=torch.float32)
        b = torch.randint(0, 2, (batch_size,), dtype=torch.float32)
        inputs = torch.stack([a, b], dim=-1)

        # AND
        result_and = self.alu(inputs, "AND")
        expected_and = (a * b).float()
        self.assertTrue(torch.allclose(result_and, expected_and))

        # XOR
        result_xor = self.alu(inputs, "XOR")
        expected_xor = ((a + b) % 2).float()
        self.assertTrue(torch.allclose(result_xor, expected_xor))


class TestCategory2_NeuralRippleCarryAdder(unittest.TestCase):
    """Category 2: Neural Ripple Carry Adder (6 tests)"""

    def setUp(self):
        self.alu = MechanisticALU(device="cpu")
        self.adder = NeuralRippleCarryAdder(self.alu, num_bits=8)

    def test_09_add_zero_identity(self):
        """Adding zero should return the same number."""
        for n in [0, 5, 42, 127, 255]:
            result = self.adder.add(n, 0)
            self.assertEqual(result, n, f"Add zero identity failed for {n}")

    def test_10_add_small_numbers(self):
        """Test addition of small numbers without overflow."""
        test_cases = [(3, 5, 8), (10, 20, 30), (1, 1, 2), (15, 17, 32), (100, 50, 150)]
        for a, b, expected in test_cases:
            result = self.adder.add(a, b)
            self.assertEqual(result, expected, f"{a} + {b} = {result}, expected {expected}")

    def test_11_add_commutative(self):
        """Addition should be commutative: a + b = b + a."""
        for _ in range(10000):
            a = random.randint(0, 100)
            b = random.randint(0, 100)
            result1 = self.adder.add(a, b)
            result2 = self.adder.add(b, a)
            self.assertEqual(result1, result2, f"Commutativity failed: {a}+{b} != {b}+{a}")

    def test_12_add_8bit_wraparound(self):
        """Test addition with 8-bit overflow wraparound."""
        result = self.adder.add(200, 100)
        expected = 44  # (300 % 256)
        self.assertEqual(result, expected, f"8-bit wraparound failed: 200+100={result}, expected {expected}")

    def test_13_sub_twos_complement(self):
        """Test subtraction using two's complement wraparound."""
        # 3 - 5 = -2 = 254 in unsigned 8-bit two's complement
        result = self.adder.sub(3, 5)
        self.assertEqual(result, 254, f"Two's complement failed: 3-5={result}, expected 254")

    def test_14_add_sub_inverse(self):
        """Addition and subtraction should be inverse operations."""
        for _ in range(10000):
            a = random.randint(0, 200)
            b = random.randint(0, 200)
            sum_result = self.adder.add(a, b)
            recovered = self.adder.sub(sum_result, b)
            self.assertEqual(recovered, a, f"Inverse failed: ({a}+{b})-{b} = {recovered}, expected {a}")


class TestCategory3_AttentionRouting(unittest.TestCase):
    """Category 3: Zero-Leakage Attention Routing (8 tests)"""

    def setUp(self):
        self.attention = MechanisticAttention(num_registers=4, device="cpu")

    def test_15_exact_routing_no_leakage(self):
        """Test that attention routes exactly to requested register with no leakage."""
        # Set up memory with distinct values
        memory = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

        # Request register 2 (index 2, value 3.0)
        query = torch.tensor([2])
        routed, weights = self.attention(query, memory)

        # Should route exactly to register 2
        self.assertAlmostEqual(routed.item(), 3.0, places=5)

    def test_16_attention_weights_onehot(self):
        """Test that attention weights approximate one-hot distribution."""
        memory = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
        query = torch.tensor([1])
        _, weights = self.attention(query, memory)

        # Weight for register 1 should be nearly 1.0
        self.assertGreater(weights[0, 1].item(), 0.99)
        # Other weights should be near zero
        self.assertLess(weights[0, 0].item() + weights[0, 2].item() + weights[0, 3].item(), 0.01)

    def test_17_batch_routing_consistency(self):
        """Test that batch routing works correctly."""
        memory = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        queries = torch.tensor([0, 1, 2, 3])

        for i, query_id in enumerate(queries):
            routed, _ = self.attention(query_id.unsqueeze(0), memory)
            expected = memory[0, query_id].item()
            self.assertAlmostEqual(routed.item(), expected, places=5)

    def test_18_routing_with_zero_values(self):
        """Test routing when some registers contain zero."""
        memory = torch.tensor([[0.0, 0.0, 5.0, 0.0]])
        query = torch.tensor([2])
        routed, _ = self.attention(query, memory)
        self.assertAlmostEqual(routed.item(), 5.0, places=5)

    def test_19_routing_with_negative_values(self):
        """Test routing with negative memory values."""
        memory = torch.tensor([[-10.0, -5.0, 0.0, 5.0]])
        query = torch.tensor([0])
        routed, _ = self.attention(query, memory)
        self.assertAlmostEqual(routed.item(), -10.0, places=5)

    def test_20_routing_stability_low_temperature(self):
        """Test that low temperature creates sharp routing."""
        memory = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        self.attention.temperature = 0.01  # Low temperature for sharp routing
        query = torch.tensor([3])
        _, weights = self.attention(query, memory)

        # Should be very close to one-hot
        max_weight = weights[0].max().item()
        self.assertGreater(max_weight, 0.999)

    def test_21_routing_orthogonality(self):
        """Test that different queries produce orthogonal attention patterns."""
        memory = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

        queries = [0, 1, 2, 3]
        weight_patterns = []

        for q in queries:
            _, weights = self.attention(torch.tensor([q]), memory)
            weight_patterns.append(weights[0])

        # Different patterns should have low overlap
        for i in range(len(weight_patterns)):
            for j in range(i + 1, len(weight_patterns)):
                dot_product = torch.dot(weight_patterns[i], weight_patterns[j]).item()
                self.assertLess(dot_product, 0.01, f"Query {i} and {j} have non-orthogonal attention")

    def test_22_routing_identical_values(self):
        """Test routing when multiple registers have identical values."""
        memory = torch.tensor([[5.0, 5.0, 5.0, 5.0]])
        query = torch.tensor([2])
        routed, _ = self.attention(query, memory)
        # Should still route to register 2 based on query, not value
        self.assertAlmostEqual(routed.item(), 5.0, places=5)

    def test_23_temperature_ablation_study(self):
        """Ablation study: Compare routing accuracy at tau=0.01 vs tau=1.0.

        Validates that low temperature (tau -> 0) is necessary for exact routing.
        High temperature causes probabilistic blending which corrupts deterministic execution.
        """
        memory = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
        query = torch.tensor([2])  # Target register 2 (value 30.0)

        # Test with low temperature (mechanistic setting)
        self.attention.temperature = 0.01
        routed_low, weights_low = self.attention(query, memory)

        # Test with high temperature (standard softmax)
        self.attention.temperature = 1.0
        routed_high, weights_high = self.attention(query, memory)

        # Low temperature: Should route exactly to 30.0
        self.assertAlmostEqual(routed_low.item(), 30.0, places=2,
                               msg="Low temp should route exactly to target value")

        # High temperature: Routing is blurred by softmax averaging
        # The routed value will be a weighted average of all memory values
        expected_blended = (weights_high[0] * memory[0]).sum().item()
        self.assertAlmostEqual(routed_high.item(), expected_blended, places=2)

        # Verify high temp produces significant leakage (not one-hot)
        max_weight_high = weights_high[0].max().item()
        self.assertLess(max_weight_high, 0.5,
                        msg="High temperature should produce distributed weights, not one-hot")

        # Verify low temp produces near-one-hot
        max_weight_low = weights_low[0].max().item()
        self.assertGreater(max_weight_low, 0.99,
                           msg="Low temperature should produce near-one-hot routing")


class TestCategory4_StackArchitecture(unittest.TestCase):
    """Category 4: Hardware Stack Implementation (6 tests)"""

    def setUp(self):
        self.vocab = NISAVocabulary(device="cpu")
        self.stack = MechanisticStack(max_depth=256, embedding_dim=self.vocab.vocab_size, device="cpu")

    def test_23_push_increments_sp(self):
        """Test that push increments stack pointer."""
        embedding = self.vocab.embed_tokens(torch.tensor([self.vocab.encode("ADD")]))
        initial_sp = self.stack.get_sp()
        new_sp = self.stack.push(embedding)
        self.assertEqual(new_sp, initial_sp + 1)

    def test_24_pop_decrements_sp(self):
        """Test that pop decrements stack pointer."""
        # Push first
        embedding = self.vocab.embed_tokens(torch.tensor([self.vocab.encode("ADD")]))
        self.stack.push(embedding)
        initial_sp = self.stack.get_sp()
        # Pop
        _ = self.stack.pop()
        self.assertEqual(self.stack.get_sp(), initial_sp - 1)

    def test_25_push_pop_value_consistency(self):
        """Test that pushed value equals popped value."""
        for token in ["ADD", "SUB", "R5"]:
            embedding = self.vocab.embed_tokens(torch.tensor([self.vocab.encode(token)]))
            self.stack.push(embedding)
            popped = self.stack.pop()

            # Should be identical
            self.assertTrue(torch.allclose(embedding, popped, atol=1e-6))

    def test_26_stack_lifo_order(self):
        """Test stack follows LIFO order."""
        tokens = ["ADD", "SUB", "LOAD"]
        embeddings = [self.vocab.embed_tokens(torch.tensor([self.vocab.encode(t)])) for t in tokens]

        # Push all
        for emb in embeddings:
            self.stack.push(emb)

        # Pop in reverse order
        for emb in reversed(embeddings):
            popped = self.stack.pop()
            self.assertTrue(torch.allclose(emb, popped, atol=1e-6))

    def test_27_stack_underflow_protection(self):
        """Test that popping empty stack raises error."""
        with self.assertRaises(RuntimeError):
            self.stack.pop()

    def test_28_stack_overflow_protection(self):
        """Test that exceeding max depth raises error."""
        small_stack = MechanisticStack(max_depth=5, embedding_dim=self.vocab.vocab_size, device="cpu")
        embedding = self.vocab.embed_tokens(torch.tensor([self.vocab.encode("ADD")]))

        # Fill to capacity
        for _ in range(5):
            small_stack.push(embedding)

        # Next push should fail
        with self.assertRaises(RuntimeError):
            small_stack.push(embedding)


class TestCategory5_TokenEmbedding(unittest.TestCase):
    """Category 5: Token Encoding/Decoding (7+ tests)"""

    def setUp(self):
        self.vocab = NISAVocabulary(device="cpu")

    def test_29_opcode_encoding(self):
        """Test that opcodes encode to correct IDs."""
        for opcode in ["ADD", "SUB", "HALT", "YIELD"]:
            idx = self.vocab.encode(opcode)
            decoded = self.vocab.decode(idx)
            self.assertEqual(decoded, opcode)

    def test_30_register_encoding(self):
        """Test that registers encode correctly."""
        for reg in ["R0", "R5", "R15"]:
            idx = self.vocab.encode(reg)
            self.assertEqual(self.vocab.decode(idx), reg)

    def test_31_number_encoding(self):
        """Test that numbers encode correctly."""
        for num in ["0", "42", "255"]:
            idx = self.vocab.encode(num)
            self.assertEqual(self.vocab.decode(idx), num)

    def test_32_embedding_orthogonality(self):
        """Test that different tokens have orthogonal embeddings."""
        id1 = self.vocab.encode("ADD")
        id2 = self.vocab.encode("SUB")

        emb1 = self.vocab.embed_tokens(torch.tensor([id1]))
        emb2 = self.vocab.embed_tokens(torch.tensor([id2]))

        # Dot product should be zero (one-hot vectors)
        dot = torch.dot(emb1.squeeze(), emb2.squeeze()).item()
        self.assertEqual(dot, 0.0)

    def test_33_unembedding_roundtrip(self):
        """Test encode -> embed -> unembed -> decode roundtrip."""
        for token in ["ADD", "R3", "42", "HALT"]:
            # Encode
            token_id = self.vocab.encode(token)
            # Embed
            embedded = self.vocab.embed_tokens(torch.tensor([token_id]))
            # Unembed and decode
            recovered_token = self.vocab.unembed_to_token(embedded.squeeze())

            self.assertEqual(recovered_token, token)

    def test_34_unknown_token(self):
        """Test that unknown tokens map to <UNK>."""
        idx = self.vocab.encode("INVALID_TOKEN")
        self.assertEqual(self.vocab.decode(idx), "<UNK>")

    def test_35_sequence_encoding(self):
        """Test encoding of instruction sequences."""
        tokens = ["ADD", "R1", "R2"]
        ids = self.vocab.encode_sequence(tokens)
        self.assertEqual(len(ids), 3)

        for i, token in enumerate(tokens):
            self.assertEqual(self.vocab.decode(ids[i].item()), token)

    def test_36_embedding_determinism(self):
        """Test that same token always produces same embedding."""
        id_add = self.vocab.encode("ADD")

        emb1 = self.vocab.embed_tokens(torch.tensor([id_add]))
        emb2 = self.vocab.embed_tokens(torch.tensor([id_add]))

        self.assertTrue(torch.allclose(emb1, emb2))


if __name__ == '__main__':
    # Run tests and print summary
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "="*60)
    print("COMPREHENSIVE TEST SUITE SUMMARY")
    print("="*60)
    print(f"Total tests: {result.testsRun}")
    print(f"Passed: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failed: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print("="*60)
