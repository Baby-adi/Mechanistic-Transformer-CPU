import torch
import unittest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.architecture.attention import MechanisticAttention

class TestMechanisticAttention(unittest.TestCase):
    def setUp(self):
        self.num_registers = 4
        self.router = MechanisticAttention(num_registers=self.num_registers, device="cpu")
        
        # Simulated memory bank: R0=10.0, R1=20.0, R2=30.0, R3=40.0
        self.memory_state = torch.tensor([10.0, 20.0, 30.0, 40.0])

    def test_exact_routing(self):
        # We want to fetch the value in R2 (which is 30.0)
        query_id = torch.tensor(2)
        
        routed_value, attn_weights = self.router(query_id, self.memory_state)
        
        # Check if the correct value was fetched
        self.assertAlmostEqual(routed_value.item(), 30.0, places=4, 
                               msg=f"Expected 30.0, got {routed_value.item()}")
        
        # Check if the attention weights are perfectly sharp (one-hot)
        expected_weights = torch.tensor([0.0, 0.0, 1.0, 0.0])
        self.assertTrue(torch.allclose(attn_weights, expected_weights, atol=1e-4),
                        f"Attention leak detected! Weights: {attn_weights}")

    def test_vectorized_routing(self):
        # Test fetching multiple operands at once (e.g., fetching R1 and R3 for an ADD instruction)
        query_ids = torch.tensor([1, 3]) 
        
        # Expand memory state to match batch size (2 queries)
        batched_memory = self.memory_state.unsqueeze(0).expand(2, -1)
        
        routed_values, attn_weights = self.router(query_ids, batched_memory)
        
        expected_values = torch.tensor([20.0, 40.0])
        
        self.assertTrue(torch.allclose(routed_values, expected_values, atol=1e-4),
                        f"Vectorized routing failed. Got {routed_values}")

if __name__ == '__main__':
    unittest.main()