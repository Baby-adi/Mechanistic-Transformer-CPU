import torch
import torch.nn as nn
import torch.nn.functional as F

class MechanisticAttention(nn.Module):
    """
    Hardcoded Self-Attention module that acts as a deterministic Memory Bus.
    It routes values from the 'RAM/Registers' to the ALU using QKV exact matching.
    """
    def __init__(self, num_registers=4, device="cpu"):
        super().__init__()
        self.device = torch.device(device)
        self.num_registers = num_registers
        
        # We use strict identity matrices (one-hot encodings) for our memory addresses.
        # Register 0 is [1, 0, 0, 0], Register 1 is [0, 1, 0, 0], etc.
        self.register_embeddings = torch.eye(num_registers, device=self.device)
        
        # Temperature controls softmax sharpness: tau -> 0 for exact routing
        # Paper formula: softmax(QK^T / tau). tau = 0.01 gives near-one-hot attention.
        self.temperature = 0.01 

    def forward(self, query_ids, memory_values):
        """
        Args:
            query_ids (Tensor): Shape [batch_size] containing the integer IDs of requested registers.
            memory_values (Tensor): Shape [batch_size, num_registers] containing actual float values.
            
        Returns:
            routed_values (Tensor): The exact float values fetched from memory.
            attention_weights (Tensor): The routing probability matrix (should be one-hot).
        """
        query_ids = query_ids.to(self.device)
        memory_values = memory_values.to(self.device)
        
        # Ensure we are handling batches properly (even if batch_size is 1)
        if query_ids.dim() == 0:
            query_ids = query_ids.unsqueeze(0)
        if memory_values.dim() == 1:
            memory_values = memory_values.unsqueeze(0)

        batch_size = query_ids.size(0)

        with torch.no_grad():
            # 1. Generate Q, K, V
            # Query: The embedding of the specific register we want to read
            Q = self.register_embeddings[query_ids]  # Shape: [batch, d_model]
            
            # Keys: The embeddings of all available registers (broadcasted to batch)
            K = self.register_embeddings.unsqueeze(0).expand(batch_size, -1, -1) # Shape: [batch, num_regs, d_model]
            
            # Values: The current state of the registers
            # We add a dummy dimension to V so matrix multiplication aligns: [batch, num_regs, 1]
            V = memory_values.unsqueeze(-1) 

            # 2. Scaled Dot-Product Attention with Temperature
            # Q @ K.T calculates the overlap between the requested address and all addresses.
            Q_expanded = Q.unsqueeze(1)
            # Scale by inverse temperature (tau -> 0 makes softmax approach argmax)
            # Paper: softmax(QK^T / tau). We divide by tau for sharp routing.
            attention_logits = torch.bmm(Q_expanded, K.transpose(1, 2)) / self.temperature
            
            # Softmax converts the match scores into a clean routing pointer (e.g., [0, 1, 0, 0])
            attention_weights = F.softmax(attention_logits, dim=-1)

            # 3. Fetch Value
            # Multiply the pointer probabilities by the actual register contents
            routed_values = torch.bmm(attention_weights, V).squeeze(-1).squeeze(-1)

        return routed_values, attention_weights.squeeze(1)