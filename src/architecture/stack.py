"""
Mechanistic Stack Implementation using Tensor Operations

The hardware stack exists as a PyTorch tensor within the Transformer's
context window, with R_SP (R15) as the stack pointer controlling access.
"""
import torch
import torch.nn as nn
from .vocabulary import NISAVocabulary


class MechanisticStack:
    """
    Hardware stack implemented as a tensor memory array.

    The stack pointer ($R_{SP}$, mapped to R15) controls push/pop operations
    via attention-based routing to stack memory addresses.
    """

    def __init__(self, max_depth: int = 256, embedding_dim: int = 278, device="cpu"):
        """
        Args:
            max_depth: Maximum stack depth (prevents overflow)
            embedding_dim: Embedding dimension (matches vocab size)
            device: Computation device
        """
        self.device = torch.device(device)
        self.max_depth = max_depth
        self.embedding_dim = embedding_dim

        # Stack memory: [max_depth, embedding_dim] tensor
        # Each position holds a full embedded token vector
        self.stack_memory = torch.zeros(
            (max_depth, embedding_dim),
            dtype=torch.float32,
            device=self.device
        )

        # Stack pointer register ID (R15)
        self.sp_register_id = 15

        # Initialize stack pointer to 0 (empty stack, grows upward)
        self.sp_value = 0

    def push(self, value_embedding: torch.Tensor) -> int:
        """
        Push a value onto the stack.

        Args:
            value_embedding: Embedded token vector to push

        Returns:
            New stack pointer value
        """
        if self.sp_value >= self.max_depth:
            raise RuntimeError("Stack overflow: maximum depth exceeded")

        # Write value at current stack pointer position
        self.stack_memory[self.sp_value] = value_embedding.detach()

        # Increment stack pointer (stack grows upward)
        self.sp_value += 1

        return self.sp_value

    def pop(self) -> torch.Tensor:
        """
        Pop value from top of stack.

        Returns:
            Embedded token vector from top of stack
        """
        if self.sp_value <= 0:
            raise RuntimeError("Stack underflow: stack is empty")

        # Decrement stack pointer first
        self.sp_value -= 1

        # Read value at new stack pointer position
        value = self.stack_memory[self.sp_value].clone()

        # Clear the slot (optional, for cleanliness)
        self.stack_memory[self.sp_value].zero_()

        return value

    def peek(self, offset: int = 0) -> torch.Tensor:
        """
        Peek at value without popping.

        Args:
            offset: 0 = top, 1 = one below top, etc.

        Returns:
            Embedded token vector at offset
        """
        if self.sp_value - offset - 1 < 0:
            raise RuntimeError("Stack underflow: peek beyond stack bottom")

        idx = self.sp_value - offset - 1
        return self.stack_memory[idx].clone()

    def get_sp(self) -> int:
        """Get current stack pointer value."""
        return self.sp_value

    def set_sp(self, value: int):
        """Set stack pointer value (for RET instructions)."""
        if value < 0 or value >= self.max_depth:
            raise ValueError(f"Stack pointer {value} out of bounds [0, {self.max_depth})")
        self.sp_value = value

    def reset(self):
        """Clear stack and reset pointer."""
        self.stack_memory.zero_()
        self.sp_value = 0

    def to_list(self, vocab: NISAVocabulary) -> list[str]:
        """
        Convert stack contents to list of tokens (for debugging).

        Args:
            vocab: NISAVocabulary for decoding

        Returns:
            List of token strings currently on stack
        """
        result = []
        for i in range(self.sp_value):
            # Use unembedding logic to find nearest token
            hidden = self.stack_memory[i]
            token = vocab.unembed_to_token(hidden)
            result.append(token)
        return result
