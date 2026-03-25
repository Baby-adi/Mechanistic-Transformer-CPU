"""
Memory Management Unit for the Transformer CPU.

Provides addressable memory storage with support for:
- Linear addressing (flat memory model)
- Stack operations (push/pop)
- Memory-mapped I/O (for YIELD protocol)
"""
import torch
from typing import List, Optional


class MemoryUnit:
    """
    Addressable memory for the Transformer CPU.

    Architecture:
    - Word-addressable (each address holds one float value)
    - Default size: 256 words (configurable)
    - Stack grows downward from high addresses
    """

    def __init__(self, size: int = 256, device: str = "cpu"):
        """
        Initialize memory unit.

        Args:
            size: Number of addressable words
            device: PyTorch device ("cpu" or "cuda")
        """
        self.size = size
        self.device = torch.device(device)
        self.memory = torch.zeros(size, device=self.device)

    def read(self, address: int) -> float:
        """Read value from memory address."""
        if not (0 <= address < self.size):
            raise ValueError(f"Memory address {address} out of bounds")
        return self.memory[address].item()

    def write(self, address: int, value: float) -> None:
        """Write value to memory address."""
        if not (0 <= address < self.size):
            raise ValueError(f"Memory address {address} out of bounds")
        self.memory[address] = float(value)

    def reset(self) -> None:
        """Clear all memory."""
        self.memory.zero_()


class StackMemory:
    """
    Dedicated stack memory with automatic pointer management.
    Stack grows downward from high memory addresses.
    """

    def __init__(self, memory_unit: MemoryUnit, base_address: int = 255):
        """
        Initialize stack.

        Args:
            memory_unit: Parent memory unit
            base_address: Starting stack address (top of stack)
        """
        self.memory = memory_unit
        self.base = base_address
        self.sp = base_address  # Stack pointer

    def push(self, value: float) -> None:
        """Push value onto stack."""
        if self.sp < 0:
            raise OverflowError("Stack overflow")
        self.memory.write(self.sp, value)
        self.sp -= 1

    def pop(self) -> float:
        """Pop value from stack."""
        if self.sp >= self.base:
            raise IndexError("Stack underflow")
        self.sp += 1
        return self.memory.read(self.sp)

    def reset(self) -> None:
        """Reset stack pointer."""
        self.sp = self.base
