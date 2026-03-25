"""
Register File for the Transformer CPU.

Implements the general-purpose register array with special registers:
- R0: Hardcoded to 0 (read-only, always returns 0)
- R1-R14: General purpose registers
- R15: Stack pointer (SP)
"""
import torch
from typing import List


class RegisterFile:
    """
    Register file with support for special-purpose registers.

    Architecture:
    - R0: Hardcoded 0 (read-only)
    - R1-R(n-2): General purpose
    - R(n-1): Stack pointer (if num_registers >= 2)
    """

    def __init__(self, num_registers: int = 16, device: str = "cpu"):
        """
        Initialize register file.

        Args:
            num_registers: Total number of registers (minimum 2)
            device: PyTorch device
        """
        if num_registers < 2:
            raise ValueError("Must have at least 2 registers (R0 and one GP)")

        self.num_registers = num_registers
        self.device = torch.device(device)

        # Initialize all registers to 0
        # Note: R0 is hardcoded to 0 in read operations
        self.registers = torch.zeros(num_registers, device=self.device)

        # Stack pointer is the last register
        self.sp_index = num_registers - 1

    def read(self, reg_id: int) -> float:
        """
        Read register value.

        Args:
            reg_id: Register index (0 to num_registers-1)

        Returns:
            Register value (R0 always returns 0.0)
        """
        if reg_id == 0:
            return 0.0  # R0 is hardcoded to 0
        if not (0 <= reg_id < self.num_registers):
            raise ValueError(f"Invalid register R{reg_id}")
        return self.registers[reg_id].item()

    def write(self, reg_id: int, value: float) -> None:
        """
        Write value to register.

        Args:
            reg_id: Register index (0 to num_registers-1)
            value: Value to write

        Note:
            Writes to R0 are silently ignored (it's read-only)
        """
        if reg_id == 0:
            return  # R0 is read-only
        if not (0 <= reg_id < self.num_registers):
            raise ValueError(f"Invalid register R{reg_id}")
        self.registers[reg_id] = float(value)

    def get_sp(self) -> float:
        """Get stack pointer value."""
        return self.registers[self.sp_index].item()

    def set_sp(self, value: float) -> None:
        """Set stack pointer value."""
        self.registers[self.sp_index] = float(value)

    def reset(self) -> None:
        """Reset all registers to 0."""
        self.registers.zero_()

    def dump(self) -> None:
        """Print all register values for debugging."""
        print("Register File:")
        for i in range(self.num_registers):
            val = 0.0 if i == 0 else self.registers[i].item()
            marker = " (SP)" if i == self.sp_index else " (R0=0)" if i == 0 else ""
            print(f"  R{i:2d}: {val:.4f}{marker}")

    def to_dict(self) -> dict:
        """Export register state as dictionary."""
        return {
            f"R{i}": (0.0 if i == 0 else self.registers[i].item())
            for i in range(self.num_registers)
        }
