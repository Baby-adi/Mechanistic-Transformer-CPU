"""
Mechanistic 32-bit ALU Implementation

Hard-coded neural logic gates for exact 32-bit arithmetic.
Serves as the "Gold Standard" for generating training data and
establishing correctness bounds for learned models.
"""

import torch
import torch.nn as nn


class Mechanistic32BitALU(nn.Module):
    """
    A mechanistic ALU that performs exact 32-bit arithmetic using
    hand-coded boolean logic gates (XOR, AND, OR) within FFN layers.

    This serves as:
    1. A constructive proof that Transformers CAN perform exact arithmetic
    2. The "Gold Standard" for generating training traces
    3. The baseline for measuring "Illusion of Learnability"
    """

    def __init__(self, device="cpu"):
        super().__init__()
        self.bit_width = 32
        self.device = torch.device(device)

        # Hard-coded gate parameters (frozen, not learned)
        self.threshold = 10.0

        # Freeze all parameters - this is a constructive proof, not training
        for param in self.parameters():
            param.requires_grad = False

    def hard_and(self, a, b):
        """
        Saturated AND gate: Only outputs 1.0 if a+b >= 2.0
        High-gain (20x) ensures binary output for carry chain stability.
        """
        return torch.clamp(torch.relu(20 * (a + b - 1.9)), 0, 1)

    def hard_or(self, a, b):
        """
        Saturated OR gate: Outputs 1.0 if a+b >= 1.0
        High-gain (20x) ensures binary output for carry chain stability.
        """
        return torch.clamp(torch.relu(20 * (a + b - 0.9)), 0, 1)

    def hard_xor(self, a, b):
        """
        Saturated XOR gate: XOR(a,b) = OR(a,b) - AND(a,b)
        Uses saturated sub-gates to ensure exact binary output.
        """
        return torch.clamp(self.hard_or(a, b) - self.hard_and(a, b), 0, 1)

    def and_gate(self, a, b):
        """Alias for hard_and - saturated logic for mechanistic ALU."""
        return self.hard_and(a, b)

    def or_gate(self, a, b):
        """Alias for hard_or - saturated logic for mechanistic ALU."""
        return self.hard_or(a, b)

    def xor_gate(self, a, b):
        """Alias for hard_xor - saturated logic for mechanistic ALU."""
        return self.hard_xor(a, b)

    def forward(self, A_bits, B_bits):
        """
        Perform 32-bit addition using ripple-carry logic.

        Args:
            A_bits: Tensor of shape (batch, 32) containing 0.0 or 1.0
            B_bits: Tensor of shape (batch, 32) containing 0.0 or 1.0

        Returns:
            sum_bits: (batch, 32) result bits
            carry_out: (batch, 1) final carry bit
        """
        A_bits = A_bits.to(self.device)
        B_bits = B_bits.to(self.device)

        batch_size = A_bits.shape[0]
        sum_bits = torch.zeros_like(A_bits)
        carry = torch.zeros(batch_size, 1, device=self.device)

        # Ripple Carry Chain: Process from LSB (bit 31) to MSB (bit 0)
        # This simulates the sequential "tick" of a hardware CPU
        for i in range(self.bit_width - 1, -1, -1):
            a_i = A_bits[:, i:i+1]
            b_i = B_bits[:, i:i+1]

            # Full Adder Logic:
            # S_i = (A_i XOR B_i) XOR C_in
            # C_out = (A_i AND B_i) OR (C_in AND (A_i XOR B_i))

            axorb = self.xor_gate(a_i, b_i)
            sum_bits[:, i:i+1] = self.xor_gate(axorb, carry)

            aandb = self.and_gate(a_i, b_i)
            carry_and_axorb = self.and_gate(carry, axorb)
            carry = self.or_gate(aandb, carry_and_axorb)

        return sum_bits, carry

    def subtract(self, A_bits, B_bits):
        """
        32-bit subtraction using two's complement.
        A - B = A + (~B + 1)
        """
        # Invert B (one's complement)
        B_inv = 1.0 - B_bits
        # Add 1 (two's complement)
        one = torch.zeros_like(B_bits)
        one[:, -1] = 1.0  # LSB = 1

        B_twos_comp, _ = self.forward(B_inv, one)
        result, carry = self.forward(A_bits, B_twos_comp)

        return result, carry

    @staticmethod
    def int_to_bits(n, batch_size=1, device="cpu"):
        """Convert integer to 32-bit binary tensor."""
        bits = [float(x) for x in format(int(n) & 0xFFFFFFFF, '032b')]
        return torch.tensor(bits, device=device).repeat(batch_size, 1)

    @staticmethod
    def bits_to_int(bits_tensor):
        """Convert 32-bit binary tensor to integer."""
        # Handle both single tensor and batched tensors
        if bits_tensor.dim() == 2:
            bits_list = bits_tensor[0].cpu().numpy().astype(int)
        else:
            bits_list = bits_tensor.cpu().numpy().astype(int)
        result = 0
        for i, bit in enumerate(bits_list):
            if bit:
                # bits are [MSB, ..., LSB] in our representation
                result += bit * (2 ** (31 - i))
        return result


def generate_gold_dataset(num_samples=50000, bit_width=32, device="cpu"):
    """
    Generate "Gold Standard" training traces using the mechanistic ALU.

    Returns:
        List of (A, B, opcode, result) tuples for training
    """
    alu = Mechanistic32BitALU(device=device)
    dataset = []

    for _ in range(num_samples):
        # Random 32-bit integers
        a = torch.randint(0, 2**32, (1,)).item()
        b = torch.randint(0, 2**32, (1,)).item()

        A_bits = alu.int_to_bits(a, device=device)
        B_bits = alu.int_to_bits(b, device=device)

        # Generate ADD trace
        sum_bits, carry = alu(A_bits, B_bits)
        result = alu.bits_to_int(sum_bits[0])

        dataset.append({
            'A': a,
            'B': b,
            'A_bits': A_bits,
            'B_bits': B_bits,
            'opcode': 'ADD',
            'result_bits': sum_bits,
            'result_int': result,
            'carry': carry.item()
        })

        # Generate SUB trace (every other sample)
        if _ % 2 == 0:
            diff_bits, _ = alu.subtract(A_bits, B_bits)
            diff_result = alu.bits_to_int(diff_bits[0])

            dataset.append({
                'A': a,
                'B': b,
                'A_bits': A_bits,
                'B_bits': B_bits,
                'opcode': 'SUB',
                'result_bits': diff_bits,
                'result_int': diff_result,
                'carry': 0
            })

    return dataset


if __name__ == "__main__":
    # Test the 32-bit ALU
    alu = Mechanistic32BitALU(device="cpu")

    # Test case: Large 32-bit addition
    a = 123456789
    b = 987654321
    expected = (a + b) & 0xFFFFFFFF

    A_bits = alu.int_to_bits(a)
    B_bits = alu.int_to_bits(b)

    result_bits, carry = alu(A_bits, B_bits)
    result = alu.bits_to_int(result_bits[0])

    print(f"32-bit Addition Test:")
    print(f"  {a} + {b}")
    print(f"  Expected: {expected}")
    print(f"  Got:      {result}")
    print(f"  Match:    {expected == result}")

    # Test subtraction
    a2 = 1000
    b2 = 500
    expected_sub = (a2 - b2) & 0xFFFFFFFF

    A2_bits = alu.int_to_bits(a2)
    B2_bits = alu.int_to_bits(b2)

    sub_bits, _ = alu.subtract(A2_bits, B2_bits)
    sub_result = alu.bits_to_int(sub_bits[0])

    print(f"\n32-bit Subtraction Test:")
    print(f"  {a2} - {b2}")
    print(f"  Expected: {expected_sub}")
    print(f"  Got:      {sub_result}")
    print(f"  Match:    {expected_sub == sub_result}")

    # Generate sample dataset
    print("\nGenerating 1000 gold samples...")
    dataset = generate_gold_dataset(num_samples=1000, device="cpu")
    print(f"Generated {len(dataset)} training traces")
    print(f"Sample ADD trace: {dataset[0]['A']} + {dataset[0]['B']} = {dataset[0]['result_int']}")
