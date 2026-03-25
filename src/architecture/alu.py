import torch
import torch.nn as nn


class MechanisticALU(nn.Module):
    """
    A mechanistically engineered Feed-Forward layer that performs 
    deterministic boolean logic.
    """
    def __init__(self, device="cpu"):
        super().__init__()
        self.device = torch.device(device)
        
        # 3 basis neurons: AND, OR, NOT (applied to first input)
        self.hidden_layer = nn.Linear(2, 3, bias=True, device=self.device)
        self.relu = nn.ReLU()
        
        self._hardcode_weights()

    def _hardcode_weights(self):
        """
        Manually inject weights to simulate physical logic gates.
        Formula: Output = ReLU(w1*x1 + w2*x2 + bias)
        """
        with torch.no_grad():
            self.hidden_layer.weight.copy_(torch.tensor([
                [1.0, 1.0],   # Neuron 0: AND 
                [1.0, 1.0],   # Neuron 1: OR 
                [-1.0, 0.0]   # Neuron 2: NOT (Inverts x1, ignores x2)
            ], device=self.device))
            
            self.hidden_layer.bias.copy_(torch.tensor([
                -1.5,  # AND threshold (needs both to be 1)
                -0.5,  # OR threshold (needs at least one to be 1)
                1.0    # NOT threshold (invert)
            ], device=self.device))

    def forward(self, x, opcode):
        """
        Executes a vectorized logic operation.
        Args:
            x (Tensor): Shape [..., 2] containing binary floats (0.0 or 1.0)
            opcode (str): "AND", "OR", "NOT", "XOR"
        Returns:
            Tensor: Shape [...] containing the binary float results
        """
        x = x.to(self.device)
        
        # Pass through our "hardcoded" linear layer
        h = self.relu(self.hidden_layer(x))
        
        # Robust clamping: > 0 ensures exact binary output (0.0 or 1.0)
        _and = h[..., 0] > 0
        _or  = h[..., 1] > 0
        _not = h[..., 2] > 0
        
        if opcode == "AND":
            return _and.float()
        elif opcode == "OR":
            return _or.float()
        elif opcode == "NOT":
            return _not.float()
        elif opcode == "XOR":
            # XOR is composed mechanistically: (A OR B) AND NOT (A AND B)
            _xor = _or & (~_and)
            return _xor.float()
        else:
            raise ValueError(f"Unsupported ALU Opcode: {opcode}")


class NeuralRippleCarryAdder:
    """
    A multi-bit adder built purely from mechanistic boolean gates.
    Implements addition using the standard ripple-carry architecture:
    sum[i] = a[i] XOR b[i] XOR carry[i-1]
    carry[i] = (a[i] AND b[i]) OR (carry[i-1] AND (a[i] XOR b[i]))
    """
    def __init__(self, alu: MechanisticALU, num_bits=8):
        self.alu = alu
        self.num_bits = num_bits

    def int_to_bits(self, val: int) -> torch.Tensor:
        """Convert integer to binary tensor (LSB first)."""
        bits = [(val >> i) & 1 for i in range(self.num_bits)]
        return torch.tensor(bits, dtype=torch.float32, device=self.alu.device)

    def bits_to_int(self, bits: torch.Tensor) -> int:
        """Convert binary tensor (LSB first) to integer."""
        result = 0
        for i in range(self.num_bits):
            result += int(bits[i].item()) << i
        return result

    def add(self, a: int, b: int) -> int:
        """
        Add two integers using pure boolean gates.
        Returns the integer sum (modulo 2^num_bits).
        """
        a_bits = self.int_to_bits(a)
        b_bits = self.int_to_bits(b)

        sum_bits = torch.zeros(self.num_bits, device=self.alu.device)
        carry = torch.tensor(0.0, device=self.alu.device)

        for i in range(self.num_bits):
            a_bit = a_bits[i]
            b_bit = b_bits[i]

            # XOR1 = a XOR b
            xor_ab = self.alu(torch.stack([a_bit, b_bit]), "XOR")

            # sum[i] = XOR1 XOR carry[i-1]
            sum_bit = self.alu(torch.stack([xor_ab, carry]), "XOR")
            sum_bits[i] = sum_bit

            # carry_term1 = a AND b
            carry_term1 = self.alu(torch.stack([a_bit, b_bit]), "AND")

            # carry_term2 = carry[i-1] AND XOR1
            carry_term2 = self.alu(torch.stack([carry, xor_ab]), "AND")

            # carry[i] = carry_term1 OR carry_term2
            carry = self.alu(torch.stack([carry_term1, carry_term2]), "OR")

        return self.bits_to_int(sum_bits)

    def sub(self, a: int, b: int) -> int:
        """
        Subtract using two's complement: a - b = a + (~b + 1)
        Returns the integer difference (modulo 2^num_bits).
        """
        b_bits = self.int_to_bits(b)

        # NOT all bits of b (one's complement)
        not_b_bits = torch.zeros(self.num_bits, device=self.alu.device)
        for i in range(self.num_bits):
            not_b_bits[i] = self.alu(torch.stack([b_bits[i], torch.tensor(0.0, device=self.alu.device)]), "NOT")

        # Convert back to int, add 1 to get two's complement
        not_b = self.bits_to_int(not_b_bits)
        neg_b = self.add(not_b, 1)

        return self.add(a, neg_b)