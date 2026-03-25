import torch
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.architecture.alu import MechanisticALU

def int_to_bits(n, num_bits=8):
    """Converts integer to a little-endian bit tensor (LSB at index 0)."""
    binary_str = bin(n)[2:].zfill(num_bits)[::-1]
    return torch.tensor([float(bit) for bit in binary_str])

def bits_to_int(bits):
    """Converts little-endian bit tensor back to integer."""
    binary_str = "".join([str(int(b.item())) for b in bits])[::-1]
    return int(binary_str, 2)

class NeuralRippleCarryAdder:
    def __init__(self, alu=None):
        self.alu = alu if alu else MechanisticALU()
        self.device = self.alu.device

    def full_adder(self, a, b, c_in):
        """Executes a 1-bit full addition using strictly Neural Logic Gates."""
        a = torch.tensor([a], device=self.device)
        b = torch.tensor([b], device=self.device)
        c_in = torch.tensor([c_in], device=self.device)

        # 1. A XOR B
        axb = self.alu(torch.stack([a, b], dim=-1), "XOR")
        
        # 2. Sum = (A XOR B) XOR Cin
        sum_out = self.alu(torch.stack([axb, c_in], dim=-1), "XOR")
        
        # 3. A AND B
        a_and_b = self.alu(torch.stack([a, b], dim=-1), "AND")
        
        # 4. Cin AND (A XOR B)
        cin_and_axb = self.alu(torch.stack([c_in, axb], dim=-1), "AND")
        
        # 5. Cout = (A AND B) OR (Cin AND (A XOR B))
        c_out = self.alu(torch.stack([a_and_b, cin_and_axb], dim=-1), "OR")

        return sum_out.item(), c_out.item()

    def add(self, num1, num2, num_bits=8):
        """Adds two integers using the neural full adder loop."""
        bits1 = int_to_bits(num1, num_bits)
        bits2 = int_to_bits(num2, num_bits)
        
        sum_bits = []
        carry = 0.0
        
        # Ripple the carry through each bit from LSB to MSB
        for i in range(num_bits):
            s, carry = self.full_adder(bits1[i].item(), bits2[i].item(), carry)
            sum_bits.append(s)
            
        result_tensor = torch.tensor(sum_bits)
        return bits_to_int(result_tensor)

if __name__ == "__main__":
    adder = NeuralRippleCarryAdder()
    
    # Test our Neural Adder
    a, b = 13, 22
    print(f"Executing Neural Addition: {a} + {b}")
    result = adder.add(a, b, num_bits=8)
    
    print(f"Result: {result}")
    assert result == (a + b), "Neural math failed!"
    print("SUCCESS: The PyTorch ALU successfully computed binary addition using mechanistically engineered gates")