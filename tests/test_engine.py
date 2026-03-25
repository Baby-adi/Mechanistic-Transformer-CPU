import unittest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.engine.cpu import TransformerCPU

class TestTransformerEngine(unittest.TestCase):
    def setUp(self):
        self.cpu = TransformerCPU(num_registers=4)

    def test_nisa_compilation_and_execution(self):
        # A simple program:
        # R1 = 1 (Increment value)
        # R2 = 3 (Target loop count)
        # R3 = 0 (Current counter)
        program = [
            "LOAD 1 _ R1",       # Line 0
            "LOAD 3 _ R2",       # Line 1
            "LOAD 0 _ R3",       # Line 2
            "JEQ R3 R2 7",       # Line 3: If Counter(R3) == Target(R2), Jump to HALT
            "ADD R3 R1 R3",      # Line 4: Counter = Counter + 1
            "JEQ R0 R0 3",       # Line 5: Unconditional Jump back to Line 3 (since R0 always == R0)
            "HALT _ _ _",        # Line 6: (Padding/Safety)
            "HALT _ _ _"         # Line 7: Target HALT
        ]

        max_cycles = 20
        cycles = 0
        
        while not self.cpu.halted and cycles < max_cycles:
            # Fetch instruction
            inst = program[self.cpu.pc]
            # Execute
            self.cpu.step(inst)
            cycles += 1

        # The loop should have run exactly 3 times, making R3 = 3.0
        self.assertEqual(self.cpu.registers[3].item(), 3.0)
        
        # It should have halted on line 7
        self.assertEqual(self.cpu.pc, 7)
        self.assertTrue(self.cpu.halted)

if __name__ == '__main__':
    unittest.main()