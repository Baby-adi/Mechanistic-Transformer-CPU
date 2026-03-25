"""
Test for the Hybrid Neuro-Symbolic Architecture (Methodology B).

This test validates the integration between:
1. The Mechanistic Transformer (deterministic hardware execution)
2. The LLM Planner (probabilistic semantic reasoning)

The YIELD protocol enables runtime handoff between these two components.
"""
import sys
import os
import unittest
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.architecture.alu import MechanisticALU, NeuralRippleCarryAdder
from src.engine.cpu import TransformerCPU


class TestHybridArchitecture(unittest.TestCase):
    """
    Tests for the Hybrid Neuro-Symbolic Operating System.

    Validates Methodology B: The LLM acts as the OS/Compiler while the
    Mechanistic Transformer provides exact execution.
    """

    def setUp(self):
        self.cpu = TransformerCPU(num_registers=4, device="cpu")
        self.alu = MechanisticALU(device="cpu")
        self.adder = NeuralRippleCarryAdder(self.alu, num_bits=8)

    def test_mechanistic_vs_python_arithmetic(self):
        """
        Demonstrate that mechanistic arithmetic is deterministic and exact,
        unlike LLM-based arithmetic which degrades over context.
        """
        # Mechanistic execution (100% deterministic)
        a, b = 42, 17
        mechanistic_result = self.adder.add(a, b)

        # Python native (reference)
        python_result = a + b

        self.assertEqual(mechanistic_result, python_result)
        self.assertEqual(mechanistic_result, 59)

    def test_cpu_state_serialization(self):
        """
        Test that CPU state can be serialized for YIELD handoff.
        This is the mechanism by which the Transformer CPU pauses and
        hands control to the LLM Planner.
        """
        # Set up some state
        self.cpu.registers[0] = 0.0  # R0 is always 0
        self.cpu.registers[1] = 42.0
        self.cpu.registers[2] = 17.0
        self.cpu.pc = 5
        self.cpu.stack = [3, 7]  # Simulated call stack

        # Serialize state
        state = self.cpu.get_state_dict()

        # Verify all state is captured
        self.assertEqual(state['pc'], 5)
        self.assertEqual(state['registers'][1], 42.0)
        self.assertEqual(state['registers'][2], 17.0)
        self.assertEqual(state['stack'], [3, 7])
        self.assertFalse(state['halted'])

        # Verify state can be restored
        new_cpu = TransformerCPU(num_registers=4, device="cpu")
        new_cpu.load_state_dict(state)

        self.assertEqual(new_cpu.pc, 5)
        self.assertEqual(new_cpu.registers[1].item(), 42.0)
        self.assertEqual(new_cpu.stack, [3, 7])

    def test_yield_handoff_simulation(self):
        """
        Simulate the YIELD protocol without actual LLM calls.
        Demonstrates the handoff mechanism.
        """
        program = [
            "LOAD 5 _ R1",      # 0: Initialize R1
            "LOAD 3 _ R2",      # 1: Initialize R2
            "ADD R1 R2 R3",     # 2: R3 = R1 + R2 (mechanistic)
            "YIELD _ _ _",      # 3: Handoff to LLM
            "HALT _ _ _"        # 4: Halt
        ]

        execution_trace = []
        pc = 0
        max_cycles = 10

        while pc < len(program) and pc < max_cycles:
            inst = program[pc]
            result = self.cpu.step(inst)
            execution_trace.append({
                'pc': pc,
                'instruction': inst,
                'registers': self.cpu.registers.tolist().copy()
            })

            if result == "YIELD":
                # Simulate LLM response
                # In real execution, LLM would:
                # 1. Receive state dump
                # 2. Generate next instructions
                # 3. Inject them into program
                self.assertEqual(self.cpu.registers[3].item(), 8.0)  # 5 + 3
                break
            elif result == False:  # HALT
                break

            pc += 1

        self.assertTrue(any(t['instruction'].startswith('YIELD') for t in execution_trace))

    @patch('src.llm_planner.planner.LLMPlanner._init_gemini')
    def test_llm_compilation_mock(self, mock_init):
        """
        Mock test for LLM compilation.
        Validates that the LLM Planner can convert natural language to N-ISA.
        """
        from src.llm_planner.planner import LLMPlanner

        # Create planner with Ollama (no API key needed)
        planner = LLMPlanner(provider="ollama", model_name="llama3.2")

        # Mock the compile_task to return a test program
        planner.provider = Mock()
        planner.provider.compile_task.return_value = [
            "LOAD 5 _ R1",
            "LOAD 10 _ R2",
            "ADD R1 R2 R3",
            "HALT _ _ _"
        ]

        intent = "Add 5 and 10 and store in R3"
        program = planner.compile_task(intent)

        # Verify program was parsed
        self.assertEqual(len(program), 4)
        self.assertEqual(program[0], "LOAD 5 _ R1")
        self.assertEqual(program[1], "LOAD 10 _ R2")
        self.assertEqual(program[2], "ADD R1 R2 R3")
        self.assertEqual(program[3], "HALT _ _ _")

    def test_end_to_end_mechanistic_execution(self):
        """
        End-to-end test: Execute a full program using only the
        Mechanistic Transformer (no LLM involvement after initial compile).
        """
        program = [
            "LOAD 10 _ R1",     # 0
            "LOAD 5 _ R2",      # 1
            "ADD R1 R2 R3",     # 2: R3 = 15 (mechanistic add)
            "SUB R3 R2 R1",     # 3: R1 = 10 (15 - 5)
            "AND R1 R2 R3",     # 4: R3 = 1 AND 1 = 1 (boolean, not bitwise)
            "HALT _ _ _"        # 5
        ]

        result = self.cpu.execute_program(program)

        self.assertTrue(result['halted'])
        self.assertEqual(result['final_registers'][1], 10.0)  # 15 - 5 = 10
        self.assertEqual(result['final_registers'][3], 1.0)   # boolean AND of non-zero values


class TestComparativeAnalysis(unittest.TestCase):
    """
    Tests that validate the comparative claims in the paper.
    """

    def test_deterministic_vs_stochastic(self):
        """
        Demonstrate that mechanistic execution is deterministic,
        while LLM simulation would be stochastic.
        """
        alu = MechanisticALU(device="cpu")

        # Run same operation 100 times
        results = []
        for _ in range(100):
            inputs = torch.tensor([[1.0, 1.0]])
            result = alu(inputs, "AND")
            results.append(result.item())

        # All results should be identical (deterministic)
        self.assertEqual(len(set(results)), 1)
        self.assertEqual(results[0], 1.0)


if __name__ == '__main__':
    import torch
    unittest.main()
