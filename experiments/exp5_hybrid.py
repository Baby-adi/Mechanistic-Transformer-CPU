import sys
import os
import time

# Ensure src is in the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.llm_planner.planner import LLMPlanner
from src.engine.cpu import TransformerCPU


def run_hybrid_execution(user_intent: str, max_cycles: int = 50, enable_yield: bool = True):
    """
    Execute hybrid neuro-symbolic program.

    Phase 1: LLM compiles natural language intent into N-ISA
    Phase 2: Transformer CPU executes instructions deterministically
    Phase 3 (optional): On YIELD, LLM observes state and generates more code
    """
    print("=" * 60)
    print("HYBRID NEURO-SYMBOLIC EXECUTION INITIATED")
    print("=" * 60)
    print(f"USER INTENT: '{user_intent}'\n")

    # phase 1: The LLM OS (Compilation)
    print(">>> PHASE 1: LLM Compilation (Probabilistic Semantic Reasoning)")
    try:
        import os
        provider = os.environ.get("LLM_PROVIDER", "ollama")
        planner = LLMPlanner(provider=provider)
        program = planner.compile_task(user_intent)
    except Exception as e:
        print(f"[ERROR] LLM Planner failed: {e}")
        print("Make sure OLLAMA_HOST is set for Ollama or GEMINI_API_KEY for Gemini.")
        return

    print("\n[Compiled N-ISA Binary]")
    for i, inst in enumerate(program):
        print(f"  Line {i:02d}: {inst}")
    print("-" * 60)

    # phase 2: the transformer CPU
    print("\n>>> PHASE 2: Hardware Execution (Mechanistic Transformer ALU)")

    # initialize pyTorch CPU with 4 registers
    cpu = TransformerCPU(num_registers=4, device="cpu")
    cpu.reset()

    cycles = 0
    execution_history = []
    yield_count = 0
    max_yields = 5  # prevent infinite yield loops

    # The clock loop
    while not cpu.halted and cycles < max_cycles:
        # Checking if we need more instructions (YIELD may have injected new ones)
        if cpu.pc >= len(program):
            print(f"[INFO] PC ({cpu.pc}) exceeded program length ({len(program)}).")
            break

        current_instruction = program[cpu.pc]

        # Optional: Add a small sleep to watch the clock tick in real-time
        time.sleep(0.1)

        print(f"[Tick {cycles:02d} PC={cpu.pc:02d}] Fetching: {current_instruction}")

        try:
            # Pass the instruction to the engine, which routes it through our PyTorch tensors
            result = cpu.step(current_instruction)
            execution_history.append(current_instruction)

            # Handle YIELD - hand control back to LLM
            if result == "YIELD" and enable_yield and yield_count < max_yields:
                yield_count += 1
                print(f"\n🔄 YIELD encountered. Handing control to LLM Planner (yield #{yield_count})...")

                # Get current CPU state
                cpu_state = cpu.get_state_dict()

                # Ask LLM to generate next instructions based on state
                new_instructions = planner.yield_plan(
                    cpu_state=cpu_state,
                    execution_history=execution_history,
                    user_intent=user_intent
                )

                # Inject new instructions at current PC (replacing from PC onward)
                # This is the self-modifying aspect
                print(f"[INFO] Injecting {len(new_instructions)} new instructions at PC={cpu.pc}")
                program = program[:cpu.pc] + new_instructions

                # Continue execution (don't increment PC, let it fetch from new program)
                cpu.pc += 1  # Move past the YIELD instruction
                cycles += 1
                continue

            elif result == "YIELD" and not enable_yield:
                print("[INFO] YIELD disabled, treating as NOP.")

            cpu.print_state()

            # Check for HALT
            if result == False:
                break

        except Exception as e:
            print(f"\n[HARDWARE FAULT] Execution crashed at PC {cpu.pc}: {e}")
            import traceback
            traceback.print_exc()
            break

        cycles += 1

    print("=" * 60)
    if cpu.halted:
        print(f"EXECUTION SUCCESSFUL. System halted cleanly after {cycles} cycles.")
    elif cycles >= max_cycles:
        print(f"EXECUTION TIMEOUT. Reached max cycles ({max_cycles}). Possible infinite loop.")
    else:
        print("EXECUTION ABORTED. Program counter exceeded memory bounds without HALT.")

    print(f"\nFinal Statistics:")
    print(f"  Total Cycles: {cycles}")
    print(f"  Yields Handled: {yield_count}")
    print(f"  Final Register State:")
    cpu.print_state()
    print("=" * 60)

    return {
        'cycles': cycles,
        'halted': cpu.halted,
        'registers': cpu.registers.tolist(),
        'yields': yield_count
    }


if __name__ == "__main__":
    # Test 1: A simple math operation
    intent_math = "Load 5 into R1, 10 into R2, add them into R3, and then halt."
    run_hybrid_execution(intent_math)

    print("\n\n")

    # Test 2: Control flow and looping (Testing the JEQ router)
    intent_loop = "Count down from 3 to 0. Load 3 into R1, 1 into R2, and 0 into R0. Subtract R2 from R1 and store in R1. Jump back to the subtraction if R1 is not equal to R0. Halt when done."
    run_hybrid_execution(intent_loop)

    print("\n\n")

    # Test 3: Demonstrate YIELD functionality
    intent_yield = "Load 5 into R1, then yield. After yield, load 10 into R2, add R1 and R2 into R3, then halt."
    print("[Test 3: YIELD demonstration]")
    run_hybrid_execution(intent_yield, enable_yield=True)
