"""
Logging utilities for execution tracing and debugging.
"""
import sys
from typing import Optional, TextIO


class ExecutionLogger:
    """
    Logger for CPU execution traces.

    Provides structured logging of instruction execution, register states,
    and memory operations for debugging and analysis.
    """

    def __init__(self, output: Optional[TextIO] = None, verbose: bool = False):
        """
        Initialize logger.

        Args:
            output: Output stream (default: sys.stdout)
            verbose: Enable verbose logging
        """
        self.output = output or sys.stdout
        self.verbose = verbose
        self.cycle_count = 0
        self.history = []

    def log_instruction(self, pc: int, instruction: str, registers: list) -> None:
        """
        Log instruction execution.

        Args:
            pc: Program counter
            instruction: Instruction string
            registers: Current register values
        """
        reg_str = ", ".join(f"R{i}={v:.1f}" for i, v in enumerate(registers[:4]))
        msg = f"Cycle {self.cycle_count:04d} | PC={pc:02d} | {instruction:20s} | {reg_str}"

        if self.verbose:
            self.output.write(msg + "\n")

        self.history.append({
            'cycle': self.cycle_count,
            'pc': pc,
            'instruction': instruction,
            'registers': list(registers)
        })
        self.cycle_count += 1

    def log_event(self, event_type: str, message: str) -> None:
        """Log a system event (e.g., YIELD, HALT, ERROR)."""
        msg = f"[{event_type}] {message}"
        self.output.write(msg + "\n")
        self.history.append({
            'cycle': self.cycle_count,
            'event': event_type,
            'message': message
        })

    def get_history(self) -> list:
        """Get full execution history."""
        return self.history

    def reset(self) -> None:
        """Reset logger state."""
        self.cycle_count = 0
        self.history.clear()


def setup_logger(output: Optional[TextIO] = None, verbose: bool = False) -> ExecutionLogger:
    """
    Create and configure an execution logger.

    Args:
        output: Output stream
        verbose: Enable verbose mode

    Returns:
        Configured ExecutionLogger instance
    """
    return ExecutionLogger(output=output, verbose=verbose)


def log_execution_trace(cpu_state: dict, file_path: Optional[str] = None) -> None:
    """
    Log current CPU state to file or stdout.

    Args:
        cpu_state: Dictionary with pc, registers, stack
        file_path: Optional file to write to
    """
    output = open(file_path, 'w') if file_path else sys.stdout

    try:
        output.write(f"PC: {cpu_state['pc']}\n")
        output.write(f"Registers: {cpu_state['registers']}\n")
        output.write(f"Stack: {cpu_state['stack']}\n")
    finally:
        if file_path:
            output.close()
