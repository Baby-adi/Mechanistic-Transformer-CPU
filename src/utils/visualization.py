"""
Visualization utilities for attention weights and execution traces.
"""
import torch
import os
from typing import Optional


def plot_attention_weights(attention_weights: torch.Tensor, title: str = "Attention Weights",
                           save_path: Optional[str] = None, show: bool = True) -> None:
    """
    Plot attention weights as a heatmap.

    Args:
        attention_weights: [seq_len, seq_len] tensor of attention scores
        title: Plot title
        save_path: Path to save figure (e.g., 'paper/figures/attention_heatmap.png')
        show: Whether to display the plot
    """
    try:
        import matplotlib.pyplot as plt

        weights = attention_weights.detach().cpu().numpy()

        plt.figure(figsize=(8, 6))
        plt.imshow(weights, cmap='viridis', aspect='auto')
        plt.colorbar(label='Attention Weight')
        plt.title(title)
        plt.xlabel('Key Position')
        plt.ylabel('Query Position')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved figure to {save_path}")

        if show:
            plt.show()
        else:
            plt.close()
    except ImportError:
        print("matplotlib not installed. Install with: pip install matplotlib")


def plot_register_state(registers: torch.Tensor, title: str = "Register State",
                        save_path: Optional[str] = None, show: bool = True) -> None:
    """
    Plot register values as a bar chart.

    Args:
        registers: [num_registers] tensor of register values
        title: Plot title
        save_path: Path to save figure (e.g., 'paper/figures/register_state.png')
        show: Whether to display the plot
    """
    try:
        import matplotlib.pyplot as plt

        values = registers.detach().cpu().numpy()
        num_regs = len(values)

        plt.figure(figsize=(10, 4))
        plt.bar(range(num_regs), values)
        plt.xlabel('Register')
        plt.ylabel('Value')
        plt.title(title)
        plt.xticks(range(num_regs), [f'R{i}' for i in range(num_regs)])
        plt.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved figure to {save_path}")

        if show:
            plt.show()
        else:
            plt.close()
    except ImportError:
        print("matplotlib not installed. Install with: pip install matplotlib")


def format_instruction_table(instructions: list, pc: Optional[int] = None) -> str:
    """
    Format a list of instructions as a formatted table.

    Args:
        instructions: List of instruction strings
        pc: Current program counter (for highlighting)

    Returns:
        Formatted table string
    """
    lines = []
    lines.append("Line | Instruction")
    lines.append("-" * 30)

    for i, inst in enumerate(instructions):
        marker = ">>>" if i == pc else "   "
        lines.append(f"{marker} {i:02d} | {inst}")

    return "\n".join(lines)
