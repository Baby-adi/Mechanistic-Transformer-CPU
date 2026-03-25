"""
Generate paper figures
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import matplotlib.pyplot as plt
import numpy as np
from src.architecture.attention import MechanisticAttention
from src.architecture.alu import MechanisticALU, NeuralRippleCarryAdder

# Ensure plots directory exists
PLOTS_DIR = 'figures/plots/'
os.makedirs(PLOTS_DIR, exist_ok=True)

def plot_temperature_ablation():
    """Figure X: Mechanistic Attention Routing (τ=0.01 vs τ=1.0)"""
    print("Generating temperature ablation heatmap...")

    attn = MechanisticAttention(num_registers=4, device='cpu')
    memory = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
    query = torch.tensor([2])  # Target register 2 (value 30)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Low temperature (sharp routing)
    attn.temperature = 0.01
    _, weights_low = attn(query, memory)
    weights_low = weights_low.detach().cpu().numpy()

    im1 = axes[0].imshow(weights_low, cmap='viridis', aspect='auto', vmin=0, vmax=1)
    axes[0].set_title(r'$\tau = 0.01$ (Mechanistic - Sharp One-Hot)', fontsize=12)
    axes[0].set_xlabel('Memory Position')
    axes[0].set_ylabel('Query')
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels([f'R{i}\n({10*(i+1)})' for i in range(4)])
    plt.colorbar(im1, ax=axes[0], label='Attention Weight')

    # High temperature (blurry routing)
    attn.temperature = 1.0
    _, weights_high = attn(query, memory)
    weights_high = weights_high.detach().cpu().numpy()

    im2 = axes[1].imshow(weights_high, cmap='viridis', aspect='auto', vmin=0, vmax=1)
    axes[1].set_title(r'$\tau = 1.0$ (Standard - Distributed)', fontsize=12)
    axes[1].set_xlabel('Memory Position')
    axes[1].set_ylabel('Query')
    axes[1].set_xticks(range(4))
    axes[1].set_xticklabels([f'R{i}\n({10*(i+1)})' for i in range(4)])
    plt.colorbar(im2, ax=axes[1], label='Attention Weight')

    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, 'fig_temperature_ablation.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {save_path}")
    plt.close()

def plot_register_evolution():
    """Figure Y: Register State Evolution (Countdown Loop) - LIVE EXECUTION"""
    print("Generating register state evolution (live CPU execution)...")

    from src.engine.cpu_mechanistic import MechanisticTransformerCPU

    # Live execution of countdown program
    cpu = MechanisticTransformerCPU(num_registers=4, device='cpu')
    program = [
        'LOAD 5 R1',      # R1 = 5 (counter)
        'LOAD 1 R2',      # R2 = 1 (decrement)
        'LOAD 0 R0',      # R0 = 0 (comparison)
        'JEQ R1 R0 8',    # If R1 == 0, jump to HALT
        'SUB R1 R2 R1',   # R1 = R1 - R2
        'JEQ R0 R0 3',    # Jump back to JEQ
        'NOP',            # Padding
        'NOP',            # Padding
        'HALT'            # Stop
    ]

    cpu.load_program(program)

    # Execute and record register states at each cycle
    cycles = []
    r0_values = []
    r1_values = []
    r2_values = []

    cycle = 0
    while not cpu.halted and cycle < 25:  # Safety limit
        # Record current state
        cycles.append(cycle)
        r0_values.append(cpu.registers[0].item())
        r1_values.append(cpu.registers[1].item())
        r2_values.append(cpu.registers[2].item())

        # Execute one step
        cpu.step()
        cycle += 1

    print(f"  Executed {cycle} cycles")
    print(f"  R1 final value: {r1_values[-1]}")

    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(len(cycles))
    width = 0.25

    ax.bar(x - width, r0_values, width, label='R0 (Zero)', color='#2ecc71')
    ax.bar(x, r1_values, width, label='R1 (Counter)', color='#e74c3c')
    ax.bar(x + width, r2_values, width, label='R2 (Decrement)', color='#3498db')

    ax.set_xlabel('Cycle', fontsize=12)
    ax.set_ylabel('Register Value', fontsize=12)
    ax.set_title('Register State Evolution: Countdown Loop (5 → 0)', fontsize=14)
    ax.set_xticks(x[1:])  # Skip 0 to avoid overlap with y-axis
    ax.set_xticklabels([str(c) for c in cycles[1:]])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.margins(x=0)  # Remove gap between y-axis and first bar

    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, 'fig_register_evolution.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {save_path}")
    plt.close()

def plot_arithmetic_accuracy():
    """Figure: Neural Arithmetic Accuracy (10,000 trials)"""
    print("Generating arithmetic accuracy chart...")

    operations = ['Addition\n(Ripple Carry)', 'Subtraction\n(Two\'s Complement)']
    accuracy = [100.0, 100.0]
    times = [8.40, 15.50]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Accuracy chart
    colors = ['#2ecc71', '#3498db']
    bars1 = ax1.bar(operations, accuracy, color=colors, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Neural Arithmetic Accuracy\n(10,000 Trials Each)', fontsize=14)
    ax1.set_ylim(99.5, 100.5)
    ax1.axhline(y=100, color='red', linestyle='--', alpha=0.5, label='Perfect Accuracy')
    ax1.legend()

    for bar, acc in zip(bars1, accuracy):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Execution time chart
    bars2 = ax2.bar(operations, times, color=colors, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Execution Time (seconds)', fontsize=12)
    ax2.set_title('Neural Arithmetic Execution Time\n(10,000 Trials Each)', fontsize=14)

    for bar, t in zip(bars2, times):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{t:.2f}s', ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, 'fig_arithmetic_accuracy.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {save_path}")
    plt.close()

def plot_yield_error_comparison():
    """Figure: YIELD Protocol Error Rate Comparison"""
    print("Generating YIELD error comparison...")

    categories = ['LLM Baseline\n(Zero-Shot)', 'YIELD Protocol\n(Prompt + Retry)']
    error_rates = [33.3, 0.0]
    colors = ['#e74c3c', '#2ecc71']

    fig, ax = plt.subplots(figsize=(8, 6))

    bars = ax.bar(categories, error_rates, color=colors, edgecolor='black', linewidth=2, width=0.6)

    ax.set_ylabel('Syntax / Opcode Error Rate (%)', fontsize=12)
    ax.set_title('YIELD Protocol: Error Rate Comparison\n(1,000 Handoffs)', fontsize=14)
    ax.set_ylim(0, 40)

    for bar, rate in zip(bars, error_rates):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{rate:.1f}%', ha='center', va='bottom', fontsize=14, fontweight='bold')

    # Add annotation
    ax.annotate('33.3% error rate without\nstrict prompting', xy=(0, 33.3), xytext=(0.5, 30),
                arrowprops=dict(arrowstyle='->', color='black'), fontsize=10, ha='center')
    ax.annotate('0.0% error rate with\nYIELD protocol guards', xy=(1, 0), xytext=(0.5, 5),
                arrowprops=dict(arrowstyle='->', color='black'), fontsize=10, ha='center')

    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, 'fig_yield_error_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {save_path}")
    plt.close()

if __name__ == '__main__':
    print("="*60)
    print("GENERATING PAPER FIGURES")
    print("="*60)
    print(f"Output directory: {PLOTS_DIR}")
    print()

    plot_temperature_ablation()
    plot_register_evolution()
    plot_arithmetic_accuracy()
    plot_yield_error_comparison()

    print()
    print("="*60)
    print("ALL FIGURES GENERATED")
    print("="*60)
    print(f"Files saved to: {PLOTS_DIR}/")
    print()
    print("Generated files:")
    for f in os.listdir(PLOTS_DIR):
        if f.endswith('.png'):
            print(f"  - {f}")
