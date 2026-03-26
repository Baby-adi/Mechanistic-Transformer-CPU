# Mechanistic Transformer CPU

A constructive proof-of-concept demonstrating that Transformer architectures can execute deterministic von Neumann computation through hand-coded neural logic gates.

## Overview

This repository implements a **Mechanistic Transformer CPU** - a neural architecture where:
- **Self-attention** acts as a deterministic memory bus (highly isolated routing via $	au \to 0$)
- **Feed-Forward Networks** implement exact boolean logic gates (AND, OR, XOR, NOT)
- **N-ISA** (Neural Instruction Set Architecture) provides a programmable interface
- **YIELD Protocol** enables hybrid neuro-symbolic execution with LLM delegation

## Key Results

| Architecture | Bit-Width | Parameters | Accuracy | Guarantee |
|-------------|-----------|------------|----------|-----------|
| Mechanistic  | 8-bit | ~1,280 | 100% | Exact |
| Mechanistic  | 16-bit | ~2,560 | 100% | Exact |
| Mechanistic | 32-bit | ~5,120 | 100% | Exact |
| Trained Transformer | 8-bit | 336M | 100% (IID) | Limited |
| GPT-4 (Zero-Shot) | 8-bit | >1T | ~60-80% | None |

The 336M parameter trained model exhibits the **"Illusion of Perfect Learnability"** - 100% accuracy on in-distribution data but catastrophic failure on OOD tasks (length extrapolation, deep recursion).

## Quick Start

```bash
# Install dependencies
pip install torch numpy

# Run all 37 unit tests
python -m pytest tests/test_comprehensive.py -v

# Test 32-bit mechanistic ALU
python src/architecture/alu_32bit.py

# Generate gold-standard training data
python -c "from src.architecture.alu_32bit import generate_gold_dataset; \
           data = generate_gold_dataset(1000); \
           print(f'Generated {len(data)} traces')"
```

## Repository Structure

```
.
├── src/
│   ├── architecture/
│   │   ├── alu.py              # 8-bit mechanistic ALU
│   │   ├── alu_16bit.py        # 16-bit mechanistic ALU
│   │   ├── alu_32bit.py        # 32-bit mechanistic ALU
│   │   ├── attention.py        # Zero-leakage attention routing
│   │   ├── vocabulary.py       # Orthogonal token embeddings
│   │   └── stack.py            # Tensor-based hardware stack
│   ├── engine/
│   │   ├── cpu.py              # Original CPU implementation
│   │   └── cpu_mechanistic.py  # Token-embedded execution
│   └── llm_planner/
│       └── yield_protocol.py   # YIELD protocol implementation
├── tests/
│   └── test_comprehensive.py   # 37 unit tests across 5 categories
├── paper/
│   └── main.tex                # Full research paper
└── README.md                   # This file
```

## The Constructive-Empirical Duality

This repository contains two complementary artifacts:

### 1. Constructive Proof (src/)
The `src/` directory contains the **hand-coded Mechanistic Transformer CPU** - a constructive proof that exact neural computation is possible:
- `src/architecture/alu_8bit.py`, `alu_16bit.py`, `alu_32bit.py` - Hard-coded boolean logic gates
- `src/architecture/attention.py` - Zero-leakage routing with temperature scaling
- `src/engine/cpu_mechanistic.py` - Full token-embedded execution engine
- **Result**: 100% accuracy with mathematical guarantees

### 2. Empirical Negative Result (EXPERIMENT_RESULTS.md)
The `EXPERIMENT_RESULTS.md` file documents the **336M parameter training study** demonstrating the "Illusion of Perfect Learnability":
- 100% IID accuracy but catastrophic OOD failure
- Length extrapolation breakdown (45% at 64+ tokens)
- Deep recursion failure (12% at depth 5)
- **Conclusion**: Gradient descent alone cannot discover robust state machines

See EXPERIMENT_RESULTS.md for full training logs, convergence data, and OOD stress test results.

### 2. Neural Ripple Carry Adder
Mechanistic FFN implementing:
$$S_i = (A_i \oplus B_i) \oplus C_{i-1}$$
$$C_i = (A_i \land B_i) \lor (C_{i-1} \land (A_i \oplus B_i))$$

### 3. Zero-Leakage Attention
Temperature-scaled softmax approximates Kronecker delta:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\tau}\right) V$$

With $\tau = 0.01$, attention weights achieve $\sim 10^{-44}$ isolation (measured).

### 4. YIELD Protocol
Bounded-error execution splitting:
- **LLM**: Non-deterministic proposal ($\delta \approx 33.3\%$ error)
- **Mechanistic CPU**: Deterministic verification ($\delta = 0\%$ error)

## Validation

Run the comprehensive test suite:

```bash
python -m pytest tests/test_comprehensive.py -v
```

**Test Categories:**
1. **Boolean Logic Gates** (8 tests): AND, OR, XOR, NOT truth tables
2. **Neural Ripple Carry Adder** (6 tests): 10,000 trial addition/subtraction
3. **Zero-Leakage Attention** (9 tests): Routing, orthogonality, temperature ablation
4. **Stack Architecture** (6 tests): PUSH, POP, CALL, RET, overflow/underflow
5. **Token Embedding** (8 tests): Roundtrip encoding/decoding

## Scaling Laws

| Bit-Width | FFN Hidden | Parameters | Theoretical Limit |
|-----------|-----------|------------|-------------------|
| 8-bit | 128 | ~1,280 | 52 bits (floating-point) |
| 16-bit | 256 | ~2,560 | - |
| 32-bit | 512 | ~5,120 | - |

The architecture scales as $O(n)$ in parameters for $n$-bit arithmetic.

## Paper

See `paper/main.tex` for the full research paper including:
- Formal N-ISA specification (Appendix A)
- 336M parameter learnability study (Section 8)
- Computational scaling analysis (Section 11)
- Correctness proofs for YIELD protocol (Section 5.3)

## Citation

```bibtex
@article{mechanistic_transformer_2025,
  title={Simulating von Neumann Architecture within Transformers:
         A Constructive Proof-of-Concept for Deterministic Neural Execution},
  year={2025},
  doi={10.13140/RG.2.2.28061.88805/1},
  url={https://doi.org/10.13140/RG.2.2.28061.88805/1}
}
```

Direct link: https://doi.org/10.13140/RG.2.2.28061.88805/1

## License

Research use only. See paper for theoretical foundations.
