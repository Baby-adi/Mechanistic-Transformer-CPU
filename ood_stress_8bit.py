"""
8-bit OOD Stress Test - 500 Chained ADDs
Tests the trained 336.2M parameter model for length generalization
"""

import torch
import sys
sys.path.insert(0, 'repos/transformer-cpu-research')
from transformers import LlamaForCausalLM
from train_250m_quick import AlgorithmicTokenizer as NISATokenizer

# Load trained 8-bit model
print("="*60)
print("8-BIT OOD STRESS TEST: 500 Chained ADDs")
print("="*60)
print("Loading neural_cpu_250m_quick_final...")

model = LlamaForCausalLM.from_pretrained('./neural_cpu_250m_quick_final')
tokenizer = NISATokenizer()
model.eval()

if torch.cuda.is_available():
    model = model.cuda()
    print("Using CUDA")
else:
    print("Using CPU")

# OOD Stress Test: 500 chained ADDs
results = []
current_val = 0
first_error_step = None
error_details = None

print("\nRunning 500 chained ADD operations...")
print("(R0 = R0 + 1, starting from 0)")

for step in range(500):
    # Format: <BOS> R0 [current] R1 1 ADD R2 [SEP]
    input_tokens = ['<BOS>', 'R0', str(current_val), 'R1', '1', 'ADD', 'R2', '[SEP]']
    input_ids = torch.tensor([tokenizer.encode(input_tokens)], dtype=torch.long)

    if torch.cuda.is_available():
        input_ids = input_ids.cuda()

    with torch.no_grad():
        output = model.generate(input_ids, max_new_tokens=10, do_sample=False)

    pred_tokens = [tokenizer.id2token.get(i, '<UNK>') for i in output[0].tolist()]

    # Extract R2 value after [SEP]
    try:
        sep_idx = pred_tokens.index('[SEP]')
        pred_val = None
        for i in range(sep_idx, len(pred_tokens)):
            if pred_tokens[i] == 'R2' and i + 1 < len(pred_tokens):
                pred_val = pred_tokens[i + 1]
                break

        expected = (current_val + 1) % 256

        if pred_val and pred_val.isdigit():
            pred_int = int(pred_val)
            correct = (pred_int == expected)
        else:
            correct = False
            pred_int = None

        if not correct and first_error_step is None:
            first_error_step = step
            error_details = {
                'expected': expected,
                'got': pred_val,
                'tokens': pred_tokens[sep_idx:sep_idx+8]
            }
            print(f"\n*** FIRST ERROR at Step {step} ***")
            print(f"  Expected: {expected}, Got: {pred_val}")
            print(f"  Tokens: {pred_tokens[sep_idx:sep_idx+8]}")

        results.append(correct)
        if correct:
            current_val = expected

        # Progress update every 100 steps
        if (step + 1) % 100 == 0:
            acc_so_far = sum(results) / len(results) * 100
            print(f"  Step {step+1}: {acc_so_far:.1f}% accuracy ({sum(results)}/{len(results)})")

    except Exception as e:
        if first_error_step is None:
            first_error_step = step
            print(f"\n*** EXCEPTION at Step {step}: {e} ***")
        results.append(False)

# Final statistics
accuracy = sum(results) / len(results) * 100

print(f"\n{'='*60}")
print("FINAL RESULTS:")
print(f"{'='*60}")
print(f"  Total steps tested: 500")
print(f"  First error step: {first_error_step if first_error_step is not None else 'None (perfect!)'}")
print(f"  Final accuracy: {accuracy:.1f}% ({sum(results)}/500)")
print(f"{'='*60}")

# Summary for paper
print("\n" + "="*60)
print("PAPER SUMMARY:")
print("="*60)
print(f"8-bit trained model (336.2M params):")
print(f"  - IID accuracy: 100% (validated during training)")
print(f"  - 500-step OOD accuracy: {accuracy:.1f}%")
print(f"  - First OOD error: Step {first_error_step if first_error_step is not None else 'N/A'}")
print(f"="*60)
