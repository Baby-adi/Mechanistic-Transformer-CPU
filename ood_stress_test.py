import torch
import sys
sys.path.insert(0, '.')
from transformers import LlamaForCausalLM
from train_250m_quick import NISATokenizer

# Load your trained model
model = LlamaForCausalLM.from_pretrained('./neural_cpu_250m_quick_final')
tokenizer = NISATokenizer()
model.eval()

if torch.cuda.is_available():
    model = model.cuda()

# OOD Stress Test: 500 chained ADDs
print("="*60)
print("OOD STRESS TEST: 500 Chained ADDs")
print("="*60)

# Start with R0=0, R1=1, keep adding R1 to R0
results = []
current_val = 0
first_error_step = None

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
            print(f"\n*** FIRST ERROR at Step {step} ***")
            print(f"  Expected: {expected}, Got: {pred_val}")
            print(f"  Full output: {pred_tokens}")
        
        results.append(correct)
        if correct:
            current_val = expected
        
    except Exception as e:
        if first_error_step is None:
            first_error_step = step
        results.append(False)
        print(f"  Error at step {step}: {e}")

# Final stats
accuracy = sum(results) / len(results) * 100
print(f"\n{'='*60}")
print(f"RESULTS:")
print(f"  Total steps: {len(results)}")
print(f"  First error: Step {first_error_step if first_error_step is not None else 'None'}")
print(f"  Accuracy: {accuracy:.1f}% ({sum(results)}/{len(results)})")
print(f"{'='*60}")
