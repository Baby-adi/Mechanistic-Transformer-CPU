import torch
import sys
sys.path.insert(0, '.')
from transformers import LlamaForCausalLM
import pickle

class NISATokenizer:
    def __init__(self):
        self.special_tokens = ['<PAD>', '<BOS>', '<EOS>', '<SEP>', '<UNK>']
        self.registers = [f'R{i}' for i in range(16)]
        self.opcodes = ['ADD', 'SUB', 'AND', 'OR', 'XOR', 'MOV', 'LOAD', 'JEQ', 'PUSH', 'POP']
        self.literals = [str(i) for i in range(256)]
        self.vocab = self.special_tokens + self.registers + self.opcodes + self.literals
        self.token2id = {token: i for i, token in enumerate(self.vocab)}
        self.id2token = {i: token for token, i in self.token2id.items()}
        self.pad_token_id = self.token2id['<PAD>']
        self.bos_token_id = self.token2id['<BOS>']
        self.eos_token_id = self.token2id['<EOS>']

    def encode(self, tokens):
        return [self.token2id.get(t, self.token2id['<UNK>']) for t in tokens]

# Load model - USING CORRECT PATH
print("Loading 32-bit trained model...")
model = LlamaForCausalLM.from_pretrained('./neural_cpu_32bit_336m_final')
tokenizer = NISATokenizer()
model.eval()
if torch.cuda.is_available():
    model = model.cuda()

# OOD Test: 50 chained ADDs (simplified for 32-bit)
print("="*60)
print("OOD STRESS TEST: 50 Chained ADDs (32-bit)")
print("="*60)

results = []
current_val = 0
first_error_step = None

for step in range(50):
    a_bytes = [(current_val >> 24) & 0xFF, (current_val >> 16) & 0xFF, (current_val >> 8) & 0xFF, current_val & 0xFF]
    b_bytes = [0, 0, 0, 1]
    
    input_tokens = ['<BOS>', 'R0'] + [str(b) for b in a_bytes] + ['R1'] + [str(b) for b in b_bytes] + ['ADD', 'R2', '<SEP>']
    input_ids = torch.tensor([tokenizer.encode(input_tokens)], dtype=torch.long)
    if torch.cuda.is_available():
        input_ids = input_ids.cuda()
    
    with torch.no_grad():
        output = model.generate(input_ids, max_new_tokens=12, do_sample=False)
    
    pred_tokens = [tokenizer.id2token.get(i, '<UNK>') for i in output[0].tolist()]
    
    try:
        sep_idx = pred_tokens.index('[SEP]')
        pred_val = None
        for i in range(sep_idx, len(pred_tokens)):
            if pred_tokens[i] == 'R2' and i + 4 < len(pred_tokens):
                bytes_val = [int(pred_tokens[i+j]) for j in range(1, 5) if pred_tokens[i+j].isdigit()]
                if len(bytes_val) == 4:
                    pred_val = (bytes_val[0] << 24) + (bytes_val[1] << 16) + (bytes_val[2] << 8) + bytes_val[3]
                break
        
        expected = (current_val + 1) & 0xFFFFFFFF
        correct = (pred_val == expected) if pred_val is not None else False
        
        if not correct and first_error_step is None:
            first_error_step = step
            print(f"\n*** FIRST ERROR at Step {step} ***")
            print(f"  Expected: 0x{expected:08X}, Got: {pred_val}")
            print(f"  Tokens: {pred_tokens[sep_idx:sep_idx+10]}")
        
        results.append(correct)
        if correct:
            current_val = expected
            
    except Exception as e:
        if first_error_step is None:
            first_error_step = step
        results.append(False)

accuracy = sum(results) / len(results) * 100
print(f"\n{'='*60}")
print(f"RESULTS:")
print(f"  Total steps: {len(results)}")
print(f"  First error: Step {first_error_step if first_error_step is not None else 'None'}")
print(f"  Accuracy: {accuracy:.1f}% ({sum(results)}/{len(results)})")
print(f"{'='*60}")
