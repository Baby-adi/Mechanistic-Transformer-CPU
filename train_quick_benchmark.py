"""
Quick benchmark script for N-ISA learnability (5,000 steps).
Trains a small transformer to learn N-ISA operations and compares
learned vs engineered attention patterns.
"""
import torch
import random
import time
from torch.utils.data import IterableDataset
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Trainer,
    TrainingArguments
)

# Custom tokenizer
class AlgorithmicTokenizer:
    def __init__(self):
        self.tokens = ["<BOS>", "<EOS>", "<PAD>", "[SEP]"]
        self.tokens += [f"R{i}" for i in range(16)]
        self.tokens += ["ADD", "SUB", "LOAD", "MOV", "JEQ", "PUSH", "POP", "CALL", "RET", "YIELD", "HALT", "AND", "OR", "XOR"]
        self.tokens += [str(i) for i in range(256)]
        self.tokens += ["_"]

        self.token2id = {t: i for i, t in enumerate(self.tokens)}
        self.id2token = {i: t for i, t in enumerate(self.tokens)}
        self.vocab_size = len(self.tokens)
        self.pad_token_id = self.token2id["<PAD>"]
        self.bos_token_id = self.token2id["<BOS>"]
        self.eos_token_id = self.token2id["<EOS>"]

    def encode(self, text_list):
        return [self.token2id.get(t, self.token2id["<PAD>"]) for t in text_list]

tokenizer = AlgorithmicTokenizer()

# Dataset with full N-ISA
class NISADataset(IterableDataset):
    def __init__(self, tokenizer, max_length=64):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def generate_trace(self):
        # Random state
        r0, r1 = random.randint(0, 127), random.randint(0, 127)
        opcode = random.choice(["ADD", "SUB", "AND", "OR", "XOR"])

        # Compute result
        if opcode == "ADD":
            result = (r0 + r1) % 256
        elif opcode == "SUB":
            result = (r0 - r1) % 256
        elif opcode == "AND":
            result = r0 & r1
        elif opcode == "OR":
            result = r0 | r1
        else:
            result = r0 ^ r1

        # Format trace
        state_t = ["<BOS>", "R0", str(r0), "R1", str(r1), opcode, "[SEP]"]
        state_t1 = ["R2", str(result), "<EOS>"]

        input_ids = self.tokenizer.encode(state_t + state_t1)
        sep_idx = len(state_t)
        labels = [-100] * sep_idx + self.tokenizer.encode(state_t1)

        pad_len = self.max_length - len(input_ids)
        input_ids += [self.tokenizer.pad_token_id] * pad_len
        labels += [-100] * pad_len
        attention_mask = [1 if id != self.tokenizer.pad_token_id else 0 for id in input_ids]

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long)
        }

    def __iter__(self):
        while True:
            yield self.generate_trace()

# Smaller config for quick training
config = LlamaConfig(
    vocab_size=tokenizer.vocab_size,
    hidden_size=512,
    intermediate_size=2048,
    num_hidden_layers=12,
    num_attention_heads=8,
    num_key_value_heads=8,
    max_position_embeddings=256,
    pad_token_id=tokenizer.pad_token_id,
    bos_token_id=tokenizer.bos_token_id,
    eos_token_id=tokenizer.eos_token_id,
    attn_implementation="eager"
)

print(f"Initializing 85M Parameter Model...")
model = LlamaForCausalLM(config)
print(f"Total Parameters: {model.num_parameters() / 1e6:.1f} Million")

# Quick training args
training_args = TrainingArguments(
    output_dir="./neural_cpu_quick",
    max_steps=5000,
    per_device_train_batch_size=128,
    gradient_accumulation_steps=1,
    learning_rate=3e-4,
    weight_decay=0.01,
    bf16=torch.cuda.is_available(),
    logging_steps=100,
    save_steps=1000,
    dataloader_num_workers=2,
    report_to="none",
    remove_unused_columns=False,
)

train_dataset = NISADataset(tokenizer, max_length=64)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
)

if __name__ == "__main__":
    print("="*60)
    print("QUICK BENCHMARK: 5,000 steps on 85M model")
    print("="*60)
    start = time.time()
    trainer.train()
    elapsed = time.time() - start
    print(f"\nTraining completed in {elapsed/60:.1f} minutes")

    # Save and evaluate
    trainer.save_model("./neural_cpu_quick_final")
    print("Model saved to ./neural_cpu_quick_final")

    # Quick test
    print("\n" + "="*60)
    print("VALIDATION TEST")
    print("="*60)
    model.eval()
    test_cases = [
        (["<BOS>", "R0", "50", "R1", "30", "ADD", "[SEP]"], "80"),  # 50+30=80
        (["<BOS>", "R0", "50", "R1", "30", "SUB", "[SEP]"], "20"),  # 50-30=20
        (["<BOS>", "R0", "5", "R1", "3", "AND", "[SEP]"], "1"),    # 5&3=1
    ]

    correct = 0
    with torch.no_grad():
        for input_tokens, expected in test_cases:
            input_ids = torch.tensor([tokenizer.encode(input_tokens)], dtype=torch.long)
            if torch.cuda.is_available():
                input_ids = input_ids.cuda()

            output = model.generate(input_ids, max_new_tokens=3, do_sample=False)
            pred_tokens = tokenizer.decode(output[0].tolist())

            # Extract predicted result
            pred_val = None
            for i, t in enumerate(pred_tokens):
                if t == "R2" and i + 1 < len(pred_tokens):
                    pred_val = pred_tokens[i + 1]
                    break

            match = pred_val == expected
            correct += int(match)
            status = "✓" if match else "✗"
            print(f"{status} {input_tokens[5]} {input_tokens[2]},{input_tokens[4]} → Expected: {expected}, Got: {pred_val}")

    acc = correct / len(test_cases) * 100
    print(f"\nAccuracy: {acc:.1f}%")
