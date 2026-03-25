"""
Train a Llama-class model to learn N-ISA execution.
This script generates synthetic execution traces and trains a transformer
to predict the next state given current state and instruction.
"""
import torch
import random
from torch.utils.data import IterableDataset
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Trainer,
    TrainingArguments
)

# 1. THE CUSTOM VOCABULARY & TOKENIZER

class AlgorithmicTokenizer:
    def __init__(self):
        self.tokens = ["<BOS>", "<EOS>", "<PAD>", "[SEP]"]
        self.tokens += [f"R{i}" for i in range(16)]  # Registers R0-R15
        self.tokens += ["ADD", "SUB", "LOAD", "MOV", "JEQ", "PUSH", "POP", "CALL", "RET", "YIELD", "HALT"]
        self.tokens += [str(i) for i in range(256)]  # 8-bit values 0-255
        self.tokens += ["_"]  # Unused argument placeholder

        self.token2id = {t: i for i, t in enumerate(self.tokens)}
        self.id2token = {i: t for i, t in enumerate(self.tokens)}
        self.vocab_size = len(self.tokens)
        self.pad_token_id = self.token2id["<PAD>"]
        self.bos_token_id = self.token2id["<BOS>"]
        self.eos_token_id = self.token2id["<EOS>"]

    def encode(self, text_list):
        return [self.token2id.get(t, self.token2id["<PAD>"]) for t in text_list]

    def decode(self, ids):
        return [self.id2token.get(i, "<UNK>") for i in ids]


tokenizer = AlgorithmicTokenizer()

# 2. THE INFINITE PROCEDURAL DATASET

class InfiniteExecutionDataset(IterableDataset):
    def __init__(self, tokenizer, max_length=128):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def generate_trace(self):
        """Generate a single execution trace with state transition."""
        # Random initial state
        r0_val = random.randint(0, 127)
        r1_val = random.randint(0, 127)
        r2_val = random.randint(0, 127)

        # Random instruction
        opcode = random.choice(["ADD", "SUB", "AND", "OR", "XOR", "LOAD"])
        dest_reg = random.choice(["R0", "R1", "R2"])

        # Compute target state based on operation
        if opcode == "ADD":
            result = (r0_val + r1_val) % 256
        elif opcode == "SUB":
            result = (r0_val - r1_val) % 256
        elif opcode == "AND":
            result = (r0_val & r1_val) % 256
        elif opcode == "OR":
            result = (r0_val | r1_val) % 256
        elif opcode == "XOR":
            result = (r0_val ^ r1_val) % 256
        else:  # LOAD
            result = random.randint(0, 255)

        # Format: <BOS> [State T] [CMD] [SEP] [State T+1] <EOS>
        state_t = ["<BOS>", "R0", str(r0_val), "R1", str(r1_val), "R2", str(r2_val),
                   opcode, dest_reg, "[SEP]"]

        # Compute new state based on destination
        new_r0, new_r1, new_r2 = r0_val, r1_val, r2_val
        if dest_reg == "R0":
            new_r0 = result
        elif dest_reg == "R1":
            new_r1 = result
        elif dest_reg == "R2":
            new_r2 = result

        state_t1 = ["R0", str(new_r0), "R1", str(new_r1), "R2", str(new_r2), "<EOS>"]

        # Encode
        input_ids = self.tokenizer.encode(state_t + state_t1)

        # Labels: mask prefix, only predict State T+1
        sep_idx = len(state_t)
        labels = [-100] * sep_idx + self.tokenizer.encode(state_t1)

        # Pad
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


# 3. MODEL CONFIGURATION

config = LlamaConfig(
    vocab_size=tokenizer.vocab_size,
    hidden_size=1024,
    intermediate_size=4096,
    num_hidden_layers=20,
    num_attention_heads=16,
    num_key_value_heads=16,
    max_position_embeddings=512,
    pad_token_id=tokenizer.pad_token_id,
    bos_token_id=tokenizer.bos_token_id,
    eos_token_id=tokenizer.eos_token_id,
    attn_implementation="eager"  # Use "flash_attention_2" if available
)

print(f"Initializing 250M Parameter Causal Transformer...")
model = LlamaForCausalLM(config)
print(f"Total Parameters: {model.num_parameters() / 1e6:.1f} Million")


# 4. TRAINING ARGUMENTS & EXECUTION

training_args = TrainingArguments(
    output_dir="./neural_cpu_250M",
    max_steps=50000,
    per_device_train_batch_size=64,
    gradient_accumulation_steps=2,
    learning_rate=3e-4,
    weight_decay=0.01,
    bf16=torch.cuda.is_available(),
    logging_steps=100,
    save_steps=5000,
    dataloader_num_workers=4,
    report_to="none",
    remove_unused_columns=False,
)

# Initialize dataset and trainer
train_dataset = InfiniteExecutionDataset(tokenizer, max_length=64)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
)

if __name__ == "__main__":
    print("="*60)
    print("Starting Training on Neural CPU")
    print("="*60)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("Running on CPU")
    print("="*60)

    trainer.train()
    trainer.save_model("./neural_cpu_250M_final")
    print("Training Complete. Model saved to ./neural_cpu_250M_final")
