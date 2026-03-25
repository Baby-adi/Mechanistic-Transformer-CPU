import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import LlamaForCausalLM, LlamaConfig, TrainingArguments, Trainer
import pickle
import sys
import os
import shutil

sys.path.insert(0, 'repos/transformer-cpu-research')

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

class NISA32BitDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=128):
        with open(data_path, 'rb') as f:
            self.raw_data = pickle.load(f)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.processed = []
        for item in self.raw_data:
            a_bytes = [(item['A'] >> 24) & 0xFF, (item['A'] >> 16) & 0xFF, (item['A'] >> 8) & 0xFF, item['A'] & 0xFF]
            b_bytes = [(item['B'] >> 24) & 0xFF, (item['B'] >> 16) & 0xFF, (item['B'] >> 8) & 0xFF, item['B'] & 0xFF]
            r_bytes = [(item['result_int'] >> 24) & 0xFF, (item['result_int'] >> 16) & 0xFF, (item['result_int'] >> 8) & 0xFF, item['result_int'] & 0xFF]
            input_tokens = ['<BOS>', 'R0'] + [str(b) for b in a_bytes] + ['R1'] + [str(b) for b in b_bytes] + [item['opcode'], 'R2', '<SEP>']
            target_tokens = ['R2'] + [str(b) for b in r_bytes] + ['<EOS>']
            self.processed.append({'input': input_tokens, 'target': target_tokens})

    def __len__(self):
        return len(self.processed)

    def __getitem__(self, idx):
        item = self.processed[idx]
        full_tokens = item['input'] + item['target']
        ids = self.tokenizer.encode(full_tokens)
        input_len = len(item['input'])
        labels = [-100] * input_len + ids[input_len:]
        if len(ids) < self.max_length:
            padding = [self.tokenizer.pad_token_id] * (self.max_length - len(ids))
            ids = ids + padding
            labels = labels + [-100] * (self.max_length - len(labels))
        else:
            ids = ids[:self.max_length]
            labels = labels[:self.max_length]
        return {
            'input_ids': torch.tensor(ids, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long),
            'attention_mask': torch.tensor([1 if id != self.tokenizer.pad_token_id else 0 for id in ids], dtype=torch.long)
        }

def main():
    print('='*60)
    print('336M PARAMETER MODEL - 32-BIT N-ISA TRAINING')
    print('='*60)
    
    tokenizer = NISATokenizer()
    print(f"Vocabulary size: {len(tokenizer.vocab)}")
    
    print("\nLoading 32-bit gold dataset...")
    dataset = NISA32BitDataset('gold_dataset_32bit_100k.pkl', tokenizer)
    print(f"Dataset size: {len(dataset)}")
    
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    print(f"Train: {len(train_dataset)}, Val: {val_size}")

    config = LlamaConfig(
        vocab_size=len(tokenizer.vocab),
        hidden_size=1024,
        num_hidden_layers=20,
        num_attention_heads=16,
        intermediate_size=4096,
        max_position_embeddings=512,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    print("\nInitializing 336M parameter Llama model...")
    model = LlamaForCausalLM(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {total_params/1e6:.1f} Million")

    if os.path.exists("./neural_cpu_32bit_336m"):
        shutil.rmtree("./neural_cpu_32bit_336m")

    training_args = TrainingArguments(
        output_dir="./neural_cpu_32bit_336m",
        num_train_epochs=1,
        max_steps=10000,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        learning_rate=3e-4,
        weight_decay=0.01,
        warmup_steps=500,
        logging_steps=100,
        save_steps=1000,
        eval_steps=1000,
        eval_strategy="steps",
        save_total_limit=2,
        load_best_model_at_end=True,
        bf16=torch.cuda.is_available(),
        dataloader_num_workers=4,
        report_to=["none"],
    )

    trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset, eval_dataset=val_dataset)
    print("\nStarting training...")
    trainer.train()
    print("\nSaving final model...")
    trainer.save_model("./neural_cpu_32bit_336m_final")
    print("Training complete!")

if __name__ == "__main__":
    main()
