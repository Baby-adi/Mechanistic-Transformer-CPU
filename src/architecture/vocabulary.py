"""
N-ISA Token Vocabulary and Embedding Matrix

Maps discrete opcodes and registers to orthogonal continuous vectors
for mechanistic routing in the Transformer attention mechanism.
"""
import torch
import torch.nn as nn


class NISAVocabulary:
    """
    N-ISA Instruction Set Vocabulary with mechanistic embeddings.

    Each token is mapped to a strictly orthogonal one-hot vector
    to ensure zero semantic overlap during attention routing.
    """

    # N-ISA Opcodes
    OPCODES = [
        "ADD",      # Addition
        "SUB",      # Subtraction
        "LOAD",     # Load from memory
        "STORE",    # Store to memory
        "JMP",      # Unconditional jump
        "JEQ",      # Jump if equal
        "JNE",      # Jump if not equal
        "PUSH",     # Push to stack
        "POP",      # Pop from stack
        "CALL",     # Call subroutine
        "RET",      # Return from subroutine
        "YIELD",    # Handoff to LLM
        "HALT",     # Stop execution
    ]

    # Registers R0-R15 (R15 is Stack Pointer)
    REGISTERS = [f"R{i}" for i in range(16)]

    # Numbers 0-255 (for 8-bit arithmetic)
    NUMBERS = [str(i) for i in range(256)]

    def __init__(self, device="cpu"):
        self.device = torch.device(device)

        # Build unified vocabulary
        self.tokens = ["<PAD>", "<UNK>"] + self.OPCODES + self.REGISTERS + self.NUMBERS
        self.token_to_id = {token: i for i, token in enumerate(self.tokens)}
        self.id_to_token = {i: token for token, i in self.token_to_id.items()}

        self.vocab_size = len(self.tokens)
        self.num_opcodes = len(self.OPCODES)
        self.num_registers = len(self.REGISTERS)

        # Identity embedding matrix - strictly orthogonal vectors
        # Each token gets a one-hot vector [vocab_size] dimensionality
        self.embedding_matrix = torch.eye(self.vocab_size, device=self.device)

        # Embedding layer (frozen - no learning)
        self.embed = nn.Embedding(self.vocab_size, self.vocab_size, _weight=self.embedding_matrix)
        self.embed.weight.requires_grad = False

        # Unembedding for state serialization
        # Initialize with identity matrix and freeze
        self.unembed = nn.Linear(self.vocab_size, self.vocab_size, bias=False, device=self.device)
        with torch.no_grad():
            self.unembed.weight.copy_(self.embedding_matrix)
        self.unembed.weight.requires_grad = False

    def encode(self, token: str) -> int:
        """Convert token string to integer ID."""
        return self.token_to_id.get(token, self.token_to_id["<UNK>"])

    def encode_sequence(self, tokens: list[str]) -> torch.Tensor:
        """Convert list of tokens to tensor of IDs."""
        ids = [self.encode(t) for t in tokens]
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    def decode(self, token_id: int) -> str:
        """Convert integer ID back to token string."""
        return self.id_to_token.get(token_id, "<UNK>")

    def embed_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Get continuous vector embeddings for token IDs."""
        return self.embed(token_ids)

    def unembed_to_token(self, hidden_state: torch.Tensor) -> str:
        """
        Convert continuous hidden state back to discrete token.
        Uses argmax to snap to nearest discrete vocabulary entry.
        """
        with torch.no_grad():
            logits = self.unembed(hidden_state)
            token_id = torch.argmax(logits, dim=-1).item()
            return self.decode(token_id)

    def is_opcode(self, token: str) -> bool:
        """Check if token is an opcode."""
        return token in self.OPCODES

    def is_register(self, token: str) -> bool:
        """Check if token is a register."""
        return token in self.REGISTERS

    def is_number(self, token: str) -> bool:
        """Check if token is a numeric literal."""
        return token in self.NUMBERS

    def get_register_id(self, reg_token: str) -> int:
        """Get numeric ID for register (0-15 for R0-R15)."""
        if not self.is_register(reg_token):
            raise ValueError(f"{reg_token} is not a register")
        return int(reg_token[1:])  # "R5" -> 5
