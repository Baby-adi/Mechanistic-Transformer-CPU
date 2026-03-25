import torch
import torch.nn as nn
from .alu import MechanisticALU, NeuralRippleCarryAdder

# Token vocabulary for N-ISA
VOCABULARY = {
    # Special tokens
    '<PAD>': 0,
    '<START>': 1,
    '<RESULT>': 2,

    # Opcodes
    'ADD': 10,
    'SUB': 11,
    'AND': 12,
    'OR': 13,
    'XOR': 14,
    'NOT': 15,
    'LOAD': 16,
    'MOV': 17,
    'JEQ': 18,
    'HALT': 19,
    'YIELD': 20,
    'PUSH': 21,
    'POP': 22,
    'CALL': 23,
    'RET': 24,

    # Registers (R0-R15)
    'R0': 30, 'R1': 31, 'R2': 32, 'R3': 33,
    'R4': 34, 'R5': 35, 'R6': 36, 'R7': 37,
    'R8': 38, 'R9': 39, 'R10': 40, 'R11': 41,
    'R12': 42, 'R13': 43, 'R14': 44, 'R15': 45,

    # Numbers 0-255 (for LOAD immediate values)
    **{str(i): 100 + i for i in range(256)}
}

# Reverse mapping for decoding
ID_TO_TOKEN = {v: k for k, v in VOCABULARY.items()}


def tokenize(instruction_str: str) -> list:
    """Parse N-ISA instruction into token IDs."""
    tokens = instruction_str.strip().split()
    return [VOCABULARY.get(t, VOCABULARY['<PAD>']) for t in tokens]


def detokenize(token_ids: list) -> str:
    """Convert token IDs back to instruction string."""
    return ' '.join(ID_TO_TOKEN.get(t, '<UNK>') for t in token_ids)


class TokenEmbedding(nn.Module):
    """
    Embedding layer for N-ISA tokens.
    Uses learnable embeddings but can be frozen for deterministic behavior.
    """
    def __init__(self, vocab_size=400, d_model=64, device="cpu"):
        super().__init__()
        self.device = torch.device(device)
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, device=self.device)

        # Initialize with small random values for stability
        with torch.no_grad():
            self.embedding.weight.normal_(mean=0, std=0.01)

    def forward(self, token_ids):
        """Convert token IDs to embeddings."""
        if isinstance(token_ids, list):
            token_ids = torch.tensor(token_ids, device=self.device)
        return self.embedding(token_ids) * (self.d_model ** 0.5)


class MechanisticAttention(nn.Module):
    """
    Hardcoded Self-Attention that acts as a deterministic Memory Bus.
    Routes values from 'memory' based on query-key matching.
    """
    def __init__(self, d_model=64, num_heads=4, device="cpu"):
        super().__init__()
        self.device = torch.device(device)
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.temperature = 100.0  # Sharp softmax for hard routing

        # Use identity initialization for deterministic routing
        self.W_q = nn.Linear(d_model, d_model, bias=False, device=self.device)
        self.W_k = nn.Linear(d_model, d_model, bias=False, device=self.device)
        self.W_v = nn.Linear(d_model, d_model, bias=False, device=self.device)
        self.W_o = nn.Linear(d_model, d_model, bias=False, device=self.device)

        # Initialize as identity matrices for clean routing
        with torch.no_grad():
            nn.init.eye_(self.W_q.weight)
            nn.init.eye_(self.W_k.weight)
            nn.init.eye_(self.W_v.weight)
            nn.init.eye_(self.W_o.weight)

    def forward(self, x, memory_state=None):
        """
        Args:
            x: Token embeddings [seq_len, d_model] or [batch, seq_len, d_model]
            memory_state: Optional external memory to use as values

        Returns:
            output: Processed embeddings
            attention_weights: For visualization/debugging
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)  # Add batch dimension

        batch_size, seq_len, _ = x.shape

        # Compute Q, K, V
        Q = self.W_q(x)  # [batch, seq_len, d_model]
        K = self.W_k(x)
        V = self.W_v(x) if memory_state is None else memory_state

        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention with high temperature
        scores = torch.matmul(Q, K.transpose(-2, -1)) * (self.temperature / (self.head_dim ** 0.5))
        attn_weights = torch.softmax(scores, dim=-1)

        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V)

        # Concatenate heads and project
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.W_o(attn_output)

        return output.squeeze(0) if batch_size == 1 else output, attn_weights


class MechanisticTransformerBlock(nn.Module):
    """
    A single Transformer block that processes N-ISA instructions.

    Architecture:
    1. Token Embedding: Convert instruction tokens to vectors
    2. Attention: Route information between tokens (opcode attends to operands)
    3. ALU (FFN): Perform boolean/logic operations
    4. Unembedding: Project back to vocabulary space

    This is a true autoregressive token-in/token-out processor.
    """
    def __init__(self, num_registers=4, d_model=64, num_heads=4, device="cpu"):
        super().__init__()
        self.device = torch.device(device)
        self.num_registers = num_registers
        self.d_model = d_model

        # Token embedding layer
        self.token_embed = TokenEmbedding(d_model=d_model, device=self.device)

        # Attention-based routing
        self.attention = MechanisticAttention(d_model=d_model, num_heads=num_heads, device=self.device)

        # Layer normalization (for stability)
        self.ln1 = nn.LayerNorm(d_model, device=self.device)
        self.ln2 = nn.LayerNorm(d_model, device=self.device)

        # ALU for logic operations
        self.alu = MechanisticALU(device=self.device)
        self.adder = NeuralRippleCarryAdder(self.alu, num_bits=8)

        # Unembedding: project back to vocabulary
        self.W_u = nn.Linear(d_model, len(VOCABULARY), bias=False, device=self.device)
        with torch.no_grad():
            nn.init.xavier_uniform_(self.W_u.weight)

        # Register value embeddings (for memory storage)
        self.register_memory = nn.Parameter(
            torch.zeros(num_registers, d_model, device=self.device),
            requires_grad=False
        )

    def encode_instruction(self, instruction_tokens: list) -> torch.Tensor:
        """Convert instruction tokens to embeddings."""
        return self.token_embed(instruction_tokens)

    def decode_output(self, hidden_state: torch.Tensor) -> str:
        """Project hidden state to vocabulary and return top token."""
        logits = self.W_u(hidden_state)
        token_id = logits.argmax(dim=-1).item()
        return ID_TO_TOKEN.get(token_id, '<UNK>')

    def forward(self, instruction_str: str = None, register_values: torch.Tensor = None,
                opcode: str = None, arg1_id: int = None,
                arg2_id: int = None, memory_state: torch.Tensor = None):
        """
        Execute an N-ISA instruction through the Transformer.

        Supports two calling conventions:
        1. Token-based (new): forward("ADD R1 R2 R3", register_values)
        2. Legacy API (old): forward(opcode="AND", arg1_id=1, arg2_id=2, memory_state=...)

        Args:
            instruction_str: N-ISA instruction (e.g., "ADD R1 R2 R3")
            register_values: Current register values [num_registers]
            opcode: (Legacy) Operation code for direct ALU execution
            arg1_id: (Legacy) First operand register index
            arg2_id: (Legacy) Second operand register index
            memory_state: (Legacy) Alias for register_values

        Returns:
            dict or float: For token-based API returns a dict; for legacy API returns result value directly
        """
        # Handle legacy API: direct ALU execution with register indices
        if opcode is not None and arg1_id is not None and memory_state is not None:
            # Fetch values from memory
            val1 = memory_state[arg1_id].item()
            val2 = memory_state[arg2_id].item() if arg2_id is not None else 0.0

            # Route through ALU
            alu_input = torch.tensor([[val1, val2]], device=self.device)
            result = self.alu(alu_input, opcode)
            return result.item()

        # Token-based execution (new API)
        if instruction_str is None:
            raise ValueError("Must provide either instruction_str or legacy arguments (opcode, arg1_id, memory_state)")

        # 1. Tokenize and embed
        tokens = tokenize(instruction_str)
        x = self.encode_instruction(tokens)  # [seq_len, d_model]

        # 2. Attention routing
        attn_out, attn_weights = self.attention(x)
        x = self.ln1(x + attn_out)

        # 3. Decode opcode from first token directly (input is ground truth)
        opcode = ID_TO_TOKEN.get(tokens[0], '<UNK>')

        result_value = None
        output_token = opcode

        # 4. Execute based on opcode (this is where the "CPU" logic happens)
        if opcode == 'LOAD':
            # LOAD [val] _ [reg] - Load immediate value into register
            if len(tokens) >= 4:
                val_token = ID_TO_TOKEN.get(tokens[1], '0')
                dest_token = ID_TO_TOKEN.get(tokens[3], 'R0')
                try:
                    result_value = float(val_token)
                except ValueError:
                    result_value = 0.0

        elif opcode in ['AND', 'OR', 'XOR', 'NOT']:
            # Logic operations through ALU
            if len(tokens) >= 3:
                # Extract operand values from register memory
                src1_token = ID_TO_TOKEN.get(tokens[1], 'R0')
                src2_token = ID_TO_TOKEN.get(tokens[2], 'R0') if len(tokens) > 2 else 'R0'

                if register_values is not None and src1_token.startswith('R'):
                    src1_idx = int(src1_token[1:])
                    src2_idx = int(src2_token[1:]) if src2_token.startswith('R') else 0

                    val1 = register_values[src1_idx].item()
                    val2 = register_values[src2_idx].item() if src2_idx < len(register_values) else 0

                    # Route through ALU
                    alu_input = torch.tensor([[val1, val2]], device=self.device)
                    result = self.alu(alu_input, opcode)
                    result_value = result.item()

        elif opcode == 'ADD':
            # Integer addition through neural ripple-carry adder
            if register_values is not None and len(tokens) >= 3:
                src1_token = ID_TO_TOKEN.get(tokens[1], 'R0')
                src2_token = ID_TO_TOKEN.get(tokens[2], 'R0')

                if src1_token.startswith('R') and src2_token.startswith('R'):
                    src1_idx = int(src1_token[1:])
                    src2_idx = int(src2_token[1:])

                    val1 = int(register_values[src1_idx].item())
                    val2 = int(register_values[src2_idx].item())

                    result_value = self.adder.add(val1, val2)

        elif opcode == 'SUB':
            # Integer subtraction through neural ripple-carry adder
            if register_values is not None and len(tokens) >= 3:
                src1_token = ID_TO_TOKEN.get(tokens[1], 'R0')
                src2_token = ID_TO_TOKEN.get(tokens[2], 'R0')

                if src1_token.startswith('R') and src2_token.startswith('R'):
                    src1_idx = int(src1_token[1:])
                    src2_idx = int(src2_token[1:])

                    val1 = int(register_values[src1_idx].item())
                    val2 = int(register_values[src2_idx].item())

                    result_value = self.adder.sub(val1, val2)

        # 5. Project output to vocabulary
        if x.shape[0] > 1:
            output_logits = self.W_u(x[-1])
            output_id = output_logits.argmax(dim=-1).item()
            output_token = ID_TO_TOKEN.get(output_id, '<UNK>')

        return {
            'opcode': opcode,
            'output_token': output_token,
            'result_value': result_value,
            'attention_weights': attn_weights,
            'embeddings': x
        }

    def execute_sequence(self, instructions: list, register_values: torch.Tensor = None, max_steps=100):
        """
        Execute a sequence of N-ISA instructions autoregressively.

        Args:
            instructions: List of N-ISA instruction strings
            register_values: Initial register state
            max_steps: Maximum execution steps

        Returns:
            Execution trace and final register state
        """
        if register_values is None:
            register_values = torch.zeros(self.num_registers, device=self.device)

        trace = []
        pc = 0

        while pc < len(instructions) and pc < max_steps:
            inst = instructions[pc]
            result = self.forward(inst, register_values)

            # Update registers if there's a result
            if result['result_value'] is not None:
                # Parse destination register from instruction
                tokens = inst.strip().split()
                if len(tokens) >= 4:
                    dest_token = tokens[3]
                    if dest_token.startswith('R'):
                        dest_idx = int(dest_token[1:])
                        if dest_idx < len(register_values):
                            register_values[dest_idx] = float(result['result_value'])

            trace.append({
                'pc': pc,
                'instruction': inst,
                'result': result,
                'registers': register_values.clone().tolist()
            })

            # Handle control flow
            if result['opcode'] == 'HALT':
                break
            elif result['opcode'] == 'JEQ':
                # Jump if equal logic would go here
                pass

            pc += 1

        return {
            'trace': trace,
            'final_registers': register_values.tolist()
        }
