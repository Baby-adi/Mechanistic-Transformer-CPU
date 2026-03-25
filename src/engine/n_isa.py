class NISACompiler:
    """
    Parses and validates the Neural Instruction Set Architecture (N-ISA).
    Format: [OPCODE] [ARG1] [ARG2] [DEST]
    """
    VALID_OPCODES = {
        # Data Movement
        "LOAD", "MOV", "READ", "STORE",
        # Logic & Math
        "AND", "OR", "NOT", "XOR", "ADD", "SUB",
        # Control Flow
        "JEQ", "HALT", "YIELD", "NOP",
        # Stack Operations (Subroutine Support)
        "PUSH", "POP", "CALL", "RET"
    }

    @staticmethod
    def parse(instruction_str):
        """
        Parses a raw assembly string into a dictionary.
        Example: "LOAD 5 _ R1" -> {'opcode': 'LOAD', 'arg1': '5', 'arg2': '_', 'dest': 'R1'}
        Flexible parsing: pads missing args with '_' to ensure 4-token format.
        """
        # Remove inline comments if the LLM generated them
        if "//" in instruction_str:
            instruction_str = instruction_str.split("//")[0]

        tokens = instruction_str.strip().split()

        if len(tokens) < 1:
            raise ValueError(f"Syntax Error. Instruction cannot be empty: '{instruction_str}'")

        opcode = tokens[0]

        if opcode not in NISACompiler.VALID_OPCODES:
            raise ValueError(f"Illegal Opcode: '{opcode}'")

        # Pad with '_' to ensure 4 tokens [OPCODE, ARG1, ARG2, DEST]
        while len(tokens) < 4:
            tokens.append("_")

        # If more than 4 tokens, truncate (take first 4)
        if len(tokens) > 4:
            tokens = tokens[:4]

        _, arg1, arg2, dest = tokens

        return {
            "opcode": opcode,
            "arg1": arg1,
            "arg2": arg2,
            "dest": dest
        }

    @staticmethod
    def reg_to_id(reg_str):
        """Converts string 'R1' to integer index 1 for the Attention Router."""
        if not reg_str.startswith("R"):
            raise ValueError(f"Expected register (e.g., R1), got {reg_str}")
        return int(reg_str[1:])