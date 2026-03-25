"""
Utility functions for the Transformer CPU project.
"""

from .visualization import plot_attention_weights, plot_register_state
from .logging import setup_logger, log_execution_trace

__all__ = [
    'plot_attention_weights',
    'plot_register_state',
    'setup_logger',
    'log_execution_trace',
]
