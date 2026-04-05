import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from torch import Tensor


class ProjectionHead(nn.Module):
    """
    2-layer residual MLP projection head for Stage-3 training.
    
    Architecture:
    - Input -> Hidden (dim=2048) -> LayerNorm -> SiLU -> Dropout(0.1)
    - Hidden -> Output (Predicate Dim)
    - Residual connection if input_dim == hidden_dim
    - Final L2 normalization to ensure output on hypersphere
    """
    def __init__(self, input_dim: int, hidden_dim: int = 2048, output_dim: int = None, dropout: float = 0.1):
        """
        Args:
            input_dim: Input dimension (Qwen2-VL hidden size, e.g., 2048)
            hidden_dim: Hidden dimension (default: 2048)
            output_dim: Output dimension (Predicate anchor dim, default: same as input_dim)
            dropout: Dropout rate (default: 0.1)
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim or input_dim
        self.use_residual = (input_dim == hidden_dim)
        
        # First layer: Input -> Hidden
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.ln = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Second layer: Hidden -> Output
        self.fc2 = nn.Linear(hidden_dim, self.output_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        # 第一层保持 Xavier，它是为了维持方差一致性
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        
        # 第二层使用正态分布初始化
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.01)
        
        # 💡 小建议：如果存在残差连接，fc2.bias 最好也初始化为 0
        # 这样能保证在起始时刻 output \approx input (或 input 的线性映射)
        nn.init.zeros_(self.fc2.bias)
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass with residual connection and L2 normalization.
        
        Architecture:
        1. Input -> Linear -> LayerNorm -> SiLU -> Dropout -> Hidden
        2. Residual: Hidden = Hidden + Input (if dimensions match)
        3. Hidden -> Linear -> Output
        4. Output -> L2 Normalize
        
        Args:
            x: Input tensor [batch_size, input_dim]
        
        Returns:
            Output tensor [batch_size, output_dim], L2 normalized
        """
        # Store input for residual connection
        residual = x
        
        # First layer: Input -> Hidden (dim=2048)
        hidden = self.fc1(x)  # [batch_size, hidden_dim]
        
        # Apply LayerNorm, SiLU, and Dropout
        hidden = self.ln(hidden)
        hidden = F.silu(hidden)  # SiLU (Swish activation)
        hidden = self.dropout(hidden)
        
        # Residual connection (if input_dim == hidden_dim)
        if self.use_residual:
            hidden = hidden + residual  # Residual connection: hidden = transformed + input
        
        # Second layer: Hidden -> Output (Predicate Dim)
        output = self.fc2(hidden)  # [batch_size, output_dim]
        
        # L2 normalization to ensure output on hypersphere
        output = F.normalize(output, p=2, dim=-1)
        
        return output