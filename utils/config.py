from dataclasses import dataclass
from typing import Optional
import json
import torch

@dataclass
class TrainingConfig:
    """Configuration class for training parameters"""
    
    # Model architecture
    vocab_size: int = 10000
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 2048
    max_seq_len: int = 512
    dropout: float = 0.1
    
    # Training parameters
    learning_rate: float = 3e-4
    batch_size: int = 16
    max_epochs: int = 10
    warmup_steps: int = 1000
    gradient_clip: float = 1.0
    weight_decay: float = 0.1
    
    # Data parameters
    dataset_path: str = "data/datasets/sample.txt"
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    
    # Checkpointing
    save_every: int = 5
    checkpoint_dir: str = "checkpoints"
    
    # Generation parameters
    temperature: float = 1.0
    top_k: int = 50
    max_new_tokens: int = 100
    
    # Optimization
    use_mixed_precision: bool = False
    use_gradient_checkpointing: bool = False
    
    def __post_init__(self):
        """Validate configuration after initialization"""
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.train_split + self.val_split + self.test_split <= 1.0, "Split ratios must sum to <= 1.0"
        assert self.learning_rate > 0, "Learning rate must be positive"
        assert self.batch_size > 0, "Batch size must be positive"
        assert self.max_epochs > 0, "Max epochs must be positive"
    
    def save(self, filepath: str):
        """Save configuration to JSON file"""
        config_dict = self.__dict__.copy()
        with open(filepath, 'w') as f:
            json.dump(config_dict, f, indent=2)
        print(f"Configuration saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str):
        """Load configuration from JSON file"""
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        return cls(**config_dict)
    
    def get_model_config(self) -> dict:
        """Get model-specific configuration"""
        return {
            'vocab_size': self.vocab_size,
            'd_model': self.d_model,
            'n_heads': self.n_heads,
            'n_layers': self.n_layers,
            'd_ff': self.d_ff,
            'max_seq_len': self.max_seq_len,
            'dropout': self.dropout
        }
    
    def get_training_config(self) -> dict:
        """Get training-specific configuration"""
        return {
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'max_epochs': self.max_epochs,
            'warmup_steps': self.warmup_steps,
            'gradient_clip': self.gradient_clip,
            'weight_decay': self.weight_decay
        }
    
    def update(self, **kwargs):
        """Update configuration parameters"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown configuration parameter: {key}")
    
    def estimate_memory_usage(self) -> dict:
        """Estimate memory usage for the configuration"""
        # Rough estimates in MB
        model_params = (
            self.vocab_size * self.d_model +  # Token embeddings
            self.max_seq_len * self.d_model +  # Position embeddings
            self.n_layers * (
                4 * self.d_model * self.d_model +  # Attention weights
                2 * self.d_model * self.d_ff  # FFN weights
            )
        )
        
        model_memory = model_params * 4 / (1024 ** 2)  # 4 bytes per float32 param
        
        # Activation memory (rough estimate)
        activation_memory = (
            self.batch_size * self.max_seq_len * self.d_model * 
            self.n_layers * 4 / (1024 ** 2)
        )
        
        return {
            'model_params': model_params,
            'model_memory_mb': model_memory,
            'activation_memory_mb': activation_memory,
            'total_memory_mb': model_memory + activation_memory
        }

@dataclass
class DataConfig:
    """Configuration for data processing"""
    
    # Tokenization
    tokenizer_type: str = "simple"  # "simple", "bpe", "sentencepiece"
    vocab_size: int = 10000
    min_word_freq: int = 2
    
    # Data processing
    max_seq_len: int = 512
    stride: int = 256
    dataset_type: str = "sliding_window"  # "sliding_window", "line_by_line", "document"
    
    # Augmentation
    use_augmentation: bool = False
    augment_prob: float = 0.1
    token_dropout_prob: float = 0.1
    
    # File paths
    raw_data_path: str = "data/raw/"
    processed_data_path: str = "data/processed/"
    vocab_path: str = "data/vocab.json"

@dataclass
class SystemConfig:
    """System and hardware configuration"""
    
    # Device settings
    device: str = "auto"  # "auto", "cpu", "cuda", "mps"
    use_mixed_precision: bool = False
    
    # Distributed training
    use_distributed: bool = False
    world_size: int = 1
    rank: int = 0
    
    # Memory optimization
    gradient_checkpointing: bool = False
    dataloader_num_workers: int = 0
    pin_memory: bool = True
    
    # Logging
    log_level: str = "INFO"
    log_interval: int = 10
    
    # Monitoring
    use_wandb: bool = False
    wandb_project: str = "transformer-training"
    
    def get_device(self):
        """Get the appropriate device"""
        if self.device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"
            else:
                return "cpu"
        return self.device

# Predefined configurations for different model sizes
CONFIGS = {
    "tiny": TrainingConfig(
        d_model=256,
        n_heads=4,
        n_layers=4,
        d_ff=1024,
        batch_size=32,
        vocab_size=5000
    ),
    
    "small": TrainingConfig(
        d_model=512,
        n_heads=8,
        n_layers=6,
        d_ff=2048,
        batch_size=16,
        vocab_size=10000
    ),
    
    "medium": TrainingConfig(
        d_model=768,
        n_heads=12,
        n_layers=12,
        d_ff=3072,
        batch_size=8,
        vocab_size=20000
    ),
    
    "large": TrainingConfig(
        d_model=1024,
        n_heads=16,
        n_layers=24,
        d_ff=4096,
        batch_size=4,
        vocab_size=30000
    )
}

def get_config(size: str = "small") -> TrainingConfig:
    """Get predefined configuration by size"""
    if size in CONFIGS:
        return CONFIGS[size]
    else:
        raise ValueError(f"Unknown config size: {size}. Available: {list(CONFIGS.keys())}")
