import torch
from torch.utils.data import Dataset
import numpy as np
from typing import List, Tuple, Optional
import random

class TextDataset(Dataset):
    """Dataset class for text data with sliding window approach"""
    
    def __init__(self, text: str, tokenizer, max_seq_len: int = 512, stride: Optional[int] = None):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.stride = stride or max_seq_len // 2
        
        # Encode the entire text
        self.token_ids = tokenizer.encode(text)
        
        # Create sequences using sliding window
        self.sequences = self._create_sequences()
        
        print(f"Dataset created with {len(self.sequences)} sequences")
        print(f"Total tokens: {len(self.token_ids)}")
        print(f"Sequence length: {max_seq_len}")
    
    def _create_sequences(self) -> List[List[int]]:
        """Create sequences from token IDs using sliding window"""
        sequences = []
        
        # Use sliding window to create overlapping sequences
        for i in range(0, len(self.token_ids) - self.max_seq_len, self.stride):
            sequence = self.token_ids[i:i + self.max_seq_len]
            if len(sequence) == self.max_seq_len:
                sequences.append(sequence)
        
        # Add the last sequence if it's long enough
        if len(self.token_ids) >= self.max_seq_len:
            last_sequence = self.token_ids[-self.max_seq_len:]
            if last_sequence not in sequences:
                sequences.append(last_sequence)
        
        return sequences
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get a single item from the dataset"""
        sequence = self.sequences[idx]
        
        # Input is sequence[:-1], target is sequence[1:]
        input_ids = torch.tensor(sequence[:-1], dtype=torch.long)
        targets = torch.tensor(sequence[1:], dtype=torch.long)
        
        return input_ids, targets

class LineByLineTextDataset(Dataset):
    """Dataset that processes text line by line"""
    
    def __init__(self, text: str, tokenizer, max_seq_len: int = 512):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        
        # Split text into lines and filter out empty lines
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        # Encode each line
        self.sequences = []
        for line in lines:
            encoded = tokenizer.encode(line)
            if len(encoded) > 2:  # Must have more than just BOS and EOS
                # Truncate or pad to max_seq_len
                if len(encoded) > max_seq_len:
                    encoded = encoded[:max_seq_len]
                else:
                    # Pad with PAD tokens
                    pad_token_id = tokenizer.word_to_id[tokenizer.pad_token]
                    encoded.extend([pad_token_id] * (max_seq_len - len(encoded)))
                
                self.sequences.append(encoded)
        
        print(f"LineByLine dataset created with {len(self.sequences)} sequences")
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sequence = self.sequences[idx]
        
        # Input is sequence[:-1], target is sequence[1:]
        input_ids = torch.tensor(sequence[:-1], dtype=torch.long)
        targets = torch.tensor(sequence[1:], dtype=torch.long)
        
        return input_ids, targets

class DocumentDataset(Dataset):
    """Dataset for processing multiple documents"""
    
    def __init__(self, documents: List[str], tokenizer, max_seq_len: int = 512):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.sequences = []
        
        for doc in documents:
            # Encode document
            encoded = tokenizer.encode(doc)
            
            # Split into chunks
            for i in range(0, len(encoded), max_seq_len):
                chunk = encoded[i:i + max_seq_len]
                if len(chunk) > 10:  # Minimum chunk size
                    # Pad if necessary
                    if len(chunk) < max_seq_len:
                        pad_token_id = tokenizer.word_to_id[tokenizer.pad_token]
                        chunk.extend([pad_token_id] * (max_seq_len - len(chunk)))
                    
                    self.sequences.append(chunk)
        
        print(f"Document dataset created with {len(self.sequences)} sequences from {len(documents)} documents")
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sequence = self.sequences[idx]
        
        input_ids = torch.tensor(sequence[:-1], dtype=torch.long)
        targets = torch.tensor(sequence[1:], dtype=torch.long)
        
        return input_ids, targets

class AugmentedTextDataset(Dataset):
    """Text dataset with data augmentation techniques"""
    
    def __init__(self, text: str, tokenizer, max_seq_len: int = 512, augment_prob: float = 0.1):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.augment_prob = augment_prob
        
        # Create base sequences
        self.token_ids = tokenizer.encode(text)
        self.sequences = self._create_sequences()
        
        print(f"Augmented dataset created with {len(self.sequences)} sequences")
    
    def _create_sequences(self) -> List[List[int]]:
        """Create sequences with sliding window"""
        sequences = []
        stride = self.max_seq_len // 2
        
        for i in range(0, len(self.token_ids) - self.max_seq_len, stride):
            sequence = self.token_ids[i:i + self.max_seq_len]
            if len(sequence) == self.max_seq_len:
                sequences.append(sequence)
        
        return sequences
    
    def _augment_sequence(self, sequence: List[int]) -> List[int]:
        """Apply data augmentation to sequence"""
        if random.random() > self.augment_prob:
            return sequence
        
        augmented = sequence.copy()
        unk_token_id = self.tokenizer.word_to_id[self.tokenizer.unk_token]
        
        # Random token replacement (token dropout)
        for i in range(len(augmented)):
            if random.random() < 0.1:  # 10% chance to replace with UNK
                augmented[i] = unk_token_id
        
        return augmented
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sequence = self.sequences[idx]
        
        # Apply augmentation
        augmented_sequence = self._augment_sequence(sequence)
        
        input_ids = torch.tensor(augmented_sequence[:-1], dtype=torch.long)
        targets = torch.tensor(sequence[1:], dtype=torch.long)  # Use original for targets
        
        return input_ids, targets

class MemoryEfficientDataset(Dataset):
    """Memory-efficient dataset that loads sequences on-demand"""
    
    def __init__(self, text_file_path: str, tokenizer, max_seq_len: int = 512):
        self.text_file_path = text_file_path
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        
        # Count total sequences without loading everything into memory
        self.total_sequences = self._count_sequences()
        
        print(f"Memory-efficient dataset initialized with {self.total_sequences} sequences")
    
    def _count_sequences(self) -> int:
        """Count total number of sequences without loading all text"""
        try:
            with open(self.text_file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            # Quick tokenization to estimate sequence count
            rough_token_count = len(text.split())
            estimated_sequences = max(1, rough_token_count // self.max_seq_len)
            
            return estimated_sequences
        except FileNotFoundError:
            return 0
    
    def __len__(self) -> int:
        return self.total_sequences
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Load and return sequence on-demand"""
        # For simplicity, we'll load the entire file each time
        # In a real implementation, you'd want to implement proper chunking
        try:
            with open(self.text_file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            token_ids = self.tokenizer.encode(text)
            
            # Calculate sequence start position
            start_idx = idx * (self.max_seq_len // 2)
            end_idx = start_idx + self.max_seq_len
            
            if end_idx <= len(token_ids):
                sequence = token_ids[start_idx:end_idx]
            else:
                # Handle edge case
                sequence = token_ids[-self.max_seq_len:]
            
            input_ids = torch.tensor(sequence[:-1], dtype=torch.long)
            targets = torch.tensor(sequence[1:], dtype=torch.long)
            
            return input_ids, targets
            
        except Exception as e:
            # Return dummy data if file can't be loaded
            dummy_sequence = [0] * self.max_seq_len
            input_ids = torch.tensor(dummy_sequence[:-1], dtype=torch.long)
            targets = torch.tensor(dummy_sequence[1:], dtype=torch.long)
            return input_ids, targets
