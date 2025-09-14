import re
import json
from collections import Counter
from typing import List, Dict, Tuple, Optional

class SimpleTokenizer:
    """Simple word-level tokenizer for text processing"""
    
    def __init__(self, vocab_size=10000):
        self.vocab_size = vocab_size
        self.word_to_id = {}
        self.id_to_word = {}
        
        # Special tokens
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"
        
        self.special_tokens = [
            self.pad_token,
            self.unk_token,
            self.bos_token,
            self.eos_token
        ]
        
        # Initialize with special tokens
        for i, token in enumerate(self.special_tokens):
            self.word_to_id[token] = i
            self.id_to_word[i] = token
    
    def preprocess_text(self, text: str) -> str:
        """Preprocess text by cleaning and normalizing"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Add spaces around punctuation
        text = re.sub(r'([.!?,:;()])', r' \1 ', text)
        
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into words"""
        text = self.preprocess_text(text)
        tokens = text.split()
        return tokens
    
    def build_vocab(self, text: str):
        """Build vocabulary from text corpus"""
        print("Building vocabulary...")
        
        # Tokenize text
        tokens = self.tokenize(text)
        
        # Count word frequencies
        word_counts = Counter(tokens)
        
        # Sort by frequency and take top vocab_size - special_tokens
        most_common = word_counts.most_common(self.vocab_size - len(self.special_tokens))
        
        # Add words to vocabulary
        next_id = len(self.special_tokens)
        for word, count in most_common:
            if word not in self.word_to_id:
                self.word_to_id[word] = next_id
                self.id_to_word[next_id] = word
                next_id += 1
        
        print(f"Vocabulary built with {len(self.word_to_id)} tokens")
        print(f"Most common words: {[word for word, _ in most_common[:10]]}")
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs"""
        tokens = self.tokenize(text)
        
        # Add BOS token
        token_ids = [self.word_to_id[self.bos_token]]
        
        # Convert tokens to IDs
        for token in tokens:
            if token in self.word_to_id:
                token_ids.append(self.word_to_id[token])
            else:
                token_ids.append(self.word_to_id[self.unk_token])
        
        # Add EOS token
        token_ids.append(self.word_to_id[self.eos_token])
        
        return token_ids
    
    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs back to text"""
        tokens = []
        
        for token_id in token_ids:
            if token_id in self.id_to_word:
                token = self.id_to_word[token_id]
                # Skip special tokens in output (except for debugging)
                if token not in [self.pad_token, self.bos_token, self.eos_token]:
                    tokens.append(token)
        
        # Join tokens and clean up spacing around punctuation
        text = ' '.join(tokens)
        
        # Fix spacing around punctuation
        text = re.sub(r'\s+([.!?,:;()])', r'\1', text)
        text = re.sub(r'([.!?])\s*', r'\1 ', text)
        
        return text.strip()
    
    def encode_batch(self, texts: List[str], max_length: Optional[int] = None) -> Tuple[List[List[int]], List[int]]:
        """Encode a batch of texts"""
        encoded_texts = []
        lengths = []
        
        for text in texts:
            encoded = self.encode(text)
            if max_length:
                encoded = encoded[:max_length]
            encoded_texts.append(encoded)
            lengths.append(len(encoded))
        
        return encoded_texts, lengths
    
    def pad_sequences(self, sequences: List[List[int]], max_length: Optional[int] = None) -> List[List[int]]:
        """Pad sequences to the same length"""
        if max_length is None:
            max_length = max(len(seq) for seq in sequences)
        
        padded_sequences = []
        for seq in sequences:
            if len(seq) < max_length:
                # Pad with PAD token
                padded_seq = seq + [self.word_to_id[self.pad_token]] * (max_length - len(seq))
            else:
                # Truncate if too long
                padded_seq = seq[:max_length]
            
            padded_sequences.append(padded_seq)
        
        return padded_sequences
    
    def get_vocab(self) -> Dict:
        """Get vocabulary dictionary"""
        return {
            'word_to_id': self.word_to_id,
            'id_to_word': self.id_to_word,
            'vocab_size': len(self.word_to_id)
        }
    
    def load_vocab(self, vocab_dict: Dict):
        """Load vocabulary from dictionary"""
        self.word_to_id = vocab_dict['word_to_id']
        self.id_to_word = {int(k): v for k, v in vocab_dict['id_to_word'].items()}
    
    def save_vocab(self, filepath: str):
        """Save vocabulary to file"""
        vocab_dict = self.get_vocab()
        with open(filepath, 'w') as f:
            json.dump(vocab_dict, f, indent=2)
        print(f"Vocabulary saved to {filepath}")
    
    def load_vocab_file(self, filepath: str):
        """Load vocabulary from file"""
        with open(filepath, 'r') as f:
            vocab_dict = json.load(f)
        self.load_vocab(vocab_dict)
        print(f"Vocabulary loaded from {filepath}")
    
    def get_vocab_size(self) -> int:
        """Get vocabulary size"""
        return len(self.word_to_id)
    
    def get_special_token_ids(self) -> Dict[str, int]:
        """Get special token IDs"""
        return {
            'pad_id': self.word_to_id[self.pad_token],
            'unk_id': self.word_to_id[self.unk_token],
            'bos_id': self.word_to_id[self.bos_token],
            'eos_id': self.word_to_id[self.eos_token]
        }

class BPETokenizer:
    """Byte-Pair Encoding tokenizer (simplified implementation)"""
    
    def __init__(self, vocab_size=10000):
        self.vocab_size = vocab_size
        self.word_freqs = {}
        self.splits = {}
        self.merges = {}
        
    def get_stats(self, splits):
        """Get statistics of symbol pairs"""
        pairs = {}
        for word, freq in splits.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                pairs[pair] = pairs.get(pair, 0) + freq
        return pairs
    
    def merge_vocab(self, pair, splits):
        """Merge the most frequent pair"""
        bigram = re.escape(' '.join(pair))
        p = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
        new_splits = {}
        
        for word in splits:
            new_word = p.sub(''.join(pair), word)
            new_splits[new_word] = splits[word]
        
        return new_splits
    
    def train(self, text: str):
        """Train BPE on text corpus"""
        # This is a simplified implementation
        # In practice, you would use a more sophisticated approach
        words = re.findall(r'\w+', text.lower())
        
        for word in words:
            self.word_freqs[word] = self.word_freqs.get(word, 0) + 1
        
        # Initialize splits
        for word in self.word_freqs:
            self.splits[' '.join(word)] = self.word_freqs[word]
        
        # Learn merges
        for i in range(self.vocab_size):
            pairs = self.get_stats(self.splits)
            if not pairs:
                break
            
            best_pair = max(pairs, key=lambda x: pairs[x])
            self.splits = self.merge_vocab(best_pair, self.splits)
            self.merges[best_pair] = i
