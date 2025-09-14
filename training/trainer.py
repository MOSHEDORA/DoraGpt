import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import math
import os
import json
from datetime import datetime
import numpy as np

class Trainer:
    """Trainer class for transformer language model"""
    
    def __init__(self, config, model, dataset, tokenizer):
        self.config = config
        self.model = model
        self.dataset = dataset
        self.tokenizer = tokenizer
        
        # Setup device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Setup data loader
        self.data_loader = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=0,  # Set to 0 for Streamlit compatibility
            pin_memory=torch.cuda.is_available()
        )
        
        # Setup optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            betas=(0.9, 0.95),
            weight_decay=0.1
        )
        
        # Setup learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.max_epochs,
            eta_min=config.learning_rate * 0.1
        )
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_loss = float('inf')
        self.training_history = {
            'epochs': [],
            'train_loss': [],
            'learning_rates': [],
            'tokens_per_second': []
        }
        
        # Metrics
        self.loss_accumulator = []
        
        # Persistent data iterator for proper batch iteration
        # Guard against empty dataset
        if len(self.dataset) == 0:
            raise ValueError("Dataset has no sequences. Try reducing max_seq_len or providing more training data.")
        
        self.data_iterator = iter(self.data_loader)
        
    def warmup_lr_schedule(self, step):
        """Learning rate warmup schedule"""
        if step < self.config.warmup_steps:
            return float(step) / float(max(1, self.config.warmup_steps))
        return 1.0
    
    def train_step(self):
        """Perform a single training step"""
        self.model.train()
        
        # Get next batch from persistent iterator
        try:
            batch = next(self.data_iterator)
        except StopIteration:
            # Guard against empty dataset causing infinite StopIteration
            if len(self.dataset) == 0:
                raise RuntimeError("Dataset became empty during training. Check max_seq_len settings.")
            
            # Reset data loader if we've gone through all data
            self.data_loader = DataLoader(
                self.dataset,
                batch_size=self.config.batch_size,
                shuffle=True,
                num_workers=0,
                pin_memory=torch.cuda.is_available()
            )
            self.data_iterator = iter(self.data_loader)
            batch = next(self.data_iterator)
        
        input_ids, targets = batch
        input_ids = input_ids.to(self.device)
        targets = targets.to(self.device)
        
        # Forward pass
        logits, loss = self.model(input_ids, targets)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config.gradient_clip
        )
        
        # Optimizer step
        self.optimizer.step()
        
        # Update learning rate with warmup
        if self.global_step < self.config.warmup_steps:
            lr_scale = self.warmup_lr_schedule(self.global_step)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.config.learning_rate * lr_scale
        
        self.global_step += 1
        
        # Record loss
        loss_value = loss.item()
        self.loss_accumulator.append(loss_value)
        
        return loss_value
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        epoch_losses = []
        
        for batch_idx, (input_ids, targets) in enumerate(self.data_loader):
            input_ids = input_ids.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass
            logits, loss = self.model(input_ids, targets)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.gradient_clip
            )
            
            # Optimizer step
            self.optimizer.step()
            
            # Update learning rate with warmup
            if self.global_step < self.config.warmup_steps:
                lr_scale = self.warmup_lr_schedule(self.global_step)
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = self.config.learning_rate * lr_scale
            
            self.global_step += 1
            epoch_losses.append(loss.item())
            
            # Log progress
            if batch_idx % 10 == 0:
                print(f"Epoch {self.current_epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}")
        
        # Update scheduler after warmup
        if self.global_step >= self.config.warmup_steps:
            self.scheduler.step()
        
        avg_loss = np.mean(epoch_losses)
        return avg_loss
    
    def evaluate(self):
        """Evaluate the model"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for input_ids, targets in self.data_loader:
                input_ids = input_ids.to(self.device)
                targets = targets.to(self.device)
                
                logits, loss = self.model(input_ids, targets)
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else float('inf')
        return avg_loss
    
    def save_checkpoint(self, filepath):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config.__dict__,
            'training_history': self.training_history,
            'best_loss': self.best_loss,
            'tokenizer_vocab': self.tokenizer.get_vocab()
        }
        
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.training_history = checkpoint['training_history']
        self.best_loss = checkpoint['best_loss']
        
        # Load tokenizer vocab if available
        if 'tokenizer_vocab' in checkpoint:
            self.tokenizer.load_vocab(checkpoint['tokenizer_vocab'])
        
        print(f"Checkpoint loaded from {filepath}")
    
    def train(self, max_epochs=None):
        """Full training loop"""
        if max_epochs is None:
            max_epochs = self.config.max_epochs
        
        print(f"Starting training for {max_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Model parameters: {self.model.get_num_params():,}")
        
        for epoch in range(max_epochs):
            self.current_epoch = epoch
            
            # Train epoch
            avg_loss = self.train_epoch()
            
            # Record metrics
            current_lr = self.optimizer.param_groups[0]['lr']
            tokens_per_second = len(self.dataset) * self.config.max_seq_len / 60  # Approximate
            
            self.training_history['epochs'].append(epoch + 1)
            self.training_history['train_loss'].append(avg_loss)
            self.training_history['learning_rates'].append(current_lr)
            self.training_history['tokens_per_second'].append(tokens_per_second)
            
            print(f"Epoch {epoch + 1}/{max_epochs}, Loss: {avg_loss:.4f}, LR: {current_lr:.2e}")
            
            # Save best model
            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                self.save_checkpoint(f"checkpoints/best_model.pt")
            
            # Save periodic checkpoint
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(f"checkpoints/checkpoint_epoch_{epoch + 1}.pt")
        
        print("Training completed!")
        return self.training_history
    
    def generate_text(self, prompt, max_length=100, temperature=1.0, top_k=50):
        """Generate text using the trained model"""
        self.model.eval()
        
        # Tokenize prompt
        tokens = self.tokenizer.encode(prompt)
        input_ids = torch.tensor([tokens], dtype=torch.long, device=self.device)
        
        # Generate
        with torch.no_grad():
            generated = self.model.generate(
                input_ids,
                max_new_tokens=max_length,
                temperature=temperature,
                top_k=top_k
            )
        
        # Decode generated text
        generated_tokens = generated[0].cpu().numpy().tolist()
        generated_text = self.tokenizer.decode(generated_tokens)
        
        return generated_text
