# PyTorch Transformer Training Framework

## Overview

This is a complete PyTorch-based transformer language model training framework with an interactive Streamlit web interface. The project provides end-to-end capabilities for training transformer models on text data, including data preprocessing, model training, real-time monitoring, and visualization. The framework features a modular architecture with separate components for data handling, model definition, training logic, and visualization utilities.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Streamlit Web Interface**: Single-page application (`app.py`) providing an interactive dashboard for model training and monitoring
- **Real-time Visualization**: Plotly-based charts and metrics display with dark theme customization
- **Responsive Layout**: Wide layout with sidebar controls for training parameters and model configuration

### Model Architecture
- **Transformer Language Model**: Custom implementation with multi-head self-attention mechanism
- **Modular Components**: Separate classes for MultiHeadAttention, PositionalEncoding, and TransformerLM
- **Autoregressive Design**: Causal language modeling with next-token prediction objective

### Data Processing Pipeline
- **SimpleTokenizer**: Word-level tokenization with special tokens (PAD, UNK, BOS, EOS)
- **TextDataset**: Sliding window approach for sequence generation from raw text
- **Preprocessing**: Text normalization, lowercase conversion, and punctuation handling

### Training Infrastructure
- **Trainer Class**: Comprehensive training loop with gradient accumulation and mixed precision support
- **Optimization**: AdamW optimizer with cosine annealing learning rate scheduling
- **Checkpointing**: Automatic model saving and recovery capabilities
- **Metrics Tracking**: Real-time loss monitoring and performance visualization

### Configuration Management
- **Dataclass-based Config**: Centralized TrainingConfig with validation and type hints
- **Flexible Parameters**: Model architecture, training hyperparameters, and data processing settings
- **Default Presets**: Production-ready defaults with customization options

### Visualization System
- **Interactive Dashboards**: Real-time training metrics with Plotly charts
- **Loss Tracking**: Training loss plots with trend analysis
- **Performance Monitoring**: Learning rate, gradient norms, and training speed metrics

## External Dependencies

### Core ML Framework
- **PyTorch**: Primary deep learning framework for model implementation and training
- **NumPy**: Numerical computations and array operations

### Web Interface
- **Streamlit**: Web application framework for the interactive training dashboard
- **Plotly**: Interactive plotting library for real-time visualization and charts

### Data Processing
- **Pandas**: Data manipulation for metrics tracking and analysis
- **JSON**: Configuration serialization and checkpoint metadata storage

### Development Tools
- **Threading**: Background training execution to maintain UI responsiveness
- **DateTime**: Timestamp tracking for training runs and checkpointing
- **OS/Path**: File system operations for model and data management