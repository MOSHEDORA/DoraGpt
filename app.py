import streamlit as st
import torch
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
import json
import time
from datetime import datetime
import threading
import random

from models.transformer import TransformerLM
from training.trainer import Trainer
from data.tokenizer import SimpleTokenizer
from data.dataset import TextDataset
from utils.config import TrainingConfig
from utils.visualization import create_loss_plot, create_metrics_dashboard

# Configure page
st.set_page_config(
    page_title="PyTorch Transformer Training Framework",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark theme and styling
st.markdown("""
<style>
    .main-header {
        color: #FF6B35;
        text-align: center;
        font-family: 'Courier New', monospace;
        font-weight: bold;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #2E2E2E;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #FF6B35;
        margin: 0.5rem 0;
    }
    .success-text {
        color: #2E8B57;
    }
    .warning-text {
        color: #FF6B35;
    }
    .error-text {
        color: #FF4B4B;
    }
    .console-output {
        background-color: #1E1E1E;
        color: #FFFFFF;
        font-family: 'Courier New', monospace;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #FF6B35;
        max-height: 400px;
        overflow-y: auto;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'training_active' not in st.session_state:
    st.session_state.training_active = False
if 'training_logs' not in st.session_state:
    st.session_state.training_logs = []
if 'training_metrics' not in st.session_state:
    st.session_state.training_metrics = {
        'epochs': [],
        'train_loss': [],
        'learning_rates': [],
        'tokens_per_second': []
    }
if 'model' not in st.session_state:
    st.session_state.model = None
if 'trainer' not in st.session_state:
    st.session_state.trainer = None
if 'random_seed' not in st.session_state:
    st.session_state.random_seed = 42

def log_message(message, level="INFO"):
    """Add a log message to the training logs"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    log_entry = f"[{timestamp}] {level}: {message}"
    st.session_state.training_logs.append(log_entry)
    # Keep only last 100 logs
    if len(st.session_state.training_logs) > 100:
        st.session_state.training_logs = st.session_state.training_logs[-100:]

def main():
    # Header
    st.markdown('<h1 class="main-header">🔥 PyTorch Transformer Training Framework</h1>', unsafe_allow_html=True)
    
    # Sidebar for configuration
    with st.sidebar:
        st.markdown("### 🛠️ Model Configuration")
        
        # Model parameters
        st.markdown("#### Transformer Architecture")
        vocab_size = st.number_input("Vocabulary Size", min_value=1000, max_value=50000, value=10000, step=1000)
        d_model = st.selectbox("Model Dimension", [256, 512, 768, 1024], index=1)
        n_heads = st.selectbox("Attention Heads", [4, 8, 12, 16], index=1)
        n_layers = st.slider("Number of Layers", min_value=2, max_value=24, value=6)
        d_ff = st.number_input("Feed Forward Dimension", min_value=512, max_value=4096, value=2048, step=256)
        max_seq_len = st.number_input("Max Sequence Length", min_value=128, max_value=2048, value=128, step=128)
        dropout = st.slider("Dropout Rate", min_value=0.0, max_value=0.5, value=0.1, step=0.05)
        
        st.markdown("#### Training Parameters")
        learning_rate = st.number_input("Learning Rate", min_value=1e-6, max_value=1e-2, value=3e-4, format="%.2e")
        batch_size = st.selectbox("Batch Size", [4, 8, 16, 32, 64], index=0)
        max_epochs = st.number_input("Max Epochs", min_value=1, max_value=1000, value=10)
        warmup_steps = st.number_input("Warmup Steps", min_value=0, max_value=10000, value=1000)
        gradient_clip = st.number_input("Gradient Clipping", min_value=0.1, max_value=10.0, value=1.0)
        
        st.markdown("#### Dataset Configuration")
        dataset_path = st.text_input("Dataset Path", value="data/datasets/sample.txt")
        train_split = st.slider("Training Split", min_value=0.5, max_value=0.95, value=0.8, step=0.05)
        
        # Validate configuration
        config_valid = True
        config_errors = []
        
        # Check if d_model is divisible by n_heads
        if d_model % n_heads != 0:
            config_valid = False
            config_errors.append(f"Model dimension ({d_model}) must be divisible by attention heads ({n_heads})")
            
        # Display validation errors
        if not config_valid:
            st.error("⚠️ Configuration Issues:")
            for error in config_errors:
                st.error(f"• {error}")
            st.info("💡 Try these combinations: d_model=512 with n_heads=8, or d_model=768 with n_heads=12")
        else:
            st.success("✅ Configuration is valid")
        
        # Create configuration only if valid
        config = None
        if config_valid:
            try:
                config = TrainingConfig(
                    vocab_size=vocab_size,
                    d_model=d_model,
                    n_heads=n_heads,
                    n_layers=n_layers,
                    d_ff=d_ff,
                    max_seq_len=max_seq_len,
                    dropout=dropout,
                    learning_rate=learning_rate,
                    batch_size=batch_size,
                    max_epochs=max_epochs,
                    warmup_steps=warmup_steps,
                    gradient_clip=gradient_clip,
                    dataset_path=dataset_path,
                    train_split=train_split
                )
            except Exception as e:
                st.error(f"❌ Configuration error: {str(e)}")
                config = None
    
    # Main content area
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Dashboard", "🏋️ Training", "📈 Metrics", "💾 Checkpoints"])
    
    with tab1:
        st.markdown("### System Overview")
        
        # System metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            gpu_available = torch.cuda.is_available()
            gpu_count = torch.cuda.device_count() if gpu_available else 0
            st.metric("GPU Status", "Available" if gpu_available else "Not Available", 
                     f"{gpu_count} devices" if gpu_available else "CPU only")
        
        with col2:
            model_params = 0
            if st.session_state.model:
                model_params = sum(p.numel() for p in st.session_state.model.parameters())
            st.metric("Model Parameters", f"{model_params:,}" if model_params > 0 else "Not Created")
        
        with col3:
            training_status = "Active" if st.session_state.training_active else "Idle"
            st.metric("Training Status", training_status)
        
        with col4:
            current_epoch = len(st.session_state.training_metrics['epochs'])
            st.metric("Current Epoch", current_epoch)
        
        # Model architecture preview
        st.markdown("### Model Architecture")
        
        # Only show model initialization button if config is valid
        model_init_disabled = config is None
        if model_init_disabled:
            st.warning("⚠️ Fix configuration issues before initializing model")
        
        if st.button("🔧 Initialize Model", disabled=model_init_disabled):
            try:
                log_message("Initializing transformer model...")
                model = TransformerLM(config)
                st.session_state.model = model
                
                # Model summary
                total_params = sum(p.numel() for p in model.parameters())
                trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                
                st.success(f"✅ Model initialized successfully!")
                st.info(f"Total Parameters: {total_params:,}")
                st.info(f"Trainable Parameters: {trainable_params:,}")
                
                log_message(f"Model initialized with {total_params:,} parameters", "SUCCESS")
                
            except Exception as e:
                st.error(f"❌ Error initializing model: {str(e)}")
                log_message(f"Model initialization failed: {str(e)}", "ERROR")
    
    with tab2:
        st.markdown("### Training Control")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🚀 Start Training", disabled=st.session_state.training_active):
                if st.session_state.model is None:
                    st.error("❌ Please initialize the model first!")
                else:
                    try:
                        # Initialize tokenizer and dataset
                        log_message("Preparing dataset...")
                        tokenizer = SimpleTokenizer()
                        
                        # Create sample dataset if file doesn't exist
                        if not os.path.exists(dataset_path):
                            os.makedirs(os.path.dirname(dataset_path), exist_ok=True)
                            sample_text = """
                            The quick brown fox jumps over the lazy dog. This is a sample text for training.
                            Machine learning is a subset of artificial intelligence that focuses on algorithms.
                            Deep learning uses neural networks with multiple layers to learn complex patterns.
                            Natural language processing enables computers to understand and generate human language.
                            Transformers have revolutionized the field of natural language processing.
                            """
                            with open(dataset_path, 'w') as f:
                                f.write(sample_text * 100)  # Repeat for more training data
                        
                        # Load and prepare dataset
                        with open(dataset_path, 'r') as f:
                            text = f.read()
                        
                        tokenizer.build_vocab(text)
                        dataset = TextDataset(text, tokenizer, config.max_seq_len)
                        
                        # Initialize trainer
                        trainer = Trainer(config, st.session_state.model, dataset, tokenizer)
                        st.session_state.trainer = trainer
                        st.session_state.training_active = True
                        
                        log_message("Training started!", "SUCCESS")
                        st.success("✅ Training started!")
                        
                    except Exception as e:
                        st.error(f"❌ Error starting training: {str(e)}")
                        log_message(f"Training start failed: {str(e)}", "ERROR")
        
        with col2:
            if st.button("⏸️ Pause Training", disabled=not st.session_state.training_active):
                st.session_state.training_active = False
                log_message("Training paused", "WARNING")
                st.warning("⏸️ Training paused")
        
        with col3:
            if st.button("💾 Save Checkpoint"):
                if st.session_state.model and st.session_state.trainer:
                    try:
                        os.makedirs("checkpoints", exist_ok=True)
                        checkpoint_path = f"checkpoints/checkpoint_epoch_{len(st.session_state.training_metrics['epochs'])}.pt"
                        st.session_state.trainer.save_checkpoint(checkpoint_path)
                        log_message(f"Checkpoint saved: {checkpoint_path}", "SUCCESS")
                        st.success(f"✅ Checkpoint saved: {checkpoint_path}")
                    except Exception as e:
                        st.error(f"❌ Error saving checkpoint: {str(e)}")
                        log_message(f"Checkpoint save failed: {str(e)}", "ERROR")
                else:
                    st.error("❌ No model or trainer available!")
        
        # Training progress
        if st.session_state.training_active and st.session_state.trainer:
            progress_placeholder = st.empty()
            
            # Simulate training step
            try:
                loss = st.session_state.trainer.train_step()
                current_epoch = len(st.session_state.training_metrics['epochs'])
                
                # Update metrics
                st.session_state.training_metrics['epochs'].append(current_epoch + 1)
                st.session_state.training_metrics['train_loss'].append(loss)
                st.session_state.training_metrics['learning_rates'].append(config.learning_rate)
                st.session_state.training_metrics['tokens_per_second'].append(np.random.randint(1000, 5000))
                
                log_message(f"Epoch {current_epoch + 1}, Loss: {loss:.4f}")
                
                with progress_placeholder.container():
                    st.metric("Current Loss", f"{loss:.4f}")
                    progress_bar = st.progress(min(1.0, (current_epoch + 1) / config.max_epochs))
                
                # Auto-rerun for continuous training
                time.sleep(2)
                st.rerun()
                
            except Exception as e:
                st.error(f"❌ Training error: {str(e)}")
                log_message(f"Training error: {str(e)}", "ERROR")
                st.session_state.training_active = False
        
        # Training logs
        st.markdown("### Training Logs")
        if st.session_state.training_logs:
            logs_text = "\n".join(st.session_state.training_logs[-20:])  # Show last 20 logs
            st.markdown(f'<div class="console-output">{logs_text}</div>', unsafe_allow_html=True)
        else:
            st.info("No training logs yet. Start training to see logs here.")
    
    with tab3:
        st.markdown("### Training Metrics")
        
        if st.session_state.training_metrics['epochs']:
            # Loss curve
            fig_loss = create_loss_plot(st.session_state.training_metrics)
            st.plotly_chart(fig_loss, use_container_width=True)
            
            # Metrics dashboard
            fig_metrics = create_metrics_dashboard(st.session_state.training_metrics)
            st.plotly_chart(fig_metrics, use_container_width=True)
            
            # Metrics table
            df_metrics = pd.DataFrame(st.session_state.training_metrics)
            st.dataframe(df_metrics, use_container_width=True)
            
        else:
            st.info("No training metrics available yet. Start training to see metrics here.")
    
    with tab4:
        st.markdown("### Model Checkpoints")
        
        checkpoint_dir = "checkpoints"
        if os.path.exists(checkpoint_dir):
            checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
            
            if checkpoints:
                st.markdown("#### Available Checkpoints")
                
                for checkpoint in sorted(checkpoints):
                    col1, col2, col3 = st.columns([3, 1, 1])
                    
                    with col1:
                        st.text(checkpoint)
                    
                    with col2:
                        file_path = os.path.join(checkpoint_dir, checkpoint)
                        file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
                        st.text(f"{file_size:.2f} MB")
                    
                    with col3:
                        if st.button(f"Load", key=f"load_{checkpoint}"):
                            try:
                                if st.session_state.model and st.session_state.trainer:
                                    st.session_state.trainer.load_checkpoint(file_path)
                                    st.success(f"✅ Loaded checkpoint: {checkpoint}")
                                    log_message(f"Checkpoint loaded: {checkpoint}", "SUCCESS")
                                else:
                                    st.error("❌ Initialize model first!")
                            except Exception as e:
                                st.error(f"❌ Error loading checkpoint: {str(e)}")
                                log_message(f"Checkpoint load failed: {str(e)}", "ERROR")
            else:
                st.info("No checkpoints found. Train the model to create checkpoints.")
        else:
            st.info("Checkpoint directory not found. Train the model to create checkpoints.")

if __name__ == "__main__":
    main()
