import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
from typing import Dict, List

def create_loss_plot(metrics: Dict[str, List]) -> go.Figure:
    """Create training loss plot"""
    if not metrics['epochs'] or not metrics['train_loss']:
        # Return empty plot if no data
        fig = go.Figure()
        fig.add_annotation(
            text="No training data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="#FFFFFF")
        )
        fig.update_layout(
            title="Training Loss",
            paper_bgcolor="#1E1E1E",
            plot_bgcolor="#1E1E1E",
            font=dict(color="#FFFFFF", family="Courier New"),
            title_font=dict(color="#FF6B35", size=20)
        )
        return fig
    
    fig = go.Figure()
    
    # Training loss
    fig.add_trace(go.Scatter(
        x=metrics['epochs'],
        y=metrics['train_loss'],
        mode='lines+markers',
        name='Training Loss',
        line=dict(color='#FF6B35', width=3),
        marker=dict(size=6, color='#FF6B35')
    ))
    
    # Add trend line
    if len(metrics['epochs']) > 1:
        z = np.polyfit(metrics['epochs'], metrics['train_loss'], 1)
        p = np.poly1d(z)
        trend_y = p(metrics['epochs'])
        
        fig.add_trace(go.Scatter(
            x=metrics['epochs'],
            y=trend_y,
            mode='lines',
            name='Trend',
            line=dict(color='#2E8B57', width=2, dash='dash'),
            opacity=0.7
        ))
    
    fig.update_layout(
        title="Training Loss Over Time",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        paper_bgcolor="#1E1E1E",
        plot_bgcolor="#2E2E2E",
        font=dict(color="#FFFFFF", family="Courier New"),
        title_font=dict(color="#FF6B35", size=20),
        xaxis=dict(
            gridcolor="#4A4A4A",
            linecolor="#FFFFFF",
            tickcolor="#FFFFFF"
        ),
        yaxis=dict(
            gridcolor="#4A4A4A",
            linecolor="#FFFFFF",
            tickcolor="#FFFFFF"
        ),
        legend=dict(
            bgcolor="rgba(46, 46, 46, 0.8)",
            bordercolor="#FF6B35",
            borderwidth=1
        ),
        margin=dict(l=50, r=50, t=80, b=50)
    )
    
    return fig

def create_metrics_dashboard(metrics: Dict[str, List]) -> go.Figure:
    """Create comprehensive metrics dashboard"""
    if not metrics['epochs']:
        # Return empty plot if no data
        fig = make_subplots(rows=2, cols=2, subplot_titles=["No Data Available"] * 4)
        fig.update_layout(
            paper_bgcolor="#1E1E1E",
            plot_bgcolor="#1E1E1E",
            font=dict(color="#FFFFFF", family="Courier New")
        )
        return fig
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Learning Rate", "Tokens per Second", "Loss Smoothed", "Training Progress"),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"type": "indicator"}]]
    )
    
    epochs = metrics['epochs']
    
    # Learning rate plot
    if metrics.get('learning_rates'):
        fig.add_trace(go.Scatter(
            x=epochs,
            y=metrics['learning_rates'],
            mode='lines',
            name='Learning Rate',
            line=dict(color='#4A90E2', width=2)
        ), row=1, col=1)
    
    # Tokens per second
    if metrics.get('tokens_per_second'):
        fig.add_trace(go.Scatter(
            x=epochs,
            y=metrics['tokens_per_second'],
            mode='lines+markers',
            name='Tokens/sec',
            line=dict(color='#2E8B57', width=2),
            marker=dict(size=4)
        ), row=1, col=2)
    
    # Smoothed loss
    if metrics.get('train_loss'):
        # Apply smoothing
        window_size = min(5, len(metrics['train_loss']))
        if window_size > 1:
            smoothed_loss = []
            for i in range(len(metrics['train_loss'])):
                start_idx = max(0, i - window_size // 2)
                end_idx = min(len(metrics['train_loss']), i + window_size // 2 + 1)
                smoothed_loss.append(np.mean(metrics['train_loss'][start_idx:end_idx]))
        else:
            smoothed_loss = metrics['train_loss']
        
        fig.add_trace(go.Scatter(
            x=epochs,
            y=smoothed_loss,
            mode='lines',
            name='Smoothed Loss',
            line=dict(color='#FF6B35', width=3),
            fill='tonexty'
        ), row=2, col=1)
    
    # Progress indicator
    current_epoch = len(epochs)
    max_epochs = 100  # Default, should come from config
    progress = min(100, (current_epoch / max_epochs) * 100)
    
    fig.add_trace(go.Indicator(
        mode="gauge+number+delta",
        value=progress,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Training Progress (%)"},
        delta={'reference': 0},
        gauge={
            'axis': {'range': [None, 100]},
            'bar': {'color': "#FF6B35"},
            'steps': [
                {'range': [0, 50], 'color': "#4A4A4A"},
                {'range': [50, 80], 'color': "#2E8B57"},
                {'range': [80, 100], 'color': "#FF6B35"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ), row=2, col=2)
    
    # Update layout
    fig.update_layout(
        title="Training Metrics Dashboard",
        paper_bgcolor="#1E1E1E",
        plot_bgcolor="#2E2E2E",
        font=dict(color="#FFFFFF", family="Courier New"),
        title_font=dict(color="#FF6B35", size=20),
        showlegend=False,
        height=600,
        margin=dict(l=50, r=50, t=80, b=50)
    )
    
    # Update axes colors
    for i in range(1, 3):
        for j in range(1, 3):
            if i == 2 and j == 2:
                continue  # Skip indicator subplot
            fig.update_xaxes(
                gridcolor="#4A4A4A",
                linecolor="#FFFFFF",
                tickcolor="#FFFFFF",
                row=i, col=j
            )
            fig.update_yaxes(
                gridcolor="#4A4A4A",
                linecolor="#FFFFFF",
                tickcolor="#FFFFFF",
                row=i, col=j
            )
    
    return fig

def create_model_architecture_plot(config) -> go.Figure:
    """Create model architecture visualization"""
    # Create a simplified architecture diagram
    layers = []
    layer_names = []
    
    # Input embedding
    layers.append(1)
    layer_names.append("Token Embedding")
    
    # Transformer blocks
    for i in range(config.n_layers):
        layers.extend([2, 3, 4])
        layer_names.extend([
            f"Block {i+1} - Multi-Head Attention",
            f"Block {i+1} - Layer Norm",
            f"Block {i+1} - Feed Forward"
        ])
    
    # Output
    layers.extend([5, 6])
    layer_names.extend(["Final Layer Norm", "Output Projection"])
    
    # Create color map
    colors = {
        1: "#4A90E2",  # Embedding
        2: "#FF6B35",  # Attention
        3: "#2E8B57",  # Layer Norm
        4: "#FFA500",  # Feed Forward
        5: "#2E8B57",  # Final Layer Norm
        6: "#FF4B4B"   # Output
    }
    
    fig = go.Figure()
    
    # Create bars for each layer
    y_positions = list(range(len(layers)))
    bar_colors = [colors[layer] for layer in layers]
    
    fig.add_trace(go.Bar(
        x=[1] * len(layers),
        y=y_positions,
        orientation='h',
        marker=dict(color=bar_colors),
        text=layer_names,
        textposition='middle right',
        textfont=dict(color="#FFFFFF", size=10),
        showlegend=False
    ))
    
    # Add parameter count annotations
    param_counts = []
    for i, layer in enumerate(layers):
        params = 0  # Initialize params
        if layer == 1:  # Embedding
            params = config.vocab_size * config.d_model
        elif layer == 2:  # Attention
            params = 4 * config.d_model * config.d_model
        elif layer == 3:  # Layer Norm
            params = 2 * config.d_model
        elif layer == 4:  # Feed Forward
            params = 2 * config.d_model * config.d_ff
        elif layer == 5:  # Final Layer Norm
            params = 2 * config.d_model
        elif layer == 6:  # Output
            params = 0  # Tied weights
        
        param_counts.append(f"{params:,}")
        
        # Add annotation
        fig.add_annotation(
            x=1.1,
            y=i,
            text=f"{params:,}",
            showarrow=False,
            font=dict(size=8, color="#FFFFFF"),
            xanchor="left"
        )
    
    fig.update_layout(
        title=f"Model Architecture (Total: {config.estimate_memory_usage()['model_params']:,} params)",
        paper_bgcolor="#1E1E1E",
        plot_bgcolor="#1E1E1E",
        font=dict(color="#FFFFFF", family="Courier New"),
        title_font=dict(color="#FF6B35", size=16),
        xaxis=dict(visible=False),
        yaxis=dict(
            tickmode='array',
            tickvals=y_positions,
            ticktext=layer_names,
            tickfont=dict(size=10)
        ),
        height=max(400, len(layers) * 25),
        margin=dict(l=200, r=100, t=80, b=50)
    )
    
    return fig

def create_attention_heatmap(attention_weights: np.ndarray, tokens: List[str]) -> go.Figure:
    """Create attention weights heatmap"""
    fig = go.Figure(data=go.Heatmap(
        z=attention_weights,
        x=tokens,
        y=tokens,
        colorscale=[
            [0, '#1E1E1E'],
            [0.5, '#FF6B35'],
            [1, '#FFFFFF']
        ],
        showscale=True
    ))
    
    fig.update_layout(
        title="Attention Weights Heatmap",
        paper_bgcolor="#1E1E1E",
        plot_bgcolor="#1E1E1E",
        font=dict(color="#FFFFFF", family="Courier New"),
        title_font=dict(color="#FF6B35", size=16),
        xaxis=dict(tickangle=45),
        height=500
    )
    
    return fig

def create_training_comparison(experiments: Dict[str, Dict]) -> go.Figure:
    """Compare multiple training experiments"""
    fig = go.Figure()
    
    colors = ['#FF6B35', '#2E8B57', '#4A90E2', '#FFA500', '#FF4B4B']
    
    for i, (name, metrics) in enumerate(experiments.items()):
        if 'epochs' in metrics and 'train_loss' in metrics:
            color = colors[i % len(colors)]
            fig.add_trace(go.Scatter(
                x=metrics['epochs'],
                y=metrics['train_loss'],
                mode='lines+markers',
                name=name,
                line=dict(color=color, width=2),
                marker=dict(size=4)
            ))
    
    fig.update_layout(
        title="Training Experiments Comparison",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        paper_bgcolor="#1E1E1E",
        plot_bgcolor="#2E2E2E",
        font=dict(color="#FFFFFF", family="Courier New"),
        title_font=dict(color="#FF6B35", size=20),
        xaxis=dict(
            gridcolor="#4A4A4A",
            linecolor="#FFFFFF",
            tickcolor="#FFFFFF"
        ),
        yaxis=dict(
            gridcolor="#4A4A4A",
            linecolor="#FFFFFF",
            tickcolor="#FFFFFF"
        ),
        legend=dict(
            bgcolor="rgba(46, 46, 46, 0.8)",
            bordercolor="#FF6B35",
            borderwidth=1
        )
    )
    
    return fig
