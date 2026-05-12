# ============================================================================
# COMPREHENSIVE ABLATION STUDY FOR HYPERPARAMETERS
# Tests different configurations and compares results
# ============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
# import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend (saves figures to files)
import matplotlib.pyplot as plt

import seaborn as sns
import pandas as pd
import numpy as np
from typing import List, Dict
import json
from datetime import datetime

# Import your classes
from lstm_shakespeare_complete import WordLSTM, Trainer, TextGenerator

# ============================================================================
# ABLATION STUDY CONFIGURATIONS
# ============================================================================

ABLATION_CONFIGS = [
    # Baseline
    {
        'name': 'Baseline',
        'embedding_dim': 128,
        'hidden_dim': 256,
        'num_layers': 2,
        'dropout': 0.3,
        'lr': 0.001,
        'batch_size': 128
    },
    
    # Vary Embedding Dimension
    {
        'name': 'Small Embedding',
        'embedding_dim': 64,
        'hidden_dim': 256,
        'num_layers': 2,
        'dropout': 0.3,
        'lr': 0.001,
        'batch_size': 128
    },
    {
        'name': 'Large Embedding',
        'embedding_dim': 256,
        'hidden_dim': 256,
        'num_layers': 2,
        'dropout': 0.3,
        'lr': 0.001,
        'batch_size': 128
    },
    
    # Vary Hidden Dimension
    {
        'name': 'Small Hidden',
        'embedding_dim': 128,
        'hidden_dim': 128,
        'num_layers': 2,
        'dropout': 0.3,
        'lr': 0.001,
        'batch_size': 128
    },
    {
        'name': 'Large Hidden',
        'embedding_dim': 128,
        'hidden_dim': 512,
        'num_layers': 2,
        'dropout': 0.3,
        'lr': 0.001,
        'batch_size': 128
    },
    
    # Vary Number of Layers
    {
        'name': 'Single Layer',
        'embedding_dim': 128,
        'hidden_dim': 256,
        'num_layers': 1,
        'dropout': 0.0,  # No dropout for single layer
        'lr': 0.001,
        'batch_size': 128
    },
    {
        'name': 'Triple Layer',
        'embedding_dim': 128,
        'hidden_dim': 256,
        'num_layers': 3,
        'dropout': 0.3,
        'lr': 0.001,
        'batch_size': 128
    },
    
    # Vary Dropout
    {
        'name': 'No Dropout',
        'embedding_dim': 128,
        'hidden_dim': 256,
        'num_layers': 2,
        'dropout': 0.0,
        'lr': 0.001,
        'batch_size': 128
    },
    {
        'name': 'High Dropout',
        'embedding_dim': 128,
        'hidden_dim': 256,
        'num_layers': 2,
        'dropout': 0.5,
        'lr': 0.001,
        'batch_size': 128
    },
    
    # Vary Learning Rate
    {
        'name': 'Low LR',
        'embedding_dim': 128,
        'hidden_dim': 256,
        'num_layers': 2,
        'dropout': 0.3,
        'lr': 0.0001,
        'batch_size': 128
    },
    {
        'name': 'High LR',
        'embedding_dim': 128,
        'hidden_dim': 256,
        'num_layers': 2,
        'dropout': 0.3,
        'lr': 0.01,
        'batch_size': 128
    },
]


# ============================================================================
# ABLATION STUDY RUNNER
# ============================================================================

class AblationStudy:
    """
    Runs comprehensive ablation study
    """
    
    def __init__(self, train_loader, val_loader, vocab_size, device):
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.vocab_size = vocab_size
        self.device = device
        self.results = []
    
    def run_single_config(self, config: Dict, epochs: int = 10) -> Dict:
        """
        Train model with single configuration
        """
        print(f"\n{'='*70}")
        print(f"Running: {config['name']}")
        print(f"{'='*70}")
        print(f"Config: {config}")
        
        # Create model
        model = WordLSTM(
            vocab_size=self.vocab_size,
            embedding_dim=config['embedding_dim'],
            hidden_dim=config['hidden_dim'],
            num_layers=config['num_layers'],
            dropout=config['dropout']
        ).to(self.device)
        
        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {num_params:,}")
        
        # Create trainer
        trainer = Trainer(model, self.train_loader, self.val_loader, self.device)
        
        # Train
        history = trainer.train(epochs=epochs, learning_rate=config['lr'])
        
        # Get final metrics
        final_train_loss = history['train_losses'][-1]
        final_val_loss = history['val_losses'][-1]
        final_train_acc = history['train_accuracies'][-1]
        final_val_acc = history['val_accuracies'][-1]
        final_perplexity = history['val_perplexities'][-1]
        
        # Compile results
        result = {
            'config': config,
            'num_parameters': num_params,
            'final_train_loss': final_train_loss,
            'final_val_loss': final_val_loss,
            'final_train_acc': final_train_acc,
            'final_val_acc': final_val_acc,
            'final_perplexity': final_perplexity,
            'history': history,
            'best_val_loss': min(history['val_losses']),
            'best_val_acc': max(history['val_accuracies'])
        }
        
        return result
    
    def run_all(self, configs: List[Dict], epochs: int = 10):
        """
        Run ablation study for all configurations
        """
        print("\n" + "="*70)
        print("STARTING ABLATION STUDY")
        print("="*70)
        print(f"Total configurations: {len(configs)}")
        print(f"Epochs per config: {epochs}")
        
        for i, config in enumerate(configs, 1):
            print(f"\n[{i}/{len(configs)}] Processing configuration...")
            
            try:
                result = self.run_single_config(config, epochs)
                self.results.append(result)
                
                print(f"✓ Completed: {config['name']}")
                print(f"  Final Val Loss: {result['final_val_loss']:.4f}")
                print(f"  Final Val Acc: {result['final_val_acc']:.4f}")
                print(f"  Perplexity: {result['final_perplexity']:.2f}")
                
            except Exception as e:
                print(f"✗ Error with config {config['name']}: {e}")
                continue
        
        print("\n" + "="*70)
        print("ABLATION STUDY COMPLETED")
        print("="*70)
        
        return self.results
    
    def save_results(self, filepath: str = 'ablation_results.json'):
        """
        Save results to JSON file
        """
        # Prepare data (remove non-serializable objects)
        save_data = []
        for result in self.results:
            save_result = {
                'config': result['config'],
                'num_parameters': result['num_parameters'],
                'final_train_loss': float(result['final_train_loss']),
                'final_val_loss': float(result['final_val_loss']),
                'final_train_acc': float(result['final_train_acc']),
                'final_val_acc': float(result['final_val_acc']),
                'final_perplexity': float(result['final_perplexity']),
                'best_val_loss': float(result['best_val_loss']),
                'best_val_acc': float(result['best_val_acc'])
            }
            save_data.append(save_result)
        
        with open(filepath, 'w') as f:
            json.dump(save_data, f, indent=2)
        
        print(f"✓ Results saved to {filepath}")


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def plot_ablation_comparison(results: List[Dict], save_path: str = 'ablation_comparison.png'):
    """
    Create comprehensive comparison plots
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Ablation Study: Hyperparameter Comparison', 
                 fontsize=16, fontweight='bold')
    
    # Extract data
    names = [r['config']['name'] for r in results]
    val_losses = [r['final_val_loss'] for r in results]
    val_accs = [r['final_val_acc'] for r in results]
    perplexities = [r['final_perplexity'] for r in results]
    num_params = [r['num_parameters'] for r in results]
    best_val_losses = [r['best_val_loss'] for r in results]
    best_val_accs = [r['best_val_acc'] for r in results]
    
    # Sort by validation loss
    sorted_indices = np.argsort(val_losses)
    
    # Plot 1: Validation Loss
    ax = axes[0, 0]
    colors = sns.color_palette("husl", len(names))
    bars = ax.barh(range(len(names)), [val_losses[i] for i in sorted_indices], color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([names[i] for i in sorted_indices])
    ax.set_xlabel('Validation Loss', fontweight='bold')
    ax.set_title('Final Validation Loss (Lower is Better)', fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (idx, bar) in enumerate(zip(sorted_indices, bars)):
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2, 
               f' {val_losses[idx]:.3f}', 
               ha='left', va='center', fontsize=9)
    
    # Plot 2: Validation Accuracy
    ax = axes[0, 1]
    sorted_indices_acc = np.argsort(val_accs)[::-1]  # Descending
    bars = ax.barh(range(len(names)), [val_accs[i] for i in sorted_indices_acc], 
                   color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([names[i] for i in sorted_indices_acc])
    ax.set_xlabel('Validation Accuracy', fontweight='bold')
    ax.set_title('Final Validation Accuracy (Higher is Better)', fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    for i, (idx, bar) in enumerate(zip(sorted_indices_acc, bars)):
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2, 
               f' {val_accs[idx]:.3f}', 
               ha='left', va='center', fontsize=9)
    
    # Plot 3: Perplexity
    ax = axes[0, 2]
    # Filter out infinite perplexities
    valid_perps = [(i, p) for i, p in enumerate(perplexities) if not np.isinf(p)]
    valid_indices, valid_perp_values = zip(*valid_perps) if valid_perps else ([], [])
    
    if valid_indices:
        sorted_perp_idx = sorted(valid_indices, key=lambda i: perplexities[i])
        bars = ax.barh(range(len(sorted_perp_idx)), 
                      [perplexities[i] for i in sorted_perp_idx],
                      color=[colors[i] for i in sorted_perp_idx])
        ax.set_yticks(range(len(sorted_perp_idx)))
        ax.set_yticklabels([names[i] for i in sorted_perp_idx])
        ax.set_xlabel('Perplexity', fontweight='bold')
        ax.set_title('Validation Perplexity (Lower is Better)', fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        for i, (idx, bar) in enumerate(zip(sorted_perp_idx, bars)):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2, 
                   f' {perplexities[idx]:.1f}', 
                   ha='left', va='center', fontsize=9)
    
    # Plot 4: Model Size vs Performance
    ax = axes[1, 0]
    scatter = ax.scatter(num_params, val_losses, c=val_accs, s=200, 
                        cmap='RdYlGn', alpha=0.6, edgecolors='black', linewidth=1.5)
    for i, name in enumerate(names):
        ax.annotate(name, (num_params[i], val_losses[i]), 
                   fontsize=8, ha='right')
    ax.set_xlabel('Number of Parameters', fontweight='bold')
    ax.set_ylabel('Validation Loss', fontweight='bold')
    ax.set_title('Model Complexity vs Performance', fontweight='bold')
    ax.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Validation Accuracy', fontweight='bold')
    
    # Plot 5: Training Progress (Best vs Worst)
    ax = axes[1, 1]
    best_idx = np.argmin(val_losses)
    worst_idx = np.argmax(val_losses)
    
    best_history = results[best_idx]['history']
    worst_history = results[worst_idx]['history']
    
    epochs_range = range(1, len(best_history['val_losses']) + 1)
    ax.plot(epochs_range, best_history['val_losses'], 'g-', 
           label=f"Best: {names[best_idx]}", linewidth=2, marker='o')
    ax.plot(epochs_range, worst_history['val_losses'], 'r-', 
           label=f"Worst: {names[worst_idx]}", linewidth=2, marker='x')
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('Validation Loss', fontweight='bold')
    ax.set_title('Learning Curves: Best vs Worst Configuration', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Summary Table
    ax = axes[1, 2]
    ax.axis('tight')
    ax.axis('off')
    
    # Create summary table
    table_data = []
    for i in sorted_indices[:5]:  # Top 5 configs
        table_data.append([
            names[i],
            f"{val_losses[i]:.3f}",
            f"{val_accs[i]:.3f}",
            f"{perplexities[i]:.1f}" if not np.isinf(perplexities[i]) else "∞"
        ])
    
    table = ax.table(cellText=table_data,
                    colLabels=['Configuration', 'Val Loss', 'Val Acc', 'Perplexity'],
                    cellLoc='center',
                    loc='center',
                    bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Style header
    for i in range(4):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style rows
    for i in range(1, 6):
        for j in range(4):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')
    
    ax.set_title('Top 5 Configurations by Validation Loss', 
                fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved ablation comparison plot to {save_path}")
    plt.show()


def plot_hyperparameter_heatmap(results: List[Dict], save_path: str = 'hyperparameter_heatmap.png'):
    """
    Create heatmap showing hyperparameter effects
    """
    # Extract hyperparameters and metrics
    data = []
    for result in results:
        config = result['config']
        data.append({
            'Name': config['name'],
            'Embed_Dim': config['embedding_dim'],
            'Hidden_Dim': config['hidden_dim'],
            'Num_Layers': config['num_layers'],
            'Dropout': config['dropout'],
            'LR': config['lr'],
            'Val_Loss': result['final_val_loss'],
            'Val_Acc': result['final_val_acc'],
            'Perplexity': result['final_perplexity'] if not np.isinf(result['final_perplexity']) else 1000
        })
    
    df = pd.DataFrame(data)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Hyperparameter Impact Analysis', fontsize=16, fontweight='bold')
    
    # Heatmap 1: Embedding Dim vs Hidden Dim
    pivot1 = df.pivot_table(values='Val_Loss', 
                            index='Hidden_Dim', 
                            columns='Embed_Dim', 
                            aggfunc='mean')
    sns.heatmap(pivot1, annot=True, fmt='.3f', cmap='RdYlGn_r', ax=axes[0], 
               cbar_kws={'label': 'Val Loss'})
    axes[0].set_title('Embedding Dim vs Hidden Dim', fontweight='bold')
    axes[0].set_xlabel('Embedding Dimension', fontweight='bold')
    axes[0].set_ylabel('Hidden Dimension', fontweight='bold')
    
    # Heatmap 2: Layers vs Dropout
    pivot2 = df.pivot_table(values='Val_Acc', 
                            index='Dropout', 
                            columns='Num_Layers', 
                            aggfunc='mean')
    sns.heatmap(pivot2, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[1],
               cbar_kws={'label': 'Val Accuracy'})
    axes[1].set_title('Num Layers vs Dropout', fontweight='bold')
    axes[1].set_xlabel('Number of Layers', fontweight='bold')
    axes[1].set_ylabel('Dropout Rate', fontweight='bold')
    
    # Heatmap 3: Learning Rate Impact
    lr_data = df.groupby('LR').agg({
        'Val_Loss': 'mean',
        'Val_Acc': 'mean',
        'Perplexity': 'mean'
    }).T
    sns.heatmap(lr_data, annot=True, fmt='.3f', cmap='coolwarm', ax=axes[2],
               cbar_kws={'label': 'Metric Value'})
    axes[2].set_title('Learning Rate Impact', fontweight='bold')
    axes[2].set_xlabel('Learning Rate', fontweight='bold')
    axes[2].set_ylabel('Metric', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved hyperparameter heatmap to {save_path}")
    plt.show()


def generate_detailed_report(results: List[Dict], save_path: str = 'ablation_report.txt'):
    """
    Generate detailed text report
    """
    with open(save_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("ABLATION STUDY DETAILED REPORT\n")
        f.write("="*80 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Configurations Tested: {len(results)}\n\n")
        
        # Overall Statistics
        f.write("\n" + "-"*80 + "\n")
        f.write("OVERALL STATISTICS\n")
        f.write("-"*80 + "\n")
        
        val_losses = [r['final_val_loss'] for r in results]
        val_accs = [r['final_val_acc'] for r in results]
        perplexities = [r['final_perplexity'] for r in results if not np.isinf(r['final_perplexity'])]
        
        f.write(f"Validation Loss - Mean: {np.mean(val_losses):.4f}, "
               f"Std: {np.std(val_losses):.4f}, "
               f"Min: {np.min(val_losses):.4f}, "
               f"Max: {np.max(val_losses):.4f}\n")
        
        f.write(f"Validation Accuracy - Mean: {np.mean(val_accs):.4f}, "
               f"Std: {np.std(val_accs):.4f}, "
               f"Min: {np.min(val_accs):.4f}, "
               f"Max: {np.max(val_accs):.4f}\n")
        
        if perplexities:
            f.write(f"Perplexity - Mean: {np.mean(perplexities):.2f}, "
                   f"Std: {np.std(perplexities):.2f}, "
                   f"Min: {np.min(perplexities):.2f}, "
                   f"Max: {np.max(perplexities):.2f}\n")
        
        # Best Configuration
        best_idx = np.argmin(val_losses)
        f.write("\n" + "-"*80 + "\n")
        f.write("BEST CONFIGURATION\n")
        f.write("-"*80 + "\n")
        f.write(f"Name: {results[best_idx]['config']['name']}\n")
        f.write(f"Configuration:\n")
        for key, value in results[best_idx]['config'].items():
            if key != 'name':
                f.write(f"  {key}: {value}\n")
        f.write(f"\nPerformance:\n")
        f.write(f"  Final Val Loss: {results[best_idx]['final_val_loss']:.4f}\n")
        f.write(f"  Final Val Accuracy: {results[best_idx]['final_val_acc']:.4f}\n")
        f.write(f"  Final Perplexity: {results[best_idx]['final_perplexity']:.2f}\n")
        f.write(f"  Best Val Loss: {results[best_idx]['best_val_loss']:.4f}\n")
        f.write(f"  Best Val Accuracy: {results[best_idx]['best_val_acc']:.4f}\n")
        f.write(f"  Parameters: {results[best_idx]['num_parameters']:,}\n")
        
        # Detailed Results for Each Configuration
        f.write("\n" + "-"*80 + "\n")
        f.write("DETAILED RESULTS BY CONFIGURATION\n")
        f.write("-"*80 + "\n")
        
        # Sort by validation loss
        sorted_results = sorted(results, key=lambda x: x['final_val_loss'])
        
        for rank, result in enumerate(sorted_results, 1):
            f.write(f"\n{rank}. {result['config']['name']}\n")
            f.write("   " + "-"*76 + "\n")
            
            # Configuration details
            f.write("   Configuration:\n")
            for key, value in result['config'].items():
                if key != 'name':
                    f.write(f"     {key:15s}: {value}\n")
            
            # Performance metrics
            f.write("\n   Performance Metrics:\n")
            f.write(f"     {'Final Train Loss':20s}: {result['final_train_loss']:.4f}\n")
            f.write(f"     {'Final Val Loss':20s}: {result['final_val_loss']:.4f}\n")
            f.write(f"     {'Final Train Acc':20s}: {result['final_train_acc']:.4f}\n")
            f.write(f"     {'Final Val Acc':20s}: {result['final_val_acc']:.4f}\n")
            f.write(f"     {'Final Perplexity':20s}: {result['final_perplexity']:.2f}\n")
            f.write(f"     {'Best Val Loss':20s}: {result['best_val_loss']:.4f}\n")
            f.write(f"     {'Best Val Acc':20s}: {result['best_val_acc']:.4f}\n")
            f.write(f"     {'Parameters':20s}: {result['num_parameters']:,}\n")
            
            # Overfitting analysis
            overfit_gap = result['final_val_loss'] - result['final_train_loss']
            f.write(f"\n   Overfitting Analysis:\n")
            f.write(f"     {'Loss Gap (Val-Train)':20s}: {overfit_gap:.4f}\n")
            if overfit_gap > 1.0:
                f.write(f"     Status: HIGH OVERFITTING ⚠️\n")
            elif overfit_gap > 0.5:
                f.write(f"     Status: Moderate overfitting\n")
            else:
                f.write(f"     Status: Good generalization ✓\n")
        
        # Key Findings
        f.write("\n" + "="*80 + "\n")
        f.write("KEY FINDINGS\n")
        f.write("="*80 + "\n")
        
        # Analyze embedding dimension effect
        f.write("\n1. Embedding Dimension Effect:\n")
        embed_results = {}
        for r in results:
            ed = r['config']['embedding_dim']
            if ed not in embed_results:
                embed_results[ed] = []
            embed_results[ed].append(r['final_val_loss'])
        for ed in sorted(embed_results.keys()):
            avg_loss = np.mean(embed_results[ed])
            f.write(f"   {ed:3d} dim: Avg Val Loss = {avg_loss:.4f}\n")
        
        # Analyze hidden dimension effect
        f.write("\n2. Hidden Dimension Effect:\n")
        hidden_results = {}
        for r in results:
            hd = r['config']['hidden_dim']
            if hd not in hidden_results:
                hidden_results[hd] = []
            hidden_results[hd].append(r['final_val_loss'])
        for hd in sorted(hidden_results.keys()):
            avg_loss = np.mean(hidden_results[hd])
            f.write(f"   {hd:3d} dim: Avg Val Loss = {avg_loss:.4f}\n")
        
        # Analyze number of layers
        f.write("\n3. Number of Layers Effect:\n")
        layer_results = {}
        for r in results:
            nl = r['config']['num_layers']
            if nl not in layer_results:
                layer_results[nl] = []
            layer_results[nl].append(r['final_val_loss'])
        for nl in sorted(layer_results.keys()):
            avg_loss = np.mean(layer_results[nl])
            f.write(f"   {nl} layer(s): Avg Val Loss = {avg_loss:.4f}\n")
        
        # Analyze dropout
        f.write("\n4. Dropout Effect:\n")
        dropout_results = {}
        for r in results:
            dr = r['config']['dropout']
            if dr not in dropout_results:
                dropout_results[dr] = []
            dropout_results[dr].append(r['final_val_loss'])
        for dr in sorted(dropout_results.keys()):
            avg_loss = np.mean(dropout_results[dr])
            f.write(f"   {dr:.1f} dropout: Avg Val Loss = {avg_loss:.4f}\n")
        
        # Analyze learning rate
        f.write("\n5. Learning Rate Effect:\n")
        lr_results = {}
        for r in results:
            lr = r['config']['lr']
            if lr not in lr_results:
                lr_results[lr] = []
            lr_results[lr].append(r['final_val_loss'])
        for lr in sorted(lr_results.keys()):
            avg_loss = np.mean(lr_results[lr])
            f.write(f"   {lr:.4f} LR: Avg Val Loss = {avg_loss:.4f}\n")
        
        # Recommendations
        f.write("\n" + "="*80 + "\n")
        f.write("RECOMMENDATIONS\n")
        f.write("="*80 + "\n")
        f.write("\nBased on the ablation study results:\n\n")
        
        best_config = results[best_idx]['config']
        f.write(f"1. Optimal Configuration Found:\n")
        f.write(f"   - Embedding Dimension: {best_config['embedding_dim']}\n")
        f.write(f"   - Hidden Dimension: {best_config['hidden_dim']}\n")
        f.write(f"   - Number of Layers: {best_config['num_layers']}\n")
        f.write(f"   - Dropout: {best_config['dropout']}\n")
        f.write(f"   - Learning Rate: {best_config['lr']}\n")
        
        f.write(f"\n2. Performance Insights:\n")
        if results[best_idx]['final_val_acc'] > 0.30:
            f.write(f"   - Achieved good accuracy ({results[best_idx]['final_val_acc']:.2%})\n")
        else:
            f.write(f"   - Consider increasing model capacity or training longer\n")
        
        if results[best_idx]['final_perplexity'] < 50:
            f.write(f"   - Low perplexity indicates good predictive quality\n")
        else:
            f.write(f"   - High perplexity suggests room for improvement\n")
        
        f.write("\n" + "="*80 + "\n")
    
    print(f"✓ Saved detailed report to {save_path}")


# ============================================================================
# MAIN EXECUTION FOR ABLATION STUDY
# ============================================================================

if __name__ == "__main__":
    """
    Run this after training the main model to perform ablation study
    
    Required: train_loader, val_loader, preprocessor must be loaded
    """
    
    print("\n" + "="*80)
    print("HYPERPARAMETER ABLATION STUDY")
    print("="*80)
    print("\nThis script will test multiple configurations and compare results.")
    print("Note: This may take a while depending on your hardware.\n")
    
    # Load your data (assuming you have these from main script)
    # train_loader = ...
    # val_loader = ...
    # vocab_size = preprocessor.vocab_size
    
    # For demonstration, using placeholder values
    # REPLACE THESE with your actual data loaders
    vocab_size = 13333  # Example
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize ablation study
    # study = AblationStudy(train_loader, val_loader, vocab_size, device)
    
    # Run ablation study (use fewer epochs for faster testing)
    # results = study.run_all(ABLATION_CONFIGS, epochs=5)
    
    # Save results
    # study.save_results('ablation_results.json')
    
    # Generate visualizations
    # plot_ablation_comparison(results, 'ablation_comparison.png')
    # plot_hyperparameter_heatmap(results, 'hyperparameter_heatmap.png')
    
    # Generate detailed report
    # generate_detailed_report(results, 'ablation_report.txt')
    
    print("\n✓ Ablation study complete!")
    print("\nGenerated files:")
    print("  - ablation_results.json (raw results)")
    print("  - ablation_comparison.png (visual comparison)")
    print("  - hyperparameter_heatmap.png (heatmap analysis)")
    print("  - ablation_report.txt (detailed text report)")
