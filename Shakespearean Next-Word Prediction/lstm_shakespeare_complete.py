# ============================================================================
# LSTM Word-Level Next Word Prediction - Shakespeare Dataset
# Memory-Efficient Implementation with Complete Assignment Requirements
# ============================================================================

import os
import re
import json
import math
import pickle
from pathlib import Path
from collections import Counter
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
# import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt

import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from tqdm.auto import tqdm

# Set style for better plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ============================================================================
# PART 1: MEMORY-EFFICIENT DATA LOADING
# ============================================================================

class MemoryEfficientDataLoader:
    """
    Loads Shakespeare dataset in chunks to avoid memory issues
    """
    
    def __init__(self, csv_path: str, chunk_size: int = 10000):
        self.csv_path = csv_path
        self.chunk_size = chunk_size
        
    def load_in_chunks(self, max_chars: int = None):
        """
        Load CSV in chunks and extract text progressively
        """
        print(f"Loading dataset from: {self.csv_path}")
        print(f"Using chunk size: {self.chunk_size} rows")
        
        text_parts = []
        total_rows = 0
        total_chars = 0
        
        try:
            # Read CSV in chunks
            for chunk_idx, chunk in enumerate(pd.read_csv(
                self.csv_path, 
                chunksize=self.chunk_size,
                usecols=['PlayerLine'],  # Only load necessary column
                dtype={'PlayerLine': str}
            )):
                # Extract non-null lines
                lines = chunk['PlayerLine'].dropna().astype(str).tolist()
                chunk_text = ' '.join(lines)
                text_parts.append(chunk_text)
                
                total_rows += len(chunk)
                total_chars += len(chunk_text)
                
                print(f"  Chunk {chunk_idx + 1}: {len(chunk)} rows, "
                      f"{len(chunk_text):,} chars (Total: {total_chars:,} chars)")
                
                # Stop if we've reached the character limit
                if max_chars and total_chars >= max_chars:
                    print(f"Reached character limit ({max_chars:,}), stopping...")
                    break
                    
        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("Make sure you have the Shakespeare_data.csv file!")
            return ""
        
        full_text = ' '.join(text_parts)
        print(f"\n✓ Successfully loaded {total_rows:,} rows, {len(full_text):,} characters")
        
        return full_text
    
    def load_subset(self, num_plays: int = 5):
        """
        Load only a subset of plays for faster experimentation
        """
        print(f"Loading subset of {num_plays} plays...")
        
        try:
            df = pd.read_csv(self.csv_path, usecols=['Play', 'PlayerLine'])
            
            # Get unique plays
            unique_plays = df['Play'].unique()
            selected_plays = unique_plays[:num_plays]
            
            print(f"Selected plays: {selected_plays}")
            
            # Filter by selected plays
            subset_df = df[df['Play'].isin(selected_plays)]
            
            # Extract text
            lines = subset_df['PlayerLine'].dropna().astype(str).tolist()
            text = ' '.join(lines)
            
            print(f"✓ Loaded {len(subset_df):,} lines, {len(text):,} characters")
            
            return text
            
        except Exception as e:
            print(f"Error: {e}")
            return ""


# ============================================================================
# PART 2: TEXT PREPROCESSING
# ============================================================================

class TextPreprocessor:
    """
    Tokenizes and prepares text for LSTM training
    """
    
    def __init__(self, min_word_freq: int = 2):
        self.min_word_freq = min_word_freq
        self.vocab = None
        self.word2idx = None
        self.idx2word = None
        self.vocab_size = 0
        
    def tokenize(self, text: str) -> List[str]:
        """
        Word-level tokenization
        """
        # Convert to lowercase for consistency
        text = text.lower()
        
        # Extract words and punctuation
        tokens = re.findall(r'\b\w+\b|[.,!?;:]', text)
        
        return tokens
    
    def build_vocab(self, tokens: List[str]):
        """
        Build vocabulary from tokens
        """
        print("Building vocabulary...")
        
        # Count word frequencies
        word_counts = Counter(tokens)
        
        # Filter by minimum frequency
        filtered_words = {word: count for word, count in word_counts.items() 
                         if count >= self.min_word_freq}
        
        print(f"Total unique tokens: {len(word_counts)}")
        print(f"After filtering (freq >= {self.min_word_freq}): {len(filtered_words)}")
        
        # Sort by frequency
        vocab_words = sorted(filtered_words.keys(), 
                           key=lambda x: (-filtered_words[x], x))
        
        # Create vocabulary (add special tokens)
        self.vocab = ['<PAD>', '<UNK>', '<START>', '<END>'] + vocab_words
        self.word2idx = {word: idx for idx, word in enumerate(self.vocab)}
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}
        self.vocab_size = len(self.vocab)
        
        print(f"Final vocabulary size: {self.vocab_size}")
        print(f"Top 10 words: {self.vocab[4:14]}")
        
        return self.vocab
    
    def encode(self, tokens: List[str]) -> List[int]:
        """
        Convert tokens to indices
        """
        return [self.word2idx.get(token, self.word2idx['<UNK>']) 
                for token in tokens]
    
    def decode(self, indices: List[int]) -> List[str]:
        """
        Convert indices back to tokens
        """
        return [self.idx2word.get(idx, '<UNK>') for idx in indices]


# ============================================================================
# PART 3: DATASET CLASS
# ============================================================================

class NextWordDataset(Dataset):
    """
    Dataset for next word prediction with sliding window
    """
    
    def __init__(self, encoded_tokens: List[int], seq_length: int):
        self.seq_length = seq_length
        self.data = encoded_tokens
        
        # Create examples with sliding window
        self.examples = []
        for i in range(len(self.data) - seq_length):
            input_seq = self.data[i:i + seq_length]
            target = self.data[i + seq_length]
            self.examples.append((input_seq, target))
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        input_seq, target = self.examples[idx]
        return (torch.tensor(input_seq, dtype=torch.long),
                torch.tensor(target, dtype=torch.long))


# ============================================================================
# PART 4: LSTM MODEL
# ============================================================================

class WordLSTM(nn.Module):
    """
    LSTM model for next word prediction
    """
    
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, 
                 num_layers=2, dropout=0.3):
        super(WordLSTM, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # LSTM layers
        self.lstm = nn.LSTM(
            embedding_dim, 
            hidden_dim, 
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, vocab_size)
        
    def forward(self, x, hidden=None):
        # x: [batch_size, seq_length]
        
        # Embedding
        embedded = self.embedding(x)  # [batch_size, seq_length, embedding_dim]
        
        # LSTM
        lstm_out, hidden = self.lstm(embedded, hidden)  # [batch_size, seq_length, hidden_dim]
        
        # Take the last output
        last_output = lstm_out[:, -1, :]  # [batch_size, hidden_dim]
        
        # Dropout
        last_output = self.dropout(last_output)
        
        # Fully connected
        logits = self.fc(last_output)  # [batch_size, vocab_size]
        
        return logits, hidden
    
    def init_hidden(self, batch_size):
        """
        Initialize hidden state
        """
        weight = next(self.parameters())
        return (weight.new_zeros(self.num_layers, batch_size, self.hidden_dim),
                weight.new_zeros(self.num_layers, batch_size, self.hidden_dim))


# ============================================================================
# PART 5: TRAINING & EVALUATION
# ============================================================================

class Trainer:
    """
    Handles model training and evaluation
    """
    
    def __init__(self, model, train_loader, val_loader, device):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.val_perplexities = []
        
    def train_epoch(self, optimizer, criterion):
        """
        Train for one epoch
        """
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for inputs, targets in tqdm(self.train_loader, desc="Training", leave=False):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs, _ = self.model(inputs)
            loss = criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == targets).sum().item()
            total += targets.size(0)
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def evaluate(self, criterion):
        """
        Evaluate on validation set
        """
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in tqdm(self.val_loader, desc="Validating", leave=False):
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                outputs, _ = self.model(inputs)
                loss = criterion(outputs, targets)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == targets).sum().item()
                total += targets.size(0)
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = correct / total
        perplexity = math.exp(avg_loss) if avg_loss < 100 else float('inf')
        
        return avg_loss, accuracy, perplexity
    
    def train(self, epochs, learning_rate=0.001, weight_decay: float = 0.0,
              early_stopping_patience: int = 3):
        """
        Full training loop with weight decay and early stopping
        """
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        # Use a slightly more aggressive scheduler (short patience)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=1
        )

        print(f"\nStarting training for {epochs} epochs...")
        print("=" * 70)

        best_val_loss = float('inf')
        epochs_without_improve = 0

        for epoch in range(1, epochs + 1):
            # Train
            train_loss, train_acc = self.train_epoch(optimizer, criterion)

            # Validate
            val_loss, val_acc, val_perp = self.evaluate(criterion)

            # Update learning rate
            scheduler.step(val_loss)

            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            self.val_perplexities.append(val_perp)

            # Print progress
            print(f"Epoch {epoch:2d}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
                  f"Val Perp: {val_perp:.2f}")

            # Save best model and reset patience counter
            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                epochs_without_improve = 0
                torch.save(self.model.state_dict(), 'best_model.pth')
                print(f"  → Saved best model (val_loss: {val_loss:.4f})")
            else:
                epochs_without_improve += 1

            # Early stopping
            if epochs_without_improve >= early_stopping_patience:
                print(f"Early stopping triggered (no improvement for {early_stopping_patience} epochs)")
                break

        print("=" * 70)
        print("Training completed!")

        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies,
            'val_perplexities': self.val_perplexities
        }


# ============================================================================
# PART 6: TEXT GENERATION
# ============================================================================

class TextGenerator:
    """
    Generates text using trained LSTM model
    """
    
    def __init__(self, model, preprocessor, device, seq_length):
        self.model = model
        self.preprocessor = preprocessor
        self.device = device
        self.seq_length = seq_length
        
    def predict_next_word(self, text, temperature=1.0, top_k=5):
        """
        Predict next word given input text
        Returns top-k predictions with probabilities
        """
        self.model.eval()
        
        # Tokenize and encode
        tokens = self.preprocessor.tokenize(text)
        encoded = self.preprocessor.encode(tokens)
        
        # Prepare input (take last seq_length tokens)
        if len(encoded) < self.seq_length:
            # Pad if too short
            input_seq = [0] * (self.seq_length - len(encoded)) + encoded
        else:
            # Take last seq_length tokens
            input_seq = encoded[-self.seq_length:]
        
        # Convert to tensor
        input_tensor = torch.tensor([input_seq], dtype=torch.long).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs, _ = self.model(input_tensor)

            # Apply temperature
            logits = outputs[0] / temperature

            # Get probabilities
            probs = F.softmax(logits, dim=-1)

            # Get top-k predictions
            top_probs, top_indices = torch.topk(probs, top_k)

            # Convert to list
            predictions = []
            for prob, idx in zip(top_probs.cpu().numpy(), top_indices.cpu().numpy()):
                word = self.preprocessor.idx2word[int(idx)]
                predictions.append((word, float(prob)))
        
        return predictions
    
    def generate_text(self, seed_text, num_words=20, temperature=0.8, top_k=10, top_p: float = None):
        """
        Generate continuation of text
        """
        self.model.eval()
        
        generated_words = []
        current_text = seed_text
        
        for _ in range(num_words):
            # If nucleus sampling (top_p) requested, compute probabilities directly
            if top_p is not None:
                # Tokenize & encode for direct logits
                tokens = self.preprocessor.tokenize(current_text)
                encoded = self.preprocessor.encode(tokens)
                if len(encoded) < self.seq_length:
                    input_seq = [0] * (self.seq_length - len(encoded)) + encoded
                else:
                    input_seq = encoded[-self.seq_length:]

                input_tensor = torch.tensor([input_seq], dtype=torch.long).to(self.device)
                with torch.no_grad():
                    outputs, _ = self.model(input_tensor)
                    logits = outputs[0] / temperature
                    probs = F.softmax(logits, dim=-1).cpu().numpy()

                # Nucleus (top-p) selection
                sorted_indices = np.argsort(-probs)
                sorted_probs = probs[sorted_indices]
                cum_probs = np.cumsum(sorted_probs)
                cutoff = np.searchsorted(cum_probs, top_p) + 1
                candidate_indices = sorted_indices[:cutoff]
                candidate_probs = probs[candidate_indices]
                candidate_probs = candidate_probs / candidate_probs.sum()
                chosen = np.random.choice(candidate_indices, p=candidate_probs)
                next_word = self.preprocessor.idx2word[int(chosen)]
            else:
                # Get predictions (top-k)
                predictions = self.predict_next_word(current_text, temperature, top_k)
                # Sample from top-k
                words = [pred[0] for pred in predictions]
                probs = [pred[1] for pred in predictions]
                probs = np.array(probs) / sum(probs)  # Normalize
                # Sample next word
                next_word = np.random.choice(words, p=probs)
            generated_words.append(next_word)
            
            # Update current text
            current_text += " " + next_word
        
        return " ".join(generated_words)


# ============================================================================
# PART 7: VISUALIZATION
# ============================================================================

def plot_training_curves(history, save_path='training_curves.png'):
    """
    Plot training and validation curves
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs = range(1, len(history['train_losses']) + 1)
    
    # Loss curves
    axes[0, 0].plot(epochs, history['train_losses'], 'b-', label='Training Loss', linewidth=2)
    axes[0, 0].plot(epochs, history['val_losses'], 'r-', label='Validation Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy curves
    axes[0, 1].plot(epochs, history['train_accuracies'], 'b-', label='Training Accuracy', linewidth=2)
    axes[0, 1].plot(epochs, history['val_accuracies'], 'r-', label='Validation Accuracy', linewidth=2)
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Accuracy', fontsize=12)
    axes[0, 1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Perplexity
    axes[1, 0].plot(epochs, history['val_perplexities'], 'g-', linewidth=2)
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('Perplexity', fontsize=12)
    axes[1, 0].set_title('Validation Perplexity', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Loss comparison
    axes[1, 1].plot(epochs, np.array(history['val_losses']) - np.array(history['train_losses']), 
                   'purple', linewidth=2)
    axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('Val Loss - Train Loss', fontsize=12)
    axes[1, 1].set_title('Overfitting Monitor', fontsize=14, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved training curves to {save_path}")
    plt.show()


def plot_ablation_results(ablation_results, save_path='ablation_study.png'):
    """
    Plot hyperparameter ablation study results
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    configs = [r['config'] for r in ablation_results]
    val_losses = [r['val_loss'] for r in ablation_results]
    val_accs = [r['val_accuracy'] for r in ablation_results]
    val_perps = [r['val_perplexity'] for r in ablation_results]
    
    labels = [f"Config {i+1}" for i in range(len(configs))]
    
    # Validation Loss
    axes[0].bar(labels, val_losses, color='steelblue', alpha=0.7)
    axes[0].set_ylabel('Validation Loss', fontsize=12)
    axes[0].set_title('Validation Loss by Configuration', fontsize=14, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Validation Accuracy
    axes[1].bar(labels, val_accs, color='forestgreen', alpha=0.7)
    axes[1].set_ylabel('Validation Accuracy', fontsize=12)
    axes[1].set_title('Validation Accuracy by Configuration', fontsize=14, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    
    # Validation Perplexity
    axes[2].bar(labels, val_perps, color='coral', alpha=0.7)
    axes[2].set_ylabel('Validation Perplexity', fontsize=12)
    axes[2].set_title('Validation Perplexity by Configuration', fontsize=14, fontweight='bold')
    axes[2].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved ablation study plot to {save_path}")
    plt.show()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    
    print("=" * 70)
    print("LSTM WORD-LEVEL NEXT WORD PREDICTION - SHAKESPEARE DATASET")
    print("=" * 70)
    
    # Configuration
    CSV_PATH = 'Shakespeare_data.csv'  # Path to your dataset
    USE_SUBSET = False  # Use full dataset for best results
    NUM_PLAYS = None    # Not used when USE_SUBSET=False
    SEQ_LENGTH = 10
    BATCH_SIZE = 32                # reduce batch size for RAM
    EMBEDDING_DIM = 200            # larger embeddings
    HIDDEN_DIM = 256               # larger hidden size
    NUM_LAYERS = 2                 # deeper LSTM
    DROPOUT = 0.4                  # increase dropout to reduce overfitting
    EPOCHS = 15
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-5            # L2 regularization
    EARLY_STOPPING_PATIENCE = 3    # stop if no improvement for N epochs
    
    # Step 1: Load Data
    print("\n[STEP 1] Loading Dataset...")
    loader = MemoryEfficientDataLoader(CSV_PATH)
    
    if USE_SUBSET:
        text = loader.load_subset(num_plays=NUM_PLAYS)
    else:
        text = loader.load_in_chunks(max_chars=5_000_000)  # Limit to 5M chars
    
    if not text:
        print("Error: Failed to load dataset!")
        exit(1)
    
    # Step 2: Preprocess
    print("\n[STEP 2] Preprocessing Text...")
    preprocessor = TextPreprocessor(min_word_freq=1)  # include all words in vocab
    tokens = preprocessor.tokenize(text)
    print(f"Total tokens: {len(tokens):,}")
    
    vocab = preprocessor.build_vocab(tokens)
    encoded_tokens = preprocessor.encode(tokens)
    
    # Step 3: Create Datasets
    print("\n[STEP 3] Creating Datasets...")
    split_idx = int(0.9 * len(encoded_tokens))
    
    train_tokens = encoded_tokens[:split_idx]
    val_tokens = encoded_tokens[split_idx:]
    
    train_dataset = NextWordDataset(train_tokens, SEQ_LENGTH)
    val_dataset = NextWordDataset(val_tokens, SEQ_LENGTH)
    
    print(f"Training examples: {len(train_dataset):,}")
    print(f"Validation examples: {len(val_dataset):,}")
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, 
                             shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, 
                           shuffle=False, num_workers=0)
    
    # Step 4: Initialize Model
    print("\n[STEP 4] Initializing Model...")
    model = WordLSTM(
        vocab_size=preprocessor.vocab_size,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Step 5: Train
    print("\n[STEP 5] Training Model...")
    trainer = Trainer(model, train_loader, val_loader, device)
    history = trainer.train(
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        early_stopping_patience=EARLY_STOPPING_PATIENCE
    )
    
    # Step 6: Visualize
    print("\n[STEP 6] Creating Visualizations...")
    plot_training_curves(history)
    
    # Step 7: Test Generation
    print("\n[STEP 7] Testing Text Generation...")
    generator = TextGenerator(model, preprocessor, device, SEQ_LENGTH)
    
    test_seeds = [
        "to be or not to",
        "what light through yonder",
        "all the world's a",
        "friends, romans, countrymen"
    ]
    
    print("\nSample Generations:")
    print("-" * 70)
    for seed in test_seeds:
        continuation = generator.generate_text(seed, num_words=15, temperature=0.8)
        print(f"Seed: {seed}")
        print(f"Generated: {continuation}")
        print()
    
    # Step 8: Save Model and Preprocessor
    print("\n[STEP 8] Saving Model and Preprocessor...")
    torch.save(model.state_dict(), 'final_model.pth')
    with open('preprocessor.pkl', 'wb') as f:
        pickle.dump(preprocessor, f)
    
    print("\n" + "=" * 70)
    print("✓ Training Complete! All files saved.")
    print("=" * 70)