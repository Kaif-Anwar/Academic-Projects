# ============================================================================
# INTERACTIVE GRADIO INTERFACE FOR WORD PREDICTION
# Real-time next word suggestions with hyperparameter controls
# ============================================================================

import gradio as gr
import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
import re
import numpy as np
from typing import List, Tuple

from lstm_shakespeare_complete import WordLSTM, TextPreprocessor

class WordLSTM(nn.Module):
    """LSTM model for next word prediction"""
    
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, 
                 num_layers=2, dropout=0.3):
        super(WordLSTM, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim, 
            hidden_dim, 
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        
    def forward(self, x, hidden=None):
        embedded = self.embedding(x)
        lstm_out, hidden = self.lstm(embedded, hidden)
        last_output = lstm_out[:, -1, :]
        last_output = self.dropout(last_output)
        logits = self.fc(last_output)
        return logits, hidden


# ============================================================================
# INTERFACE CLASS
# ============================================================================

class PredictionInterface:
    """Handles real-time word prediction with UI"""
    
    def __init__(self, model_path, preprocessor_path, device='cpu'):
        self.device = torch.device(device)
        
        print("Loading preprocessor...")
        with open(preprocessor_path, 'rb') as f:
            self.preprocessor = pickle.load(f)
        
        print("Loading model...")
        # Initialize with correct dimensions from your training
        self.model = WordLSTM(
            vocab_size=self.preprocessor.vocab_size,
            embedding_dim=200,  # Match your training config
            hidden_dim=256,
            num_layers=2,
            dropout=0.4
        ).to(self.device)
        
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        
        self.seq_length = 10
        
        print("✓ Model loaded successfully!")
    
    def predict_next_words(self, text: str, temperature: float = 1.0, 
                          top_k: int = 5) -> List[Tuple[str, float]]:
        """Predict next words with probabilities"""
        if not text.strip():
            return []
        
        # Tokenize
        tokens = self.preprocessor.tokenize(text)
        if not tokens:
            return []
        
        # Encode
        encoded = self.preprocessor.encode(tokens)
        
        # Prepare input
        if len(encoded) < self.seq_length:
            input_seq = [0] * (self.seq_length - len(encoded)) + encoded
        else:
            input_seq = encoded[-self.seq_length:]
        
        input_tensor = torch.tensor([input_seq], dtype=torch.long).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs, _ = self.model(input_tensor)
            logits = outputs[0] / max(temperature, 0.1)
            probs = F.softmax(logits, dim=-1)
            
            # Get top-k
            top_probs, top_indices = torch.topk(probs, min(top_k, len(probs)))
            
            predictions = []
            for prob, idx in zip(top_probs.cpu().numpy(), top_indices.cpu().numpy()):
                word = self.preprocessor.idx2word[int(idx)]
                # Skip special tokens
                if word not in ['<PAD>', '<UNK>', '<START>', '<END>']:
                    predictions.append((word, float(prob)))
        
        return predictions
    
    def generate_continuation(self, text: str, num_words: int = 20,
                            temperature: float = 0.8, top_k: int = 10) -> str:
        """Generate text continuation"""
        if not text.strip():
            return ""
        
        generated = []
        current_text = text
        
        for _ in range(num_words):
            predictions = self.predict_next_words(current_text, temperature, top_k)
            
            if not predictions:
                break
            
            # Sample from top predictions
            words = [p[0] for p in predictions]
            probs = [p[1] for p in predictions]
            
            # Normalize probabilities
            total = sum(probs)
            if total > 0:
                probs = [p / total for p in probs]
            else:
                break
            
            # Sample
            next_word = np.random.choice(words, p=probs)
            generated.append(next_word)
            current_text += " " + next_word
        
        return " ".join(generated)


# ============================================================================
# GRADIO INTERFACE FUNCTIONS
# ============================================================================

# Global interface instance
interface = None

def initialize_interface():
    """Initialize the prediction interface"""
    global interface
    try:
        interface = PredictionInterface(
            model_path='best_model.pth',
            preprocessor_path='preprocessor.pkl',
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        return "✓ Model loaded successfully! You can now use all the features."
    except Exception as e:
        return f"✗ Error loading model: {str(e)}\n\nMake sure best_model.pth and preprocessor.pkl exist!"


def predict_next_word_ui(text, temperature, top_k):
    """UI function for next word prediction"""
    if interface is None:
        return "⚠️ Please initialize the model first by clicking the 'Initialize Model' button!"
    
    if not text.strip():
        return "⚠️ Please enter some text..."
    
    try:
        predictions = interface.predict_next_words(
            text, 
            temperature=temperature, 
            top_k=int(top_k)
        )
        
        if not predictions:
            return "⚠️ No predictions available. Try typing more text."
        
        # Format output
        result = "**🎯 Top Predictions:**\n\n"
        for i, (word, prob) in enumerate(predictions, 1):
            confidence = prob * 100
            bar_length = int(confidence / 2)
            bar = "█" * bar_length + "░" * (50 - bar_length)
            result += f"**{i}. {word}** ({confidence:.1f}%)\n"
            result += f"   {bar}\n\n"
        
        return result
        
    except Exception as e:
        return f"❌ Error: {str(e)}"


def generate_text_ui(text, num_words, temperature, top_k):
    """UI function for text generation"""
    if interface is None:
        return "⚠️ Please initialize the model first!"
    
    if not text.strip():
        return "⚠️ Please enter some text..."
    
    try:
        continuation = interface.generate_continuation(
            text,
            num_words=int(num_words),
            temperature=temperature,
            top_k=int(top_k)
        )
        
        if not continuation:
            return "⚠️ Could not generate text. Try different parameters."
        
        return f"**📝 Your Input:** {text}\n\n**✨ Generated Continuation:** {continuation}"
        
    except Exception as e:
        return f"❌ Error: {str(e)}"


def analyze_coherence(generated_text):
    """Simple coherence analysis"""
    if not generated_text:
        return "No text to analyze."
    
    # Extract just the generated part
    if "Generated Continuation:" in generated_text:
        text = generated_text.split("Generated Continuation:")[-1].strip()
    else:
        text = generated_text
    
    # Basic metrics
    words = text.split()
    unique_words = len(set(words))
    total_words = len(words)
    
    diversity = unique_words / total_words if total_words > 0 else 0
    
    # Count punctuation
    punctuation_count = sum(1 for char in text if char in '.,!?;:')
    
    result = f"""
**📊 Coherence Analysis:**

- **Total words generated:** {total_words}
- **Unique words:** {unique_words}
- **Lexical diversity:** {diversity:.2%}
- **Punctuation marks:** {punctuation_count}

**✅ Quality Assessment:**
"""
    
    if diversity > 0.7:
        result += "✓ Good diversity - varied vocabulary\n"
    else:
        result += "⚠ Low diversity - may be repetitive\n"
    
    if punctuation_count > 0:
        result += "✓ Appropriate punctuation used\n"
    else:
        result += "⚠ No punctuation used\n"
    
    return result


def compare_temperatures(text):
    """Compare different temperature settings"""
    if interface is None:
        return "Model not loaded", "Model not loaded", "Model not loaded"
    
    if not text.strip():
        return "Please enter text", "Please enter text", "Please enter text"
    
    try:
        low = interface.generate_continuation(text, 15, 0.5, 5)
        med = interface.generate_continuation(text, 15, 1.0, 10)
        high = interface.generate_continuation(text, 15, 1.5, 15)
        return low, med, high
    except Exception as e:
        error_msg = str(e)
        return error_msg, error_msg, error_msg


def generate_and_analyze(text):
    """Generate text and analyze it"""
    if interface is None:
        return "Model not loaded", "Model not loaded"
    
    if not text.strip():
        return "Please enter text", "No analysis available"
    
    try:
        generated = interface.generate_continuation(text, 25, 0.9, 12)
        full_text = f"**Seed:** {text}\n\n**Generated:** {generated}"
        analysis = analyze_coherence(generated)
        return full_text, analysis
    except Exception as e:
        error_msg = str(e)
        return error_msg, error_msg


# ============================================================================
# CREATE GRADIO APP
# ============================================================================

def create_interface():
    """Create the complete Gradio interface"""
    
    # Custom CSS
    custom_css = """
    .gradio-container {
        font-family: 'Segoe UI', Arial, sans-serif;
        max-width: 1400px;
        margin: auto;
    }
    .header-text {
        text-align: center;
        color: #2c3e50;
        padding: 20px;
    }
    """
    
    with gr.Blocks(css=custom_css, title="Shakespeare Word Predictor", theme=gr.themes.Soft()) as app:
        
        gr.Markdown("""
        # 🎭 Shakespeare LSTM Word Predictor
        ### Real-time Next Word Prediction with Hyperparameter Control
        
        This interface uses a trained LSTM model to predict the next word in Shakespeare's style.
        **Model trained on full Shakespeare dataset with 22,611 vocabulary words!**
        """, elem_classes="header-text")
        
        # Initialization section
        with gr.Row():
            with gr.Column():
                init_button = gr.Button("🚀 Initialize Model", variant="primary", size="lg")
                init_status = gr.Textbox(label="Status", interactive=False, lines=2)
        
        init_button.click(fn=initialize_interface, outputs=init_status)
        
        gr.Markdown("---")
        
        # Main interface with tabs
        with gr.Tabs():
            
            # Tab 1: Next Word Prediction
            with gr.TabItem("🔮 Next Word Prediction"):
                gr.Markdown("""
                **Enter text and get top-k next word predictions with confidence scores.**
                Adjust temperature and top-k to see how it affects predictions.
                """)
                
                with gr.Row():
                    with gr.Column(scale=2):
                        input_text1 = gr.Textbox(
                            label="Input Text",
                            placeholder="Type something... (e.g., 'to be or not to')",
                            lines=3
                        )
                        
                        with gr.Row():
                            temp_slider1 = gr.Slider(
                                minimum=0.1, maximum=2.0, value=1.0, step=0.1,
                                label="Temperature (lower = more conservative)"
                            )
                            topk_slider1 = gr.Slider(
                                minimum=1, maximum=20, value=5, step=1,
                                label="Top-K Predictions"
                            )
                        
                        predict_button = gr.Button("🎯 Predict Next Word", variant="primary")
                    
                    with gr.Column(scale=2):
                        prediction_output = gr.Markdown(label="Predictions")
                
                predict_button.click(
                    fn=predict_next_word_ui,
                    inputs=[input_text1, temp_slider1, topk_slider1],
                    outputs=prediction_output
                )
                
                # Example inputs
                gr.Examples(
                    examples=[
                        ["to be or not to", 1.0, 5],
                        ["what light through yonder", 0.8, 5],
                        ["all the world's a", 1.2, 5],
                        ["friends, romans, countrymen", 0.7, 10],
                        ["shall i compare thee to", 1.0, 8]
                    ],
                    inputs=[input_text1, temp_slider1, topk_slider1]
                )
            
            # Tab 2: Text Generation
            with gr.TabItem("✨ Text Generation"):
                gr.Markdown("""
                **Generate longer text continuations.**
                Experiment with different hyperparameters to see their effects on generation quality.
                """)
                
                with gr.Row():
                    with gr.Column():
                        input_text2 = gr.Textbox(
                            label="Seed Text",
                            placeholder="Enter starting text...",
                            lines=3
                        )
                        
                        num_words_slider = gr.Slider(
                            minimum=5, maximum=50, value=20, step=5,
                            label="Number of Words to Generate"
                        )
                        
                        with gr.Row():
                            temp_slider2 = gr.Slider(
                                minimum=0.1, maximum=2.0, value=0.8, step=0.1,
                                label="Temperature"
                            )
                            topk_slider2 = gr.Slider(
                                minimum=1, maximum=30, value=10, step=1,
                                label="Top-K Sampling"
                            )
                        
                        generate_button = gr.Button("✨ Generate Text", variant="primary")
                        
                    with gr.Column():
                        generation_output = gr.Markdown(label="Generated Text")
                
                generate_button.click(
                    fn=generate_text_ui,
                    inputs=[input_text2, num_words_slider, temp_slider2, topk_slider2],
                    outputs=generation_output
                )
                
                gr.Examples(
                    examples=[
                        ["to be or not to be", 20, 0.8, 10],
                        ["the quality of mercy", 25, 1.0, 15],
                        ["now is the winter of our", 30, 0.7, 8],
                        ["cowards die many times before", 20, 0.9, 12]
                    ],
                    inputs=[input_text2, num_words_slider, temp_slider2, topk_slider2]
                )
            
            # Tab 3: Hyperparameter Analysis
            with gr.TabItem("🔬 Hyperparameter Analysis"):
                gr.Markdown("""
                **Compare how different hyperparameters affect the output.**
                Generate text with multiple configurations side-by-side.
                """)
                
                with gr.Row():
                    with gr.Column():
                        input_text3 = gr.Textbox(
                            label="Seed Text",
                            placeholder="Enter text to analyze...",
                            lines=2
                        )
                        
                        analyze_button = gr.Button("🔬 Analyze Configurations", variant="primary")
                    
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### 🥶 Low Temperature (0.5) - Conservative")
                        output_low = gr.Textbox(label="Output", lines=4, interactive=False)
                    
                    with gr.Column():
                        gr.Markdown("### 🌡️ Medium Temperature (1.0) - Balanced")
                        output_med = gr.Textbox(label="Output", lines=4, interactive=False)
                    
                    with gr.Column():
                        gr.Markdown("### 🔥 High Temperature (1.5) - Creative")
                        output_high = gr.Textbox(label="Output", lines=4, interactive=False)
                
                analyze_button.click(
                    fn=compare_temperatures,
                    inputs=input_text3,
                    outputs=[output_low, output_med, output_high]
                )
            
            # Tab 4: Coherence Analysis
            with gr.TabItem("📊 Coherence Analysis"):
                gr.Markdown("""
                **Analyze the quality and coherence of generated text.**
                """)
                
                with gr.Row():
                    with gr.Column():
                        seed_text = gr.Textbox(
                            label="Seed Text",
                            placeholder="Enter seed text...",
                            lines=2
                        )
                        gen_text_analyze = gr.Textbox(
                            label="Generated Text",
                            placeholder="Generated text will appear here...",
                            lines=5,
                            interactive=False
                        )
                        
                        gen_for_analysis = gr.Button("📊 Generate & Analyze", variant="primary")
                    
                    with gr.Column():
                        coherence_result = gr.Markdown(label="Analysis Results")
                
                gen_for_analysis.click(
                    fn=generate_and_analyze,
                    inputs=seed_text,
                    outputs=[gen_text_analyze, coherence_result]
                )
        
        # Footer
        gr.Markdown("""
        ---
        ### 📝 Tips for Best Results:
        - **Temperature**: Lower values (0.5-0.8) produce more predictable text; higher values (1.2-1.8) are more creative
        - **Top-K**: Lower values focus on most likely words; higher values allow more variety
        - **Seed Text**: Longer seed text (5+ words) generally produces better results
        
        ### ⚙️ Hyperparameter Effects:
        - **Low Temperature + Low Top-K**: Safe, repetitive predictions
        - **High Temperature + High Top-K**: Creative but potentially incoherent
        - **Balanced (temp=0.8-1.0, top_k=8-12)**: Good balance of creativity and coherence
        
        ---
        **Model Stats:** 11.3M parameters | 22,611 vocabulary | Trained on full Shakespeare corpus
        """)
    
    return app


# ============================================================================
# LAUNCH
# ============================================================================

if __name__ == "__main__":
    app = create_interface()
    app.launch(
        share=True,  # Creates public link
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True
    )
    
    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║                                                           ║
    ║     🎭 Shakespeare LSTM Word Predictor Interface 🎭      ║
    ║                                                           ║
    ║  The interface is now running!                           ║
    ║  Open the URL shown above in your browser.               ║
    ║                                                           ║
    ╚═══════════════════════════════════════════════════════════╝
    """)