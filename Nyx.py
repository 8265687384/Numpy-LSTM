import json
import numpy as np
from pathlib import Path

class NyxInferenceEngine:
    def __init__(self, model_json_path):
        # 1. Load exported JSON model checkpoint
        with open(model_json_path, 'r', encoding='utf-8') as f:
            checkpoint = json.load(f)
            
        self.word2idx = checkpoint['word2idx']
        self.idx2word = {int(k): v for k, v in checkpoint['idx2word'].items()}
        self.vocab_size = checkpoint['vocab_size']
        self.embed_dim = checkpoint['embed_dim']
        self.hidden_dim = checkpoint['hidden_dim']
        
        # 2. Restore Weight Matrices from JSON for all LSTM Gates
        weights = checkpoint['weights']
        self.embed_W = np.array(weights['embed_W'], dtype=np.float32)
        
        # Input Gate (i)
        self.W_xi = np.array(weights['Wxi'], dtype=np.float32)
        self.W_hi = np.array(weights['Whi'], dtype=np.float32)
        self.b_i  = np.array(weights['bias_i'],  dtype=np.float32)
        
        # Forget Gate (f)
        self.W_xf = np.array(weights['Wxf'], dtype=np.float32)
        self.W_hf = np.array(weights['Whf'], dtype=np.float32)
        self.b_f  = np.array(weights['bias_f'],  dtype=np.float32)
        
        # Candidate Cell State Gate (c)
        self.W_xc = np.array(weights['Wxc'], dtype=np.float32)
        self.W_hc = np.array(weights['Whc'], dtype=np.float32)
        self.b_c  = np.array(weights['bias_c'],  dtype=np.float32)
        
        # Output Gate (o)
        self.W_xo = np.array(weights['Wxo'], dtype=np.float32)
        self.W_ho = np.array(weights['Who'], dtype=np.float32)
        self.b_o  = np.array(weights['bias_o'],  dtype=np.float32)
        
        # Output Projection Layer
        self.Wy = np.array(weights['Wy'], dtype=np.float32)
        self.by = np.array(weights.get('bias_y', np.zeros((1, self.vocab_size))), dtype=np.float32)

    def sigmoid(self, x):
        """Numerically stable Sigmoid activation for gate control"""
        return 1.0 / (1.0 + np.exp(-np.clip(x, -15.0, 15.0)))

    def softmax(self, logits):
        exp_z = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=-1, keepdims=True)

    def forward_step(self, token_id, h_prev, c_prev):
        """Single forward step across time handling all 4 standard gates"""
        # A. Lookup embedding vector
        x_emb = self.embed_W[token_id:token_id+1] # Shape: (1, embed_dim)
        
        # B. Compute Gates: Input, Forget, Candidate Cell, Output
        i_gate = self.sigmoid(np.dot(x_emb, self.W_xi) + np.dot(h_prev, self.W_hi) + self.b_i)
        f_gate = self.sigmoid(np.dot(x_emb, self.W_xf) + np.dot(h_prev, self.W_hf) + self.b_f)
        c_tilde = np.tanh(np.dot(x_emb, self.W_xc) + np.dot(h_prev, self.W_hc) + self.b_c)
        o_gate = self.sigmoid(np.dot(x_emb, self.W_xo) + np.dot(h_prev, self.W_ho) + self.b_o)
        
        # C. Update Cell Memory (c_t) and Hidden State (h_t)
        c_next = f_gate * c_prev + i_gate * c_tilde
        h_next = o_gate * np.tanh(c_next)
        
        # D. Vocabulary Probabilities: Softmax(h_t * Wy + by)
        logits = np.dot(h_next, self.Wy) + self.by
        probs = self.softmax(logits)
        
        return probs, h_next, c_next

    def generate(self, seed_text, max_gen_len=12, temperature=0.7, top_k=3):
        """Autoregressively generate text word-by-word starting from seed_text"""
        tokens = seed_text.lower().strip().split()
        
        # Filter tokens against model vocabulary
        valid_token_ids = [self.word2idx[w] for w in tokens if w in self.word2idx]
        
        if not valid_token_ids:
            return "Error: None of the words in your prompt exist in Nyx's vocabulary!"
            
        # Initialize memory states (h_0 and c_0) to zeros
        h = np.zeros((1, self.hidden_dim), dtype=np.float32)
        c = np.zeros((1, self.hidden_dim), dtype=np.float32)
        last_token_id = valid_token_ids[0]
        
        # Warm up short-term (h) and long-term (c) memory with user prompt
        for tid in valid_token_ids:
            probs, h, c = self.forward_step(tid, h, c)
            last_token_id = tid
            
        generated_words = [w for w in tokens if w in self.word2idx]
        
        # Autoregressive generation loop
        for _ in range(max_gen_len):
            probs, h, c = self.forward_step(last_token_id, h, c)
            probs = probs.squeeze()
            
            # Temperature & Top-K Sampling
            if temperature > 0:
                logits = np.log(probs + 1e-9) / temperature
                exp_logits = np.exp(logits - np.max(logits))
                probs = exp_logits / np.sum(exp_logits)
                
                # Sample from top_k most likely words
                top_indices = np.argsort(probs)[-top_k:]
                top_probs = probs[top_indices]
                top_probs = top_probs / np.sum(top_probs)
                next_token_id = np.random.choice(top_indices, p=top_probs)
            else:
                next_token_id = np.argmax(probs)
                
            next_word = self.idx2word[next_token_id]
            generated_words.append(next_word)
            last_token_id = next_token_id
            
        return " ".join(generated_words)


def main():
    output_dir = Path(r'C:\Users\radit\rednull-env\projects\NyxAI\datasets')
    json_path = output_dir / "Nyx_v03_weights.json"
    print("=" * 60)
    print("        🌌 Nyx v0.3 - Gated Recurrent AI Interface 🌌       ")
    print("=" * 60)
    
    try:
        engine = NyxInferenceEngine(json_path)
        print(f"[System] Successfully loaded Nyx v0.3 gated weights from '{json_path}'!")
        print(f"[System] Vocabulary Size: {engine.vocab_size} words | Hidden Dim: {engine.hidden_dim}")
        print("-" * 60)
    except FileNotFoundError:
        print(f"[Error] Could not find '{json_path}'. Please run train.py first to export weights!")
        return

    print("Type your seed prompt to test Nyx 0.3 (or type 'exit' or 'quit' to stop).\n")
    
    while True:
        user_prompt = input("You > ").strip()
        if user_prompt.lower() in ['exit', 'quit']:
            print("Goodbye! Nyx 0.3 is shutting down...")
            break
            
        if not user_prompt:
            continue
            
        response = engine.generate(user_prompt, max_gen_len=10, temperature=0.7)
        print(f"Nyx > {response}\n")


if __name__ == "__main__":
    main()