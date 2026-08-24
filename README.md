# Numpy-LSTM
A custom Long Short-Term Memory (LSTM) network built 100% from scratch in pure NumPy—featuring manual Backpropagation Through Time (BPTT) across 4 memory gates, dual cell/hidden state persistence, gradient clipping, temperature/top-k autoregressive text generation, and complete JSON weight serialization.

# 🌌 NyxAI (v0.3) - Gated Recurrent LSTM from Scratch

A Long Short-Term Memory (LSTM) recurrent network and interactive inference engine built **100% from scratch in pure NumPy**. This project contains zero framework dependencies—all hidden gate activations, cell memory tracking, and Backpropagation Through Time (BPTT) derivative calculations across time steps are implemented manually with matrix calculus.

---

## 🌟 Key Features

* **Zero Framework Dependencies:** Engineered exclusively using standard Python libraries and NumPy.
* **Full LSTM Gate Operations:** Explicit forward and backward tracking for Forget, Input, Candidate Cell, and Output gates.
* **Dual Memory Persistence:** Tracks both short-term hidden states ($h_t$) and long-term cell states ($c_t$) across sequence evaluation windows.
* **Manual BPTT Engine:** Unrolls time steps backwards to compute analytical gradients for 14 individual gate weights and bias matrices.
* **Gradient Clipping:** Built-in gradient protection ($\pm 5.0$) applied across all gate weights and biases to prevent exploding gradients.
* **Advanced Text Sampling:** Autoregressive engine supporting Temperature-scaled logit transformation and Top-K candidate sampling.
* **JSON Model Checkpointing:** Complete serialization of gate weights, bias vectors, architectural configuration, and vocabulary mappings.

---

## 🏗️ Model Architecture (`Nyx_v03`)

```text
               Input Vector (X_t) & Previous Hidden State (h_{t-1})
                                       │
      ┌────────────────────────────────┼────────────────────────────────┐
      │                                ▼                                │
      │   ┌──────────────┐    ┌─────────────────┐    ┌──────────────┐   │
      │   │ Forget Gate  │    │   Input Gate    │    │ Output Gate  │   │
      │   │   f_t (σ)    │    │ i_t (σ) * C~(t) │    │   o_t (σ)    │   │
      │   └──────┬───────┘    └────────┬────────┘    └──────┬───────┘   │
      │          │                     │                    │           │
      │          ▼                     ▼                    │           │
c_{t-1} ──────► (x) ─────────────────► (+) ─────────────────┼───► c_t   │
(Cell)           │                      │                   │    (Cell) │
                 └──────────────────────┼───────────────────┘           │
                                        ▼                               │
                                     tanh(c_t)                          │
                                        │                               │
                                        ▼                               │
                                       (x) ─────────────────────► h_t   │
                                    (Output)                     (Hidden)│
      └─────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
                           Output Logits (h_t · Wy + by) ──► Softmax ──► Target Prediction
