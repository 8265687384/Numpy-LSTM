from dataset import encoded_corpus, make_dataset
from pathlib import Path
import numpy as np
import layers
import json

#setup
output_dir = Path(r'C:\Users\radit\rednull-env\projects\NyxAI\datasets')
X, y, word2idx, idx2word = make_dataset(encoded_corpus)
vocab_size = len(word2idx)
y_onehot = np.eye(vocab_size)[y]

embed_dim = 64
hidden_dim = 64
lr = 0.015

embed_table = layers.Embedding(vocab_size, embed_dim)
model = layers.Nyx(vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim)

print('Train Initializing...')
epochs = 150

for epoch in range(epochs):
    total_epoch_loss = 0.0

    for i, window in enumerate(X):
        target_seq = np.zeros((len(window), vocab_size))
        target_seq[-1] = y_onehot[i]

        embedded_seq = embed_table.forward(window)
        y_hats = model.forward(embedded_seq)

        eps = 1e-9
        final_prediction = y_hats[-1]
        loss = -np.sum(y_onehot[i] * np.log(final_prediction + eps))
        total_epoch_loss += loss

        d_embedded = model.backward(embedded_seq, target_seq)
        gradient_embed = embed_table.backward(d_embedded)

        embed_table.step(lr)
        model.step(lr)

    avg_loss = total_epoch_loss / len(X)
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1:3d}/{epochs}] - Average Loss: {avg_loss:.4f}")

print('Training Complete!')
checkpoint_data = {
    "vocab_size": vocab_size,
    "embed_dim": embed_dim,
    "hidden_dim": hidden_dim,
    "word2idx": word2idx,
    "idx2word": {str(k): v for k, v in idx2word.items()}, # String keys for JSON compliance
    "weights": {
        "embed_W": embed_table.W.tolist(),
        "Wxf": model.Wxf.tolist(),
        "Wxi": model.Wxi.tolist(),
        "Wxc": model.Wxc.tolist(),
        "Wxo": model.Wxo.tolist(),
        "Whf": model.Whf.tolist(),
        "Whi": model.Whi.tolist(),
        "Whc": model.Whc.tolist(),
        "Who": model.Who.tolist(),
        "Wy": model.Wy.tolist(),
        "bias_f": model.bias_f.tolist(),
        "bias_i": model.bias_i.tolist(),
        "bias_c": model.bias_c.tolist(),
        "bias_o": model.bias_o.tolist(),
        "bias_y": model.bias_y.tolist()
    }
}

export_path = output_dir / "Nyx_v03_weights.json"
with open(export_path, "w", encoding="utf-8") as f:
    json.dump(checkpoint_data, f, indent=4)

print(f" Successfully exported Nyx v0.2 weights & vocabulary to '{export_path}'!")