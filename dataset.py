import numpy as np # Assuming your custom tokenizer returns lists of word tokens
import re

def tokenize(text):
    # If a list of sentences is passed, join them into one string first
    if isinstance(text, list):
        text = " ".join(text)
        
    # Convert to lowercase and match ONLY word characters (letters & numbers)
    # This automatically discards punctuation like ',', '.', '!', '"', etc.
    words = re.findall(r'\b\w+\b', text.lower())
    
    return words

with open(r"C:\Users\radit\Downloads\peterpan corpus.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

encoded_corpus = tokenize(raw_text)

def make_dataset(encoded_doc, context_length=5):
    X = []
    y = []

    unique_words = sorted(list(set(word for word in encoded_doc)))
    word_to_idx = {word: i for i, word in enumerate(unique_words)}
    idx2word = {i: word for i, word in enumerate(unique_words)}
            
    for i in range(len(encoded_doc) - context_length):
        if len(encoded_doc) < context_length + 1:
            continue
        window = encoded_doc[i : i + context_length]
        target = encoded_doc[i + context_length]
        
        X.append([word_to_idx[word] for word in window])
        y.append(word_to_idx[target])

    return np.array(X, dtype=np.int64), np.array(y, dtype=np.int64), word_to_idx, idx2word
    

X, y, word_to_idx, idx2word = make_dataset(encoded_corpus, context_length=5)
vocab_size = len(word_to_idx)
y_hots = np.eye(vocab_size)[y]
print(X.shape, y.shape)