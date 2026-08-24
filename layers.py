import numpy as np

class Embedding:
    def __init__(self, vocab_size, embed_dim):
        self.W = np.random.randn(vocab_size, embed_dim) * 0.01
        self.X = None
        self.dW = None

    def forward(self, X):
        self.X = X
        return self.W[X]

    def backward(self, dE):
        self.dW = np.zeros_like(self.W)
        np.add.at(self.dW, self.X, dE)
        return self.dW

    def step(self, lr):
        np.clip(self.dW, -5.0, 5.0, out=self.dW)
        self.W -= lr * self.dW

class Nyx:
    def __init__(self, vocab_size, embed_dim, hidden_dim=64):
        self.hidden_dim = hidden_dim
        self.learning_rate = 0.1 # Slightly smoother learning rate
        
        self.Wxf = np.random.randn(embed_dim, hidden_dim) * 0.01
        self.Wxi = np.random.randn(embed_dim, hidden_dim) * 0.01
        self.Wxc = np.random.randn(embed_dim, hidden_dim) * 0.01
        self.Wxo = np.random.randn(embed_dim, hidden_dim) * 0.01
        self.Whf = np.random.randn(hidden_dim, hidden_dim) * 0.01
        self.Whi = np.random.randn(hidden_dim, hidden_dim) * 0.01
        self.Whc = np.random.randn(hidden_dim, hidden_dim) * 0.01
        self.Who = np.random.randn(hidden_dim, hidden_dim) * 0.01
        self.bias_f = np.zeros((1, hidden_dim))
        self.bias_i = np.zeros((1, hidden_dim))
        self.bias_c = np.zeros((1, hidden_dim))
        self.bias_o = np.zeros((1, hidden_dim))
        self.bias_y = np.zeros((1, vocab_size))
        self.Wy = np.random.randn(hidden_dim, vocab_size) * 0.01
        
        self.dWxf = np.zeros_like(self.Wxf)
        self.dWxi = np.zeros_like(self.Wxi)
        self.dWxc = np.zeros_like(self.Wxc)
        self.dWxo = np.zeros_like(self.Wxo)
        self.dWhf = np.zeros_like(self.Whf)
        self.dWhi = np.zeros_like(self.Whi)
        self.dWhc = np.zeros_like(self.Whc)
        self.dWho = np.zeros_like(self.Who)
        self.dbias_f  = np.zeros_like(self.bias_f)
        self.dbias_i  = np.zeros_like(self.bias_i)
        self.dbias_c  = np.zeros_like(self.bias_c)
        self.dbias_o  = np.zeros_like(self.bias_o)
        self.dbias_y  = np.zeros_like(self.bias_y)
        self.dWy = np.zeros_like(self.Wy)

    def softmax(self, logits):
        exp_z = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=-1, keepdims=True)

    def sigmoid(self, logits):
        return 1 / (1 + np.exp(-logits))

    def sigmoid_derivative(self, x):
        return x * (1 - x)
    
    def forward(self, embedded_seq):
        self.h_states = [np.zeros((1, self.hidden_dim))]
        self.c_states = [np.zeros((1, self.hidden_dim))]
        self.z_states = []
        self.f_gates = []
        self.i_gates = []
        self.candidate_memory = []
        self.o_gates = []
        self.y_hats = []

        for t in range(len(embedded_seq)):
            Xt = embedded_seq[t:t+1]
            Forget_gate = self.sigmoid(np.dot(Xt, self.Wxf) + np.dot(self.h_states[t], self.Whf) + self.bias_f)
            Input_gate = self.sigmoid(np.dot(Xt, self.Wxi) + np.dot(self.h_states[t], self.Whi) + self.bias_i)
            zC = np.dot(Xt, self.Wxc) + np.dot(self.h_states[t], self.Whc) + self.bias_c
            Candidate_memory = np.tanh(zC)
            Output_gate = self.sigmoid(np.dot(Xt, self.Wxo) + np.dot(self.h_states[t], self.Who) + self.bias_o)
            Cell_memory = Forget_gate * self.c_states[t] + Input_gate * Candidate_memory
            Hidden_memory = Output_gate * np.tanh(Cell_memory)
            y_logits = np.dot(Hidden_memory, self.Wy) + self.bias_y
            y_probes = self.softmax(y_logits)

            self.f_gates.append(Forget_gate)
            self.i_gates.append(Input_gate)
            self.candidate_memory.append(Candidate_memory)
            self.o_gates.append(Output_gate)
            self.h_states.append(Hidden_memory)
            self.c_states.append(Cell_memory)
            self.z_states.append(y_logits)
            self.y_hats.append(y_probes)

        return self.y_hats

    def backward(self, embedded_seq, y_onehot):
        self.dWxf.fill(0)
        self.dWxi.fill(0)
        self.dWxc.fill(0)
        self.dWxo.fill(0)
        self.dWhf.fill(0)
        self.dWhi.fill(0)
        self.dWhc.fill(0)
        self.dWho.fill(0)
        self.dbias_f.fill(0)
        self.dbias_i.fill(0)
        self.dbias_c.fill(0)
        self.dbias_o.fill(0)
        self.dbias_y.fill(0)
        self.dWy.fill(0)

        dH_next = np.zeros((1, self.hidden_dim))
        dC_next = np.zeros((1, self.hidden_dim))
        d_embedded = np.zeros_like(embedded_seq)

        for t in reversed(range(len(embedded_seq))):
            Xt = embedded_seq[t:t+1]
            h_prev = self.h_states[t]
            h_curr = self.h_states[t+1]
            c_prev = self.c_states[t]
            c_curr = self.c_states[t+1]

            if np.sum(y_onehot[t]) == 0:
                dy = np.zeros_like(self.y_hats[t])
            else:
                dy = self.y_hats[t] - y_onehot[t:t+1]

            self.dWy += np.dot(h_curr.T, dy)
            self.dbias_y += np.sum(dy, axis=0, keepdims=True)
            dh = np.dot(dy, self.Wy.T) + dH_next

            #output gate
            dOutput = dh * np.tanh(c_curr)
            dzo = dOutput * self.o_gates[t] * (1 - self.o_gates[t])
            self.dWxo += np.dot(Xt.T, dzo)
            self.dWho += np.dot(h_prev.T, dzo)
            self.dbias_o += dzo

            #cell gate
            dCt = dC_next
            dCt += dh * self.o_gates[t] * (1 - np.tanh(c_curr)**2)

            #cell-forget gate
            dF = dCt * c_prev
            dzf =  dF * self.sigmoid_derivative(self.f_gates[t])
            self.dWxf += np.dot(Xt.T, dzf)
            self.dWhf += np.dot(h_prev.T, dzf)
            self.dbias_f += dzf

            #cell-input gate
            dI = dCt * self.candidate_memory[t]
            dzi = dI * self.sigmoid_derivative(self.i_gates[t])
            self.dWxi += np.dot(Xt.T, dzi)
            self.dWhi += np.dot(h_prev.T, dzi)
            self.dbias_i += dzi

            #cell-candidate memory gate
            dC = dCt * self.i_gates[t] 
            dzc = dC * (1 - self.candidate_memory[t]**2)
            self.dWxc += np.dot(Xt.T, dzc)
            self.dWhc += np.dot(h_prev.T, dzc)
            self.dbias_c += dzc

            dx = np.dot(dzf, self.Wxf.T) + np.dot(dzi, self.Wxi.T) + np.dot(dzc, self.Wxc.T) + np.dot(dzo, self.Wxo.T)
            d_embedded[t] = dx.squeeze()

            dH_next = np.dot(dzf, self.Whf.T) + np.dot(dzi, self.Whi.T) + np.dot(dzc, self.Whc.T) + np.dot(dzo, self.Who.T)
            dC_next = dCt * self.f_gates[t]

        return d_embedded

    def step(self, lr=None):
        if lr is None:
            lr = self.learning_rate

        np.clip(self.dWxf, -5.0, 5.0, out=self.dWxf)
        np.clip(self.dWxi, -5.0, 5.0, out=self.dWxi)
        np.clip(self.dWxc, -5.0, 5.0, out=self.dWxc)
        np.clip(self.dWxo, -5.0, 5.0, out=self.dWxo)
        np.clip(self.dWy, -5.0, 5.0, out=self.dWy)
        np.clip(self.dWhf, -5.0, 5.0, out=self.dWhf)
        np.clip(self.dWhi, -5.0, 5.0, out=self.dWhi)
        np.clip(self.dWhc, -5.0, 5.0, out=self.dWhc)
        np.clip(self.dWho, -5.0, 5.0, out=self.dWho)
        np.clip(self.dbias_f, -5.0, 5.0, out=self.dbias_f)
        np.clip(self.dbias_i, -5.0, 5.0, out=self.dbias_i)
        np.clip(self.dbias_c, -5.0, 5.0, out=self.dbias_c)
        np.clip(self.dbias_o, -5.0, 5.0, out=self.dbias_o)
        np.clip(self.dbias_y, -5.0, 5.0, out=self.dbias_y)

        self.Wxf -= lr * self.dWxf
        self.Wxi -= lr * self.dWxi
        self.Wxc -= lr * self.dWxc
        self.Wxo -= lr * self.dWxo
        self.Wy -= lr * self.dWy
        self.Whf -= lr* self.dWhf
        self.Whi -= lr* self.dWhi
        self.Whc -= lr* self.dWhc
        self.Who -= lr* self.dWho
        self.bias_f -= lr * self.dbias_f
        self.bias_i -= lr * self.dbias_i
        self.bias_c -= lr * self.dbias_c
        self.bias_o -= lr * self.dbias_o
        self.bias_y -= lr * self.dbias_y