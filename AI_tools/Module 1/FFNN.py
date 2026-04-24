import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
# ------------------------
# Reproducibility
# ------------------------
np.random.seed(42)

df = pd.read_csv("wine_dataset.csv")

X = df.drop(columns=["class"]).values
y = df["class"].values
# Standardize features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Encode labels (0,1,2) → one-hot
le = LabelEncoder()
y_encoded = le.fit_transform(y).reshape(-1,1)
encoder = OneHotEncoder(sparse_output=False)  # 
y_onehot = encoder.fit_transform(y_encoded)

def relu(z):
    return np.maximum(0, z)

def relu_derivative(a):
    return (a > 0).astype(float)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)
def softmax(x):
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / np.sum(e_x, axis=1, keepdims=True)

def train_ffnn(X, y, lr=0.002, epochs=3000, clip_value=5.0):
    n_samples, n_features = X.shape
    n_classes = y.shape[1]
    hidden_sizes = [20, 10, 8, 8, 3]

    # He initialization
    weights, biases = [], []
    prev_size = n_features
    for h in hidden_sizes:
        W = np.random.randn(prev_size, h) * np.sqrt(2.0 / prev_size)
        b = np.zeros((1, h))
        weights.append(W)
        biases.append(b)
        prev_size = h

    W_out = np.random.randn(prev_size, n_classes) * np.sqrt(2.0 / prev_size)
    b_out = np.zeros((1, n_classes))

    # Keep copies of initial weights for analysis
    init_hidden_w = [W.copy() for W in weights]
    init_out_w = W_out.copy()

    losses, accuracies, grad_mags = [], [], [[] for _ in hidden_sizes]

    for epoch in range(epochs):
        # Forward pass
        activations = [X]
        for W, b in zip(weights, biases):
            Z = activations[-1] @ W + b
            A = relu(Z)
            activations.append(A)

        Z_out = activations[-1] @ W_out + b_out
        probs = softmax(Z_out)

        # Cross-entropy loss
        loss = -np.mean(np.sum(y * np.log(probs + 1e-15), axis=1))
        losses.append(loss)

        # Accuracy
        pred_classes = np.argmax(probs, axis=1)
        true_classes = np.argmax(y, axis=1)
        acc = np.mean(pred_classes == true_classes)
        accuracies.append(acc)

        # Backpropagation
        dZ = (probs - y) / n_samples
        dW_out = activations[-1].T @ dZ
        db_out = np.sum(dZ, axis=0, keepdims=True)
        dA = dZ @ W_out.T

        dweights, dbiases = [], []

        for i in reversed(range(len(weights))):
            dZ_layer = dA * relu_derivative(activations[i+1])
            dZ_layer = np.clip(dZ_layer, -clip_value, clip_value)
            dW = activations[i].T @ dZ_layer
            db = np.sum(dZ_layer, axis=0, keepdims=True)
            dweights.insert(0, dW)
            dbiases.insert(0, db)
            grad_mags[i].append(np.mean(np.abs(dZ_layer)))
            dA = dZ_layer @ weights[i].T

        # Update weights
        for i in range(len(weights)):
            weights[i] -= lr * dweights[i]
            biases[i] -= lr * dbiases[i]
        W_out -= lr * dW_out
        b_out -= lr * db_out

        # Print progress
        if (epoch+1) % 500 == 0 or epoch == epochs-1:
            print(f"Epoch {epoch+1:5d} | Loss: {loss:.4f} | Accuracy: {acc*100:.2f}%")

    final_probs = probs
    final_hidden_w = [W.copy() for W in weights]
    final_out_w = W_out.copy()
    predicted_classes = pred_classes

    return grad_mags, losses, accuracies, final_probs, \
           init_hidden_w, init_out_w, final_hidden_w, final_out_w, \
           hidden_sizes, predicted_classes

grad_mags, losses, accuracies, final_probs, \
init_hidden_w, init_out_w, final_hidden_w, final_out_w, \
hidden_sizes, predicted_classes = train_ffnn(X, y_onehot, lr=0.002, epochs=3000)
