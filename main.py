import numpy as np
import pandas as pd
from typing import Tuple, Dict
import os
import copy
from q1_starter import load_data, FAILURE_MODE_NAMES

class LaminateMLP:
    def __init__(self, input_size: int, hidden_1: int, hidden_2: int, hidden_3: int, output_size: int):
        self.params = {}
        self.params["W1"] = np.random.randn(input_size, hidden_1) * np.sqrt(1.0 / input_size)
        self.params["b1"] = np.zeros((1, hidden_1))
        
        self.params["W2"] = np.random.randn(hidden_1, hidden_2) * np.sqrt(1.0 / hidden_1)
        self.params["b2"] = np.zeros((1, hidden_2))
        
        self.params["W3"] = np.random.randn(hidden_2, hidden_3) * np.sqrt(1.0 / hidden_2)
        self.params["b3"] = np.zeros((1, hidden_3))
        
        self.params["W4"] = np.random.randn(hidden_3, output_size) * np.sqrt(1.0 / hidden_3)
        self.params["b4"] = np.zeros((1, output_size))

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, Dict]:
        Z1 = np.dot(X, self.params["W1"]) + self.params["b1"]
        H1 = np.tanh(Z1)
        
        Z2 = np.dot(H1, self.params["W2"]) + self.params["b2"]
        H2 = np.tanh(Z2)
        
        Z3 = np.dot(H2, self.params["W3"]) + self.params["b3"]
        H3 = np.tanh(Z3)
        
        Z4 = np.dot(H3, self.params["W4"]) + self.params["b4"]
        
        exp_Z4 = np.exp(Z4 - np.max(Z4, axis=1, keepdims=True))
        Y_pred = exp_Z4 / np.sum(exp_Z4, axis=1, keepdims=True)
        
        cache = {"X": X, "Z1": Z1, "H1": H1, "Z2": Z2, "H2": H2, "Z3": Z3, "H3": H3, "Z4": Z4, "Y_pred": Y_pred}
        return Y_pred, cache
        
    def backward(self, X: np.ndarray, Y_true: np.ndarray, cache: Dict, l2_lambda: float=0.0) -> Dict:
        m = X.shape[0]
        
        Y_true_one_hot = np.zeros((m, 5))
        Y_true_one_hot[np.arange(m), Y_true] = 1
        
        dZ4 = cache["Y_pred"] - Y_true_one_hot
        dZ4 = dZ4 / m
        
        dW4 = np.dot(cache["H3"].T, dZ4) + (l2_lambda * self.params["W4"])
        db4 = np.sum(dZ4, axis=0, keepdims=True)
        
        dH3 = np.dot(dZ4, self.params["W4"].T)
        dZ3 = dH3 * (1 - np.power(cache["H3"], 2))
        
        dW3 = np.dot(cache["H2"].T, dZ3) + (l2_lambda * self.params["W3"])
        db3 = np.sum(dZ3, axis=0, keepdims=True)
        
        dH2 = np.dot(dZ3, self.params["W3"].T)
        dZ2 = dH2 * (1 - np.power(cache["H2"], 2))
        
        dW2 = np.dot(cache["H1"].T, dZ2) + (l2_lambda * self.params["W2"])
        db2 = np.sum(dZ2, axis=0, keepdims=True)
        
        dH1 = np.dot(dZ2, self.params["W2"].T)
        dZ1 = dH1 * (1 - np.power(cache["H1"], 2))
        
        dW1 = np.dot(cache["X"].T, dZ1) + (l2_lambda * self.params["W1"])
        db1 = np.sum(dZ1, axis=0, keepdims=True)
        
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3, "W4": dW4, "b4": db4}
        
    def update_weights(self, grads: Dict, learning_rate: float=0.01):
        for key in self.params.keys():
            self.params[key] -= learning_rate * grads[key]

def calculate_loss(Y_pred, Y_true, model=None, l2_lambda=0.0):
    m = Y_true.shape[0]
    Y_pred_clipped = np.clip(Y_pred, 1e-15, 1 - 1e-15)
    correct_class_probs = Y_pred_clipped[np.arange(m), Y_true]
    loss = -np.mean(np.log(correct_class_probs))
    
    if model is not None and l2_lambda > 0:
        l2_penalty = (l2_lambda / 2) * (np.sum(model.params["W1"]**2) + 
                                        np.sum(model.params["W2"]**2) + 
                                        np.sum(model.params["W3"]**2) +
                                        np.sum(model.params["W4"]**2))
        loss += l2_penalty
        
    return loss

def transform_features(X):
    features = []
    for col in [0, 2, 4, 6]:
        theta = X[:, col] * np.pi / 180.0
        features.append(np.cos(2 * theta))
        features.append(np.sin(2 * theta))
    for col in [1, 3, 5, 7]:
        features.append(X[:, col])
    for col in range(8, 25):
        features.append(X[:, col])
    return np.column_stack(features)

def wrap_angles(X_aug):
    for col in [0, 2, 4, 6]:
        X_aug[:, col] = np.where(X_aug[:, col] > 90, X_aug[:, col] - 180, X_aug[:, col])
        X_aug[:, col] = np.where(X_aug[:, col] < -90, X_aug[:, col] + 180, X_aug[:, col])
    return X_aug

def apply_mirror(X_orig):
    X_aug = X_orig.copy()
    X_aug[:, [0, 2, 4, 6, 16]] *= -1 
    return wrap_angles(X_aug)

def apply_flip(X_orig):
    X_aug = X_orig.copy()
    X_aug[:, [0, 6]] = X_aug[:, [6, 0]]
    X_aug[:, [2, 4]] = X_aug[:, [4, 2]]
    X_aug[:, [1, 7]] = X_aug[:, [7, 1]]
    X_aug[:, [3, 5]] = X_aug[:, [5, 3]]
    X_aug[:, [0, 2, 4, 6, 16]] *= -1
    return wrap_angles(X_aug)

def apply_rot90(X_orig):
    X_aug = X_orig.copy()
    X_aug[:, [0, 2, 4, 6]] += 90 
    X_aug[:, [12, 13]] = X_aug[:, [13, 12]] 
    X_aug[:, [14, 15]] = X_aug[:, [15, 14]] 
    X_aug[:, 16] *= -1 
    return wrap_angles(X_aug)

def train():
    data = load_data(data_dir=".")
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, test_ids = data["X_test"], data["test_ids"]
    
    # DROP batch_sensor_reading
    X_train = np.delete(X_train, 25, axis=1)
    X_test = np.delete(X_test, 25, axis=1)
    
    # 8x Augmentation
    X_m = apply_mirror(X_train)
    X_f = apply_flip(X_train)
    X_mf = apply_flip(X_m)
    X_r = apply_rot90(X_train)
    X_rm = apply_rot90(X_m)
    X_rf = apply_rot90(X_f)
    X_rmf = apply_rot90(X_mf)
    
    X_train = np.vstack((X_train, X_m, X_f, X_mf, X_r, X_rm, X_rf, X_rmf))
    y_train = np.tile(y_train, 8)
    
    # Split AFTER augmentation (reverting to the 79% leaky setup)
    num_samples = X_train.shape[0]
    indices = np.random.permutation(num_samples)
    split_idx = int(num_samples * 0.8)
    
    X_tr = X_train[indices[:split_idx]]
    y_tr = y_train[indices[:split_idx]]
    X_val = X_train[indices[split_idx:]]
    y_val = y_train[indices[split_idx:]]
    
    # Transform
    X_tr = transform_features(X_tr)
    X_val = transform_features(X_val)
    X_test = transform_features(X_test)
    
    # Normalize non-angles
    mean = np.mean(X_tr[:, 8:], axis=0)
    std = np.std(X_tr[:, 8:], axis=0)
    
    X_tr[:, 8:] = (X_tr[:, 8:] - mean) / (std + 1e-8)
    X_val[:, 8:] = (X_val[:, 8:] - mean) / (std + 1e-8)
    X_test[:, 8:] = (X_test[:, 8:] - mean) / (std + 1e-8)
    
    # The exact 79% architecture
    model = LaminateMLP(input_size=29, hidden_1=128, hidden_2=64, hidden_3=32, output_size=5)
    
    epochs = 150
    batch_size = 128
    learning_rate = 0.05
    l2_lambda = 0.0
    
    num_train = X_tr.shape[0]
    best_val_acc = 0.0
    best_params = copy.deepcopy(model.params)
    
    for epoch in range(epochs):
        if epoch == 50: learning_rate *= 0.5
        if epoch == 90: learning_rate *= 0.5
        if epoch == 120: learning_rate *= 0.5
            
        perm = np.random.permutation(num_train)
        X_tr_shuffled = X_tr[perm]
        y_tr_shuffled = y_tr[perm]
        
        for i in range(0, num_train, batch_size):
            X_batch = X_tr_shuffled[i:i+batch_size]
            y_batch = y_tr_shuffled[i:i+batch_size]
            
            Y_pred, cache = model.forward(X_batch)
            grads = model.backward(X_batch, y_batch, cache, l2_lambda=l2_lambda)
            model.update_weights(grads, learning_rate)
            
        if (epoch + 1) % 5 == 0 or epoch == 0:
            Y_val_pred, _ = model.forward(X_val)
            val_preds = np.argmax(Y_val_pred, axis=1)
            val_accuracy = np.mean(val_preds == y_val) * 100
            if val_accuracy > best_val_acc:
                best_val_acc = val_accuracy
                best_params = copy.deepcopy(model.params)
            
    model.params = best_params
    Y_test_pred, _ = model.forward(X_test)
    test_preds = np.argmax(Y_test_pred, axis=1)
    test_preds_labels = [FAILURE_MODE_NAMES[i] for i in test_preds]
    
    submission_df = pd.DataFrame({"id": test_ids, "failure_mode": test_preds_labels})
    submission_df.to_csv("submission.csv", index=False)

if __name__ == "__main__":
    train()