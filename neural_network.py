from classification import *
from linalg import *
from model_io import *

import random
import math


def relu(z) :
    relu_z = []
    for i in z :
        relu_z.append(max(0, i))
    return relu_z

def forward(x, W1, b1, W2, b2) :
    z1 = vector_add(matvec(W1, x), b1)
    h = relu(z1)
    z2 = vector_add(matvec(W2, h), b2)
    probs = softmax(z2)

    return z1, h, z2, probs

def relu_grad(z):
    result = []
    for i in z :
        if i > 0 :
            result.append(1)
        else :
            result.append(0)
    return result

def backward(x, label, W1, b1, W2, b2) :
    z1, h, z2, probs = forward(x, W1, b1, W2, b2)

    delta2 = probs.copy()
    delta2[label] -= 1

    dW2 = outer(delta2, h)
    db2 = delta2

    dh = matvec(transpose(W2), delta2)
    delta1 = hadamard(dh, relu_grad(z1))

    dW1 = outer(delta1, x)
    db1 = delta1

    return dW1, db1, dW2, db2

def initialize_parameters(input_size, hidden_size, output_size, seed=None):
    rng = random.Random(seed)

    std1 = math.sqrt(2 / input_size)
    std2 = math.sqrt(1 / hidden_size)

    W1 = []
    for i in range(hidden_size):
        row = []
        for j in range(input_size):
            row.append(rng.gauss(0, std1))
        W1.append(row)

    b1 = [0] * hidden_size

    W2 = []
    for i in range(output_size):
        row = []
        for j in range(hidden_size):
            row.append(rng.gauss(0, std2))
        W2.append(row)

    b2 = [0] * output_size

    return W1, b1, W2, b2

def batch_gradients(X, Y, W1, b1, W2, b2) :
    n = len(X)

    dW1_sum = matrix_scale(W1, 0)
    db1_sum = vector_scale(b1, 0)

    dW2_sum = matrix_scale(W2, 0)
    db2_sum = vector_scale(b2, 0)

    for i in range(n):
        dW1, db1, dW2, db2 = backward(X[i], Y[i], W1, b1, W2, b2)
        dW1_sum = matrix_add(dW1_sum, dW1)
        db1_sum = vector_add(db1_sum, db1)
        dW2_sum = matrix_add(dW2_sum, dW2)
        db2_sum = vector_add(db2_sum, db2)

    avg_dW1 = matrix_scale(dW1_sum, 1/n)
    avg_db1 = vector_scale(db1_sum, 1/n)
    avg_dW2 = matrix_scale(dW2_sum, 1/n)
    avg_db2 = vector_scale(db2_sum, 1/n)

    return avg_dW1, avg_db1, avg_dW2, avg_db2

def evaluate(X, Y, W1, b1, W2, b2):
    n = len(X)
    predictions = []
    total_loss = 0
    for i in range(n) :
        z1, h, z2, probs = forward(X[i], W1, b1, W2, b2)
        predictions.append(probs)
        total_loss += cross_entropy(probs, Y[i])
    loss = total_loss/n
    acc = accuracy(predictions, Y)

    return loss, acc 

def train(X, Y, W1, b1, W2, b2, learning_rate, epochs) :
    loss_history = []
    accuracy_history = []
    for i in range(epochs):
        avg_dW1, avg_db1, avg_dW2, avg_db2 = batch_gradients(X, Y, W1, b1, W2, b2)
        W1 , b1 = update_parameters(W1, b1, avg_dW1, avg_db1, learning_rate)
        W2, b2 = update_parameters(W2, b2, avg_dW2, avg_db2, learning_rate)

        loss , acc = evaluate(X, Y, W1, b1, W2, b2)
        loss_history.append(loss)
        accuracy_history.append(acc)

    return W1, b1, W2, b2, loss_history, accuracy_history

def make_batches(X, Y, batch_size, rng):
    indices = list(range(len(X)))
    rng.shuffle(indices)

    batches = []

    for start in range(0, len(X), batch_size):
        selected = indices[start:start + batch_size]

        X_batch = [X[i] for i in selected]
        Y_batch = [Y[i] for i in selected]

        batches.append((X_batch, Y_batch))

    return batches


def train_minibatches(X, Y, W1, b1, W2, b2,X_val, Y_val, learning_rate, epochs, batch_size, seed=42) :
    loss_history = []
    acc_history = []
    val_loss_history =[]
    val_acc_history = []
    rng = random.Random(seed)
    best_val_loss = float("inf")
    for i in range(epochs):
        batches = make_batches(X, Y, batch_size, rng)

        for X_batch , Y_batch in batches :
            avg_dW1, avg_db1, avg_dW2, avg_db2 = batch_gradients(X_batch, Y_batch, W1, b1, W2, b2)
            W1, b1 = update_parameters(W1, b1, avg_dW1, avg_db1, learning_rate)
            W2, b2 = update_parameters(W2, b2, avg_dW2, avg_db2, learning_rate)

        loss, acc = evaluate(X, Y, W1, b1, W2, b2)
        loss_history.append(loss)
        acc_history.append(acc)

        val_loss, val_acc = evaluate(X_val, Y_val, W1, b1, W2, b2)
        val_loss_history.append(val_loss)
        val_acc_history.append(val_acc)

        if val_loss< best_val_loss :
            best_val_loss = val_loss
            save_model("model_full_best.json", W1, b1, W2, b2)

        print(
            f"Epoch {i+1}/{epochs} | "
            f"Train loss: {loss:.4f} | Train acc: {acc:.2%} | "
            f"Val loss: {val_loss:.4f} | Val acc: {val_acc:.2%}",
            flush=True
        )

    return W1 ,b1, W2, b2, loss_history, acc_history, val_loss_history, val_acc_history

