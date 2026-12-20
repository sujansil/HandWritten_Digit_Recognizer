import math

def softmax(Z) :
    m = max(Z)
    total = 0
    updated_z = []
    for z in Z :
        z = z - m
        updated_z.append(z)
        total = total + math.exp(z)
    probs = []
    for z in updated_z :
        p = math.exp(z) / total 
        probs.append(p)

    return probs

def cross_entropy(probs, label) :
    p_correct = probs[label]
    loss = (-1) * math.log(p_correct)
    return loss

def accuracy(predictions, labels) :
    correct = 0
    n = len (predictions)
    for i in range(n):
        probs = predictions[i]
        predicted_class = probs.index(max(probs))

        if predicted_class == labels[i] :
            correct = correct + 1
    return (correct/n)


def forward_logits(x, W, b) :
    z = []
    l_w = len(W)
    l_x = len(x)
    for i in range(l_w) :
        s = 0
        for j in range(l_x) :
            s = s +  W[i][j] * x[j]
        s = s + b[i]
        z.append(s)
    return z


def sample_gradients(x, probs, label) :
    db = probs.copy()
    db[label] = db[label] - 1

    dW = []
    l_db = len(db)
    l_x = len(x)
    for i in range(l_db) :
        row = []
        for j in range(l_x):
            row.append(db[i] * x[j])
        dW.append(row)

    return dW, db

def batch_gradients(X, Y, W, b):
    n = len(X)

    dW_sum = [[0 for _ in row] for row in W]
    db_sum = [0 for _ in b]

    for i in range(n):
        z = forward_logits(X[i], W, b)
        probs = softmax(z)
        dW, db = sample_gradients(X[i], probs, Y[i])

        for j in range(len(W)):
            for k in range(len(W[j])):
                dW_sum[j][k] += dW[j][k]

            db_sum[j] += db[j]

    for j in range(len(W)):
        for k in range(len(W[j])):
            dW_sum[j][k] /= n

        db_sum[j] /= n

    return dW_sum, db_sum


def update_parameters(W, b, dW, db, learning_rate) :
    r = len(W);
    W_new = []
    for i in range(r) :
        c = len(W[i]);
        r_new = []
        for j in range(c) :
            new = W[i][j] - learning_rate * dW[i][j]
            r_new.append(new)
        W_new.append(r_new)

    l = len(b)
    b_new = []
    for i in range(l):
        new = b[i] - learning_rate* db[i]
        b_new.append(new)

    return W_new, b_new

def evaluate(X, Y, W, b):
    predictions = []
    total_loss = 0

    for i in range(len(X)) :
        z = forward_logits(X[i], W, b)
        probs = softmax(z)

        predictions.append(probs)
        total_loss += cross_entropy(probs, Y[i])

    loss = total_loss/len(X)
    acc = accuracy(predictions, Y)

    return loss, acc

def train(X, Y, W, b, learning_rate, epochs):
    loss_history = []
    accuracy_history = []
    for i in range(epochs):
        dW, db = batch_gradients(X, Y, W, b)
        W, b = update_parameters(W, b, dW, db, learning_rate)
        loss, acc = evaluate(X, Y, W, b)
        loss_history.append(loss)
        accuracy_history.append(acc)

    return W, b, loss_history, accuracy_history

