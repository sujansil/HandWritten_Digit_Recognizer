X = [1, 2, 3, 4, 5]
Y = [3.2, 4.8, 7.3, 8.9, 11.1]

w = 1
b = 2
learning_rate = 0.2
epochs = 3000

def forward(X, w, b) :
    Y_pred = []
    for x in X :
        y = w * x + b
        Y_pred.append(y)
    return Y_pred

def mse(Y, Y_pred) :
    total_error = 0
    n = len(Y_pred)
    for i in range(n) :
        total_error = total_error + (Y_pred[i] - Y[i]) ** 2
    loss = total_error / n
    return loss

def gradients(X, Y, w, b) :
    error_w = 0
    error_b = 0
    Y_pred = forward(X, w, b)
    n = len(Y_pred)
    for i in range(n) :
        error_w = error_w + (Y_pred[i] - Y[i]) * X[i]
        error_b = error_b + (Y_pred[i] - Y[i])
    dw = (2/n) * error_w
    db = (2/n) * error_b

    return dw, db

def update(w, b, dw, db, learning_rate):
    w_new = w - learning_rate * dw
    b_new = b - learning_rate * db

    return w_new, b_new

def train(X, Y, w, b, learning_rate, epochs) :
    loss_history = []
    for i in range(epochs) :
        dw, db = gradients(X, Y, w, b)
        w, b = update(w, b, dw, db, learning_rate)
        Y_pred = forward(X, w, b)
        loss = mse(Y, Y_pred)
        loss_history.append(loss)

    return w, b, loss_history, loss

if __name__ == "__main__" :
    w, b, loss_history, loss = train(X,Y, w, b, learning_rate, epochs)
    print(w , b, loss)

