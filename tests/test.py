from linear_regression import *

X = [1, 2, 3, 4, 5]
Y = [3.2, 4.8, 7.3, 8.9, 11.1]

learning_rate = [0.05, 0.0833333, 0.084, 0.085]
epochs = 500


for i, lr in enumerate(learning_rate, start=1) :
    w, b = 1, 2

    try :
        w, b, loss_history, loss = train(X, Y, w, b, lr, epochs)
        print(f"Experiment {i}. {w} , {b}, {loss}")
    except OverflowError :
        print(f" Experiment {i}: Overflow at LR {lr}")
