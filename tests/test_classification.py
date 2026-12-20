from classification import *

X = [
    [3, 1],
    [4, 1],
    [1, 3],
    [1, 4],
    [-3, -3],
    [-4, -2]
]

Y = [0, 0, 1, 1, 2, 2]

W = [[0, 0], [0, 0], [0, 0]]
b = [0, 0, 0]

learning_rate = 0.1
epochs = 300

print("Initial evaluation:", evaluate(X, Y, W, b))

W, b, loss_history, accuracy_history = train(X, Y, W, b, learning_rate, epochs)

print("Final evaluation:", evaluate(X, Y, W, b))
print("Final weights:", W)
print("Final biases:", b)