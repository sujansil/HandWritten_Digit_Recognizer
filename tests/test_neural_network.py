from neural_network import *
X = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
]

Y = [0, 1, 1, 0]

W1, b1, W2, b2 = initialize_parameters(2, 8, 2, seed=42)

learning_rate = 0.1
epochs = 1000

W1, b1, W2, b2, loss_history, accuracy_history = train(
    X, Y, W1, b1, W2, b2, learning_rate, epochs
)

print("Final loss:", loss_history[-1])
print("Final accuracy:", accuracy_history[-1])

for x in X:
    _, _, _, probs = forward(x, W1, b1, W2, b2)
    print(x, probs, "Predicted:", probs.index(max(probs)))