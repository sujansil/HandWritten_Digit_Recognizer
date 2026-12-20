from dataset import load_images, load_labels
from model_io import load_model
from neural_network import evaluate

X_test = load_images("data/t10k-images-idx3-ubyte.gz")
Y_test = load_labels("data/t10k-labels-idx1-ubyte.gz")

W1, b1, W2, b2 = load_model("model_full_best.json")

loss, acc = evaluate(X_test, Y_test, W1, b1, W2, b2)

print("Test samples:", len(X_test))
print("Test loss:", loss)
print(f"Test accuracy: {acc:.2%}")