from dataset import load_images, load_labels
from model_io import load_model
from neural_network import evaluate

X = load_images("data/train-images-idx3-ubyte.gz", limit=1200)
Y = load_labels("data/train-labels-idx1-ubyte.gz", limit=1200)

W1, b1, W2, b2 = load_model("model_best.json")

loss, acc = evaluate(X[1000:1200], Y[1000:1200], W1, b1, W2, b2)

print("Best checkpoint validation loss:", loss)
print("Best checkpoint validation accuracy:", acc)