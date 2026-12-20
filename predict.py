from dataset import load_images, load_labels
from model_io import load_model
from neural_network import forward
from visualize import show_image

W1, b1, W2, b2 = load_model("models.json")

X = load_images("data/train-images-idx3-ubyte.gz", limit=1200)
Y = load_labels("data/train-labels-idx1-ubyte.gz", limit=1200)

index = 1000

_, _, _, probs = forward(X[index], W1, b1, W2, b2)

predicted = probs.index(max(probs))

show_image(X[index], Y[index], predicted, max(probs))