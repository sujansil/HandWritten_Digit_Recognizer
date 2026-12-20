from dataset import *

X = load_images("data/train-images-idx3-ubyte.gz", limit=100)
Y = load_labels("data/train-labels-idx1-ubyte.gz", limit=100)

print(len(X))
print(len(X[0]))
print(len(Y))
print(Y[0])

print("Actual label:", Y[0])
display_image(X[0])