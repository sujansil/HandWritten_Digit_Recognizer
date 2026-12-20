from dataset import load_images, load_labels
from neural_network import initialize_parameters, train_minibatches, evaluate
from model_io import save_model

X = load_images("data/train-images-idx3-ubyte.gz")
Y = load_labels("data/train-labels-idx1-ubyte.gz") 

X_train, Y_train = X[:1000] + X[1200:55200], Y[:1000] + Y[1200:55200]
X_val, Y_val = X[1000:1200] + X[55200:], Y[1000:1200] + Y[55200:]

W1, b1, W2, b2 = initialize_parameters(784, 32, 10, seed=42) #parameters = 785 x 32 + 33 x 10 =  25450

W1, b1, W2, b2, losses, accuracies, val_losses, val_accs = train_minibatches(
    X_train, Y_train, W1, b1, W2, b2, X_val, Y_val,
    learning_rate=0.1,
    epochs=15,
    batch_size=32,
)

for i in range(len(losses)):
    print(f"Epoch {i+1}: Loss={losses[i]:.4f}, Accuracy={accuracies[i]:.2%}")

val_loss, val_acc = evaluate(X_val, Y_val, W1, b1, W2, b2)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

print("Validation loss:", val_loss)
print("Validation accuracy:", val_acc)

save_model("model_60000_epoch=15.json", W1, b1, W2, b2)