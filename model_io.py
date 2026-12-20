import json

def save_model(path, W1, b1, W2, b2):
    model = {
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2
    }

    with open(path, "w") as f:
        json.dump(model, f, indent=2)


def load_model(path):
    with open(path, "r") as f:
        model = json.load(f)

    return model["W1"], model["b1"], model["W2"], model["b2"]