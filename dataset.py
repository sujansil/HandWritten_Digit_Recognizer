import gzip

def load_labels(path, limit=None):
    with gzip.open(path, "rb") as f:
        magic = int.from_bytes(f.read(4), "big")
        n = int.from_bytes(f.read(4), "big")

        if magic != 2049:
            raise ValueError("Invalid MNIST label file")

        if limit is not None:
            n = min(n, limit)

        labels = list(f.read(n))

        if len(labels) != n:
            raise ValueError("Incomplete label data")

    return labels

def load_images(path, limit=None):
    with gzip.open(path, "rb") as f:
        magic = int.from_bytes(f.read(4), "big")
        n = int.from_bytes(f.read(4), "big")
        rows = int.from_bytes(f.read(4), "big")
        cols = int.from_bytes(f.read(4), "big")

        if magic != 2051:
            raise ValueError("Invalid MNIST label file")

        if limit is not None :
            n = min(n, limit)

        images = []
        image_size = rows * cols

        for i in range(n):
            pixels = f.read(image_size)

            if len(pixels) != image_size:
                raise ValueError("Incomplete image data")

            image = [pixel/255 for pixel in pixels]
            images.append(image)

    return images

def display_image(image, rows=28, cols=28):
    for i in range(rows):
        for j in range(cols):
            pixel = image[i * cols + j]
            print("██" if pixel > 0.5 else "  ", end="")
        print()