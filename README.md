# AI from Scratch

A handwritten digit recogniser built from the mathematics of machine learning, using plain Python. The project starts with linear regression, develops a multiclass classifier and a small linear algebra module, and finally trains a fully connected neural network on MNIST.

The aim was to learn what happens inside a model rather than begin with a framework that handles the mathematics for me. The result is a model that can load its trained parameters, recognise handwritten digits and display its output probabilities through a local web interface.

| Final model | Result |
| --- | ---: |
| Official MNIST test accuracy | **96.78%** |
| Test loss (mean cross-entropy) | 0.103595 |
| Training examples | 55,000 |
| Validation examples | 5,000 |
| Official test examples | 10,000 |
| Trainable parameters | 25,450 |
| Selected checkpoint | Epoch 11 of 15 |
| ML frameworks / pretrained models | None |

> These are the results of the reported local experiment. The test accuracy measures performance on the MNIST benchmark, not on every possible handwriting style.

## Read the book

[**AI from Scratch: From a Straight Line to a Neural Network** (PDF)](AI_from_Scratch.pdf)

The accompanying book is a standalone introduction to the mathematics and implementation behind this project. It covers regression, loss functions, gradient descent, generalisation, classification, softmax, cross-entropy, matrix operations, neural networks, backpropagation, gradient checking, mini-batches and the MNIST experiment. It includes worked examples, Python reference code and practice questions.

It is designed to be read by someone who knows basic Python, calculus and matrix algebra but has not studied machine learning before. It is not just a project report, and its reference snippets are intended for learning rather than as a claim that they are identical to every file in this repository.

## What the project implements

- Linear regression using manually derived mean squared error gradients.
- Multiclass classification with numerically stable softmax and cross-entropy.
- A small custom linear algebra module for matrix and vector operations.
- A dense neural network with a ReLU hidden layer.
- Backpropagation implemented explicitly using the chain rule.
- Numerical gradient checks on a small network.
- Random initialisation, seed-controlled shuffling and mini-batch gradient descent.
- Training, validation and test evaluation with best-checkpoint selection.
- MNIST image and label loading directly from gzip-compressed IDX files.
- JSON-based storage of trained parameters for inference without retraining.
- A Tkinter drawing tool and a local HTML, CSS and JavaScript web interface backed by the same Python model.

All learning computations use Python lists and standard-library functionality. There is no NumPy, PyTorch, TensorFlow, Keras, external ML API or pretrained model. The browser and desktop interfaces are separate from the learning algorithm.

## Model architecture

~~~text
28 x 28 grayscale image
           |
           v
  Flatten to 784 features
           |
           v
  Dense layer: 784 -> 32
        + ReLU
           |
           v
   Dense layer: 32 -> 10
           |
           v
        Softmax
           |
           v
  10 class probabilities
           |
           v
   Largest probability -> predicted digit
~~~

For a single image, the model computes:

~~~text
z1 = W1 x + b1
h  = ReLU(z1)
z2 = W2 h + b2
p  = softmax(z2)
~~~

The hidden layer is nonlinear, which allows the model to learn decision boundaries that a single linear classifier cannot represent. The predicted class is the index of the largest output probability.

| Parameter | Shape | Count |
| --- | ---: | ---: |
| W1 | 32 × 784 | 25,088 |
| b1 | 32 | 32 |
| W2 | 10 × 32 | 320 |
| b2 | 10 | 10 |
| **Total** | | **25,450** |

During training, cross-entropy measures the disagreement with the actual label. Backpropagation calculates the derivatives for both layers. Mini-batch gradient descent averages the per-example gradients and updates the weights and biases.

The output derivative simplifies to the predicted probability vector minus a one-hot vector representing the true class. The remaining gradients follow from the chain rule through the output affine layer, hidden ReLU activation and input affine layer.

## Project structure

The following is the expected layout for the implementation developed during this project. A dataset and a trained checkpoint must be available locally before running the corresponding scripts.

~~~text
AI/
├── linear_regression.py       # First model: regression and gradient descent
├── classification.py         # Logits, softmax, cross-entropy, accuracy
├── linalg.py                 # Matrix and vector operations
├── neural_network.py         # Forward pass, backpropagation and training
├── dataset.py                # MNIST IDX/gzip readers
├── model_io.py               # Save and load trained parameters
├── train_mnist.py            # Training experiment
├── evaluate_model.py         # Checkpoint validation
├── test_mnist.py             # Official MNIST test evaluation
├── draw_digit.py             # Optional Tkinter drawing application
├── web_demo.py               # Local Python HTTP server
├── web_demo.html             # Drawing canvas and prediction display
├── model_full_best.json      # Selected trained checkpoint (if distributed)
├── data/                     # Downloaded MNIST files
├── tests/
│   ├── __init__.py
│   ├── test.py                # Regression experiments
│   ├── test_classification.py
│   ├── test_neural_network.py
│   └── test_dataset.py
├── AI_from_Scratch.pdf       # Public learning book
└── README.md
~~~

## Getting started

### Requirements

- Python 3. The reported training run used Python 3.14.10 on Linux.
- A modern web browser for the local web demo.
- Tkinter only if using the optional desktop drawing application. It may require a separate system package on Linux, depending on how Python was installed.
- The four MNIST data files for training and evaluating the benchmark.
- A compatible trained model checkpoint for inference.

The numerical model and web server do not require pip-installed ML packages. The following commands are intended to run from the project root (the directory that contains the Python modules), not from inside the tests folder.

### Download the dataset

The original images and labels are stored in IDX files compressed with gzip. They are read directly; do not decompress or rename them for the supplied loader.

Use the [CVDF MNIST mirror](https://github.com/cvdfoundation/mnist) and put these four files in the data directory:

| File | Purpose |
| --- | --- |
| train-images-idx3-ubyte.gz | 60,000 original training images |
| train-labels-idx1-ubyte.gz | Corresponding training labels |
| t10k-images-idx3-ubyte.gz | 10,000 official test images |
| t10k-labels-idx1-ubyte.gz | Corresponding test labels |

On a Unix-like system with curl installed, you can download them using:

~~~bash
mkdir -p data
for file in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz \
            t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
    curl --fail --location --output "data/$file" \
      "https://storage.googleapis.com/cvdf-datasets/mnist/$file"
done
~~~

The IDX reader checks the file header and loads each 28 × 28 image into a list of 784 values normalised from 0–255 to 0–1.

### Train the model

~~~bash
python3 train_mnist.py
~~~

The final experiment configuration was:

| Setting | Value |
| --- | ---: |
| Input width | 784 |
| Hidden width | 32 |
| Output width | 10 |
| Hidden activation | ReLU |
| Output | Softmax |
| Loss | Mean cross-entropy |
| Learning rate | 0.1 |
| Batch size | 32 |
| Epochs | 15 |
| Initialisation seed | 42 |
| Shuffle seed | 42 |

Training and validation are formed from the original 60,000 examples. The exact split used in the final experiment retained the pilot validation examples at indices 1000–1199, then reserved another 4,800 examples from the end of the training file:

~~~python
X_train = X[:1000] + X[1200:55200]
Y_train = Y[:1000] + Y[1200:55200]

X_val = X[1000:1200] + X[55200:]
Y_val = Y[1000:1200] + Y[55200:]
~~~

Training performs 1,719 mini-batch updates per epoch, keeping the final partial batch. Validation loss is computed after every epoch. The checkpoint with the lowest validation loss is saved as **model_full_best.json**. If you modify the training script, make sure its checkpoint path and the later evaluation scripts agree.

The full reported run took about 37 minutes 46 seconds on the learner's machine. Runtime and results depend on the environment, initialisation, split and implementation. Start with a smaller training subset while debugging.

### Evaluate the saved model

~~~bash
python3 test_mnist.py
~~~

The script should load the selected checkpoint rather than train again. The reported result was:

~~~text
Test samples: 10000
Test loss: 0.10359466704095045
Test accuracy: 96.78%
~~~

These are the observed values, not a guarantee of an identical result on every machine or modified implementation.

### Run the web demo

If a compatible checkpoint is already available, you do not need to retrain or download the dataset just to draw a digit.

Place **model_full_best.json**, **web_demo.py**, **web_demo.html**, **draw_digit.py**, **neural_network.py**, **model_io.py** and the latter modules' dependencies in the project root.

~~~bash
python3 web_demo.py
~~~

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser. Draw a digit and select **Recognise digit**. The page displays the predicted class, model input preview and all ten class probabilities. The server loads the checkpoint once and serves each prediction through a forward pass.

To use another compatible model file or port:

~~~bash
python3 web_demo.py --model path/to/checkpoint.json --port 8001
~~~

Stop the server with Ctrl+C. The demo binds to the local loopback interface; it is not a public hosted service.

### Optional desktop interface

~~~bash
python3 draw_digit.py
~~~

This uses Tkinter to display the drawing, the downsampled model input and its predicted class. Both interfaces reuse the same preprocessing and trained network.

### Run the small tests

Run the test modules from the root of the project:

~~~bash
python3 -m tests.test_classification
python3 -m tests.test_neural_network
python3 -m tests.test_dataset
~~~

The dataset test needs the data files. The neural network tests exercise the forward and backward passes, numerical gradient verification and small learning experiments such as XOR, depending on the current test file contents. In the original gradient-checking exercise, all 17 parameters of the small test network passed numerical comparison. The XOR experiment also reached 100% accuracy on its four training inputs. Neither is a claim of broader generalisation.

## Experiments and results

The first experiments used subsets of the training data to understand the effects of dataset size and repeated training. The numbers below are reported last-epoch results on a fixed 200-image pilot validation set.

| Training examples | Epochs | Training accuracy | Validation accuracy |
| ---: | ---: | ---: | ---: |
| 1,000 | 5 | 90.70% | 82.50% |
| 5,000 | 5 | 92.52% | 84.50% |
| 1,000 | 25 | 98.40% | 83.00% |
| 10,000 | 5 | 95.45% | 87.00% |
| 10,000 | 15 | 98.88% | 90.00% |

Repeating the same small dataset for more epochs raised training accuracy substantially without a similar improvement in validation accuracy. A 5,000-example run gave stronger validation accuracy under a roughly comparable number of updates to the 1,000-example, 25-epoch run. These are useful observations, not a perfectly controlled causal experiment.

### Final run — full training history

The larger training run used 55,000 examples and a separate 5,000-example validation set.

| Epoch | Training loss | Training accuracy | Validation loss | Validation accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.2189 | 93.63% | 0.1845 | 94.96% |
| 2 | 0.1483 | 95.73% | 0.1386 | 96.18% |
| 3 | 0.1165 | 96.56% | 0.1173 | 96.86% |
| 4 | 0.1000 | 97.08% | 0.1084 | 96.86% |
| 5 | 0.0915 | 97.29% | 0.1126 | 96.94% |
| 6 | 0.0866 | 97.39% | 0.1131 | 96.86% |
| 7 | 0.0799 | 97.50% | 0.1086 | 97.22% |
| 8 | 0.0684 | 97.92% | 0.1048 | 97.12% |
| 9 | 0.0611 | 98.19% | 0.1098 | 97.12% |
| 10 | 0.0710 | 97.89% | 0.1161 | 96.96% |
| **11** | **0.0561** | **98.33%** | **0.1005** | **97.38%** |
| 12 | 0.0595 | 98.13% | 0.1166 | 96.98% |
| 13 | 0.0502 | 98.46% | 0.1055 | 97.18% |
| 14 | 0.0441 | 98.69% | 0.1059 | 97.28% |
| 15 | 0.0432 | 98.73% | 0.1084 | 97.32% |

**Epoch 11 was selected**, based on the minimum validation loss rather than the final training accuracy. Training loss fell further by epoch 15, while validation loss increased. This is a practical example of why saving the best checkpoint is useful.

### Official test results

| Checkpoint | Test loss | Test accuracy | Correct / total |
| --- | ---: | ---: | ---: |
| 10,000 training examples | 0.220835 | 93.30% | 9,330 / 10,000 |
| 55,000 training examples | 0.103595 | **96.78%** | 9,678 / 10,000 |

The test set was evaluated after both experiments. The final checkpoint was selected using validation loss, but the earlier official test score was already known before the final training run. Thus the official benchmark was not wholly unseen during the project. The final validation set was also larger than the pilot validation set. Their validation accuracies should not be treated as directly comparable under an identical evaluation split.

## Real-world inference and known limitations

A handwritten digit on a large drawing canvas does not automatically look like an MNIST example. Before making a prediction, the application crops around the ink, resizes while preserving its aspect ratio, centres the ink and fits it into a 28 × 28 grayscale image. The resulting raster is flattened to 784 normalised pixel values.

The browser shows the exact preprocessed model input so that preprocessing and classification errors can be investigated separately. The local web server returns the prediction and probabilities; drawings are processed locally.

One actual GUI drawing of **1** was classified as **2** with a displayed probability of **95.27%**. A later, different drawing of 1 was correctly classified with **99.48%** probability, and the webpage reported an 18 ms request/response duration. These examples are not a controlled comparison and do not establish real-world accuracy or guaranteed response time.

The model has several deliberate limitations:

- It was trained on MNIST, so unfamiliar writing styles and stroke patterns may shift the input distribution.
- The 28 × 28 preprocessing can discard useful detail; higher resolution alone would not guarantee a better model.
- The architecture is a small dense network, not a convolutional network designed to exploit spatial structure.
- Softmax probabilities need not be well calibrated; a model can be confidently wrong.
- Training with Python loops is computationally slower and more memory-intensive than vectorised libraries.
- The local web demo is intended for experimentation, not as a hardened internet-facing service.

Improving the model further could involve augmentation, collecting representative handwritten examples, calibration, better evaluation and convolutional architectures. Those are future learning topics rather than requirements for the first finished version.

## Learning objective and acknowledgements

The main purpose of this project was to move from understanding a mathematical expression to implementing it, testing it, and eventually using it in a working application.

The numerical implementation was developed and debugged by the learner, with step-by-step AI mentorship. ChatGPT helped with explanations, examples, troubleshooting, reference implementations, supporting utilities, GUI and web interface code, and documentation. This is a guided learning project, not a claim that every component was written without assistance.

Project learning and experiments: Sujan Kumar Sil.

Primary reading and data references:

- [Dive into Deep Learning](https://d2l.ai/) — mathematical and computational foundations.
- [Gradient-Based Learning Applied to Document Recognition](https://proceedingsoftheieee.ieee.org/gradient-based-learning-applied-to-document-recognition/) — original MNIST context and neural-network experiments (LeCun et al., 1998).
- [MNIST dataset mirror](https://github.com/cvdfoundation/mnist) — dataset files and IDX format.

The dataset is an external resource; consult its applicable terms before redistributing it. The repository's code and original documentation should be licensed separately if a public open-source release is intended.
