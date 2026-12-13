# IMDB Sentiment Classification Using Neural Networks

An academic deep learning project comparing eight embedding-based feedforward neural network configurations for binary movie-review sentiment classification using TensorFlow and Keras.

## Objective

Investigate the effects of network depth, hidden-layer width, activation functions, loss functions and dropout regularization on sentiment classification performance.

## Dataset and preprocessing

The Keras IMDB dataset contains 50,000 labeled reviews (25,000 original training and 25,000 test reviews). The notebook reserves 20% of the training partition for validation, resulting in 20,000 training and 5,000 validation reviews. Reviews are already integer encoded; the vocabulary is limited to 10,000 token IDs, and sequences are pre-padded or pre-truncated to 500 positions.

## Baseline architecture

```text
500 token IDs -> Embedding(10000, 16) -> Flatten(8000)
-> Dense(16, ReLU) -> Dense(16, ReLU) -> Dense(1, Sigmoid)
```

The baseline has 288,305 trainable parameters. Each configuration is trained for five epochs with batch size 512 and RMSprop. Binary cross-entropy is used except in the MSE experiment.

## Results

The following are saved results from the supplied final notebook, not independently reproduced measurements.

| Configuration | Final validation accuracy | Test accuracy | Test loss |
|---|---:|---:|---:|
| Baseline (16, 16) | 80.02% | 80.20% | 0.4332 |
| One hidden layer | 79.12% | 79.68% | 0.4319 |
| Three hidden layers | 71.42% | 72.24% | 0.5801 |
| 32 units per layer | 75.86% | Not evaluated | — |
| 64 units per layer | 80.32% | Not evaluated | — |
| Mean squared error | 75.72% | Not evaluated | — |
| Dropout (0.5 after each hidden layer) | 78.18% | 78.40% | 0.5413 |
| Tanh activation | 82.34% | 82.68% | 0.3791 |

The Tanh model achieved the highest recorded test accuracy among the five test-evaluated models and the highest observed validation accuracy (83.80% at epoch four). It exceeded the baseline test accuracy by 2.48 percentage points. The final notebook evaluates the fifth-epoch weights, not the best validation checkpoint.

## Technologies

Python, TensorFlow, Keras, Jupyter Notebook, Google Colab, Matplotlib (imported; no plotting cells in this final notebook).

## How to run

Open `Neural_Networks_IMDB_Sentiment_Classification.ipynb` in Google Colab and run the cells in order. Keras downloads the dataset automatically on first use. Alternatively, install the dependencies in a compatible Python environment:

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Open the notebook and run all cells. Dependency versions were not recorded in the original notebook; the requirements file is an unpinned starting point, not a verified environment lock. The deprecated `input_length` argument may need to be replaced with an explicit `keras.Input(shape=(500,), dtype='int32')` in newer Keras releases.

## Limitations and future work

- Set random seeds and repeat experiments to assess variability.
- Choose models using validation data and evaluate the selected model on the untouched test partition.
- Use early stopping and checkpointing to restore the best validation weights.
- Add learning curves, precision, recall, F1-score and confusion matrices.
- Compare against a simple TF-IDF/logistic regression baseline and sequence-aware models.
- Add raw-text inference with vocabulary-consistent preprocessing.

## Professional relevance

The project demonstrates transferable fundamentals in supervised classification, learned word embeddings, neural network optimization and model evaluation. These concepts apply to customer feedback and churn analytics, financial risk classification, clinical NLP and modern language representation systems. This is an academic project, not a client deployment.

## Author

Sowmya Thokala
