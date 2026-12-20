# Sentiment Analysis on IMDB Reviews: RNN vs LSTM vs GRU

A hands-on practice project where I build three recurrent neural networks in **TensorFlow/Keras** to classify IMDB movie reviews as positive or negative, then compare how they perform.

Sequence models like these are also the foundation for text generation, which is why this repo sits at the starting point of that path. The notebook itself focuses on **sentiment analysis (binary text classification)**.

---

## Results

All three models were trained for 5 epochs (batch size 64, 20% validation split) and evaluated on the 25,000-review test set.

| Model | Test Accuracy |
|-------|---------------|
| SimpleRNN | 76.14% |
| LSTM | 82.67% |
| **GRU** | **83.10%** |

**Takeaways**

- Gated models (LSTM and GRU) clearly beat the plain SimpleRNN, which struggles to carry information across long sequences.
- GRU came out slightly ahead of LSTM here, with fewer parameters and similar training time.
- GRU's training accuracy kept climbing while its validation loss rose in later epochs, a sign of **overfitting**. Early stopping or dropout would be a natural next step.

---

## Dataset

- **IMDB Movie Reviews** from `tensorflow.keras.datasets`
- 25,000 training reviews and 25,000 test reviews, labelled positive (1) or negative (0)
- Vocabulary limited to the top **10,000** words
- Each review padded or truncated to **100** tokens (`padding="post"`)

---

## Model Architecture

Every model shares the same structure; only the recurrent layer changes.

```
Embedding(10000, 128)  ->  [SimpleRNN | LSTM | GRU](128)  ->  Dense(1, sigmoid)
```

- **Loss:** binary cross-entropy
- **Optimizer:** Adam
- **Metric:** accuracy

---

## Workflow

1. Load the IMDB dataset with a 10,000-word vocabulary
2. Pad all sequences to a fixed length of 100
3. Build the RNN, LSTM, and GRU models
4. Train each for 5 epochs with a validation split
5. Evaluate on the test set
6. Plot training accuracy, training loss, validation loss, and test accuracy for all three

---

## Tech Stack

- Python
- TensorFlow / Keras
- Matplotlib
- Jupyter Notebook

---

## Getting Started

```bash
# Clone the repository
git clone https://github.com/FaijAhamed-ML/Text-Generation-or-Sentiment-analysis.git
cd Text-Generation-or-Sentiment-analysis

# Install dependencies
pip install tensorflow matplotlib jupyter

# Open the notebook
jupyter notebook handsOnPracticing.ipynb
```

---

## Project Structure

```
Text-Generation-or-Sentiment-analysis/
├── handsOnPracticing.ipynb   # Model building, training, evaluation, and plots
└── README.md
```

---

## Future Improvements

- Add dropout and early stopping to reduce overfitting
- Try Bidirectional LSTM/GRU layers
- Use pre-trained word embeddings such as GloVe
- Extend the same sequence models to actual text generation

---

## Author

**Faijahamed**
GitHub: [FaijAhamed-ML](https://github.com/FaijAhamed-ML)

*Built as part of my hands-on AI/ML learning journey.*
