# RNN vs LSTM vs GRU for Sentiment Analysis

This project compares three popular recurrent neural network architectures:

- SimpleRNN
- LSTM (Long Short-Term Memory)
- GRU (Gated Recurrent Unit)

The models are trained on the IMDB movie reviews dataset for binary sentiment classification.

---

## Dataset

The project uses the IMDB dataset provided by Keras.

- 25,000 training reviews
- 25,000 testing reviews
- Binary classification:
  - Positive review
  - Negative review

Only the top 10,000 most frequent words are used.

---

## Preprocessing

- Sequence padding to length 200
- Vocabulary size: 10,000 words
- Same preprocessing pipeline applied to all models

---

## Model Architecture

All models share the same structure:

```python
Embedding(10000, 128)
Recurrent Layer
Dense(1, activation="sigmoid")
```

The only difference is the recurrent layer:

- SimpleRNN
- LSTM
- GRU

---

## Training Configuration

- Epochs: 5
- Batch Size: 64
- Validation Split: 20%
- Same random seed for fair comparison

---

## Results

| Model | Test Accuracy | Test Loss | Inference Time (s) |
| ----- | ------------- | --------- | ------------------ |
| RNN   | 74.98%        | 0.5378    | 2.601297           |
| LSTM  | 83.47%        | 0.4363    | 2.281857           |
| GRU   | 85.31%        | 0.4768    | 2.254433           |

---

## Analysis

### SimpleRNN

- Lowest performance among the three models.
- Suffers more from long-term dependency limitations.
- Highest inference time in this experiment.

### LSTM

- Improved accuracy and loss compared to SimpleRNN.
- Designed to capture long-term dependencies using memory cells.
- Faster inference than the SimpleRNN implementation used here.

### GRU

- Achieved the best overall performance.
- Highest accuracy.
- Lowest loss.
- Fastest inference time among all tested models.

---

## Conclusion

For this sentiment analysis task:

1. GRU achieved the best overall performance.
2. LSTM performed slightly worse than GRU but better than SimpleRNN.
3. SimpleRNN was the least effective architecture.

The results suggest that gated recurrent architectures (LSTM and GRU) handle textual sequence data more effectively than a basic RNN.

---

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib

---

## Future Improvements

- Add Dropout layers
- Use Early Stopping
- Compare Bidirectional LSTM and GRU
- Test different sequence lengths
- Measure training time in addition to inference time
