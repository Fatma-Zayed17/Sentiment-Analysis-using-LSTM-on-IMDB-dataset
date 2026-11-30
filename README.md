# Sentiment Analysis with an LSTM on IMDB

A Keras LSTM that classifies IMDB movie reviews as positive or negative.

## Dataset
The IMDB review dataset bundled with Keras (`tensorflow.keras.datasets.imdb`): 25,000 training and 25,000 test reviews. It downloads automatically.

## Model
- Vocabulary of the 10,000 most frequent words, sequences padded to 200 tokens.
- Embedding(128), LSTM(128), Dropout(0.5), Dense(1, sigmoid).
- Adam optimizer, binary cross-entropy, 3 epochs, batch size 128, 20% validation split.

## Results (from the notebook output)
- Test accuracy: **86.07%** on 25,000 reviews.
- Precision, recall and F1 are 0.86 to 0.87 for both classes.

The notebook also plots training vs validation accuracy.

## How to run
```bash
pip install tensorflow scikit-learn matplotlib jupyter
jupyter notebook Untitled79.ipynb
```

## Tools
Python, TensorFlow/Keras, scikit-learn, matplotlib.
