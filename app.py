import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# load the model
model = load_model('LSTM RNN/next_word_model.h5')
# load the tokenizer
with open('LSTM RNN/tokenizer.pickle', 'rb') as handle:
    tokenizer = pickle.load(handle)

# function to predict the next word
def predict_next_word(model, tokenizer, text, max_sequence_len):
    sequence = tokenizer.texts_to_sequences([text])[0]
    if len(sequence)>=max_sequence_len:
        sequence = sequence[-(max_sequence_len-1):]
    sequence = pad_sequences([sequence], maxlen=max_sequence_len-1, padding='pre')
    predicted = model.predict(sequence, verbose=0)
    predicted_word_index = np.argmax(predicted, axis=-1)[0]
    
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word
    return None

# Streamlit app
st.title("Next Word Prediction using LSTM RNN")
st.write("Enter a sequence of words, and the model will predict the next word.")
user_input = st.text_input("Enter your text here:")
if st.button('Predict the next word'):
    max_sequence_len = model.input_shape[1]+1
    next_word = predict_next_word(model, tokenizer, user_input, max_sequence_len)
    st.write(f"The predicted next word is: **{next_word}**")