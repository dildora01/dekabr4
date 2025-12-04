import os
import numpy as np
import tensorflow as tf
import pandas as pd

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, LSTM, Dense
from sklearn.model_selection import train_test_split
import pickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "uz_edu_qa_synthetic.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
TOKENIZER_PATH = os.path.join(BASE_DIR, "tokenizer.pkl")

os.makedirs(MODELS_DIR, exist_ok=True)

# tez sinab ko'rish uchun sample sonini cheklash mumkin
MAX_SAMPLES = None  # masalan 50000 yoki 100000 qilib qo'yishingiz mumkin

def load_dataset(path, max_samples=None):
    df = pd.read_csv(path)
    questions = df["question"].astype(str).tolist()
    answers = df["answer"].astype(str).tolist()

    if max_samples is not None:
        questions = questions[:max_samples]
        answers = answers[:max_samples]

    return questions, answers

def prepare_tokenizer(questions, answers, num_words=None):
    tokenizer = Tokenizer(num_words=num_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(questions + answers)
    return tokenizer

def texts_to_padded(tokenizer, texts, max_len):
    seqs = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(seqs, maxlen=max_len, padding="post", truncating="post")
    return padded

def build_rnn_model(vocab_size, max_len, embed_dim=128, units=128):
    model = Sequential([
        Embedding(vocab_size, embed_dim, input_length=max_len),
        SimpleRNN(units, return_sequences=True),
        Dense(vocab_size, activation="softmax")
    ])
    model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model

def build_lstm_model(vocab_size, max_len, embed_dim=128, units=128):
    model = Sequential([
        Embedding(vocab_size, embed_dim, input_length=max_len),
        LSTM(units, return_sequences=True),
        Dense(vocab_size, activation="softmax")
    ])
    model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model

def main():
    print("📥 Dataset yuklanmoqda...")
    questions, answers = load_dataset(DATA_PATH, max_samples=MAX_SAMPLES)
    print(f"Jami yozuvlar: {len(questions)} ta")

    print("🔤 Tokenizer tayyorlanmoqda...")
    tokenizer = prepare_tokenizer(questions, answers)
    vocab_size = len(tokenizer.word_index) + 1
    print(f"Vocabulary o'lchami: {vocab_size}")

    # maksimal uzunlikni aniqlash
    q_lens = [len(q.split()) for q in questions]
    a_lens = [len(a.split()) for a in answers]
    max_len = max(max(q_lens), max(a_lens)) + 3
    print(f"Maksimal ketma-ketlik uzunligi: {max_len}")

    print("📏 Ketma-ketliklarga o'girilmoqda...")
    q_pad = texts_to_padded(tokenizer, questions, max_len=max_len)
    a_pad = texts_to_padded(tokenizer, answers, max_len=max_len)

    X_train, X_test, y_train, y_test = train_test_split(q_pad, a_pad, test_size=0.1, random_state=42)

    print("🧠 RNN modeli tuzilmoqda...")
    rnn_model = build_rnn_model(vocab_size, max_len)
    rnn_model.summary()

    print("🏋️‍♂️ RNN modelini o'qitish boshlandi...")
    rnn_model.fit(
        X_train, y_train,
        epochs=3,
        batch_size=64,
        validation_split=0.1
    )

    print("💾 RNN modeli saqlanmoqda...")
    rnn_model.save(os.path.join(MODELS_DIR, "rnn_qa_model.h5"))

    print("🧠 LSTM modeli tuzilmoqda...")
    lstm_model = build_lstm_model(vocab_size, max_len)
    lstm_model.summary()

    print("🏋️‍♂️ LSTM modelini o'qitish boshlandi...")
    lstm_model.fit(
        X_train, y_train,
        epochs=3,
        batch_size=64,
        validation_split=0.1
    )

    print("💾 LSTM modeli saqlanmoqda...")
    lstm_model.save(os.path.join(MODELS_DIR, "lstm_qa_model.h5"))

    print("💾 Tokenizer saqlanmoqda...")
    with open(TOKENIZER_PATH, "wb") as f:
        pickle.dump({
            "tokenizer": tokenizer,
            "max_len": max_len,
            "vocab_size": vocab_size
        }, f)

    print("✅ Bajarildi. Modellar `models/` papkasiga, tokenizer esa `tokenizer.pkl` fayliga saqlandi.")

if __name__ == "__main__":
    main()
