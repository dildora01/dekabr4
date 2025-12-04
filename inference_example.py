import os
import pickle
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
TOKENIZER_PATH = os.path.join(BASE_DIR, "tokenizer.pkl")

RNN_MODEL_PATH = os.path.join(MODELS_DIR, "rnn_qa_model.h5")
LSTM_MODEL_PATH = os.path.join(MODELS_DIR, "lstm_qa_model.h5")

def load_resources():
    if not os.path.exists(TOKENIZER_PATH):
        raise FileNotFoundError("tokenizer.pkl topilmadi. Avval main_train.py ni ishga tushiring.")
    if not os.path.exists(RNN_MODEL_PATH):
        raise FileNotFoundError("rnn_qa_model.h5 topilmadi. Avval main_train.py ni ishga tushiring.")
    if not os.path.exists(LSTM_MODEL_PATH):
        raise FileNotFoundError("lstm_qa_model.h5 topilmadi. Avval main_train.py ni ishga tushiring.")

    with open(TOKENIZER_PATH, "rb") as f:
        data = pickle.load(f)
        tokenizer = data["tokenizer"]
        max_len = data["max_len"]

    rnn_model = load_model(RNN_MODEL_PATH)
    lstm_model = load_model(LSTM_MODEL_PATH)

    index_word = {idx: word for word, idx in tokenizer.word_index.items()}

    return tokenizer, index_word, max_len, rnn_model, lstm_model

def decode_prediction(pred_tokens, index_word):
    words = []
    for t in pred_tokens:
        if t == 0:
            continue
        word = index_word.get(t, "")
        if not word:
            continue
        words.append(word)
    return " ".join(words)

def rule_based_uz_answer(question_text: str):
    """Ba'zi tipik savollar uchun oldindan aniq javob beruvchi modul."""
    q = question_text.lower()

    # oliy ta'lim va bakalavr davomiyligi
    if "oliy ta" in q and ("necha yil" in q or "qancha yil" in q):
        return "O'zbekistonda oliy ta'limning bakalavriat bosqichi odatda 4 yil davom etadi."

    if ("bakalavr" in q or "bakalavriat" in q) and ("necha yil" in q or "qancha yil" in q):
        return "Bakalavriat odatda 4 yil davom etadi."

    if "magistratura" in q and ("necha yil" in q or "qancha yil" in q):
        return "Magistratura bosqichi odatda 2 yil davom etadi."

    if "oliy ta'limning ikki bosqichi" in q or "oliy taʼlimning ikki bosqichi" in q:
        return "Oliy ta'limning asosiy bosqichlari bakalavriat va magistratura hisoblanadi."

    return None

def generate_answer(model, tokenizer, index_word, max_len, question_text):
    seq = tokenizer.texts_to_sequences([question_text])
    pad = pad_sequences(seq, maxlen=max_len, padding="post", truncating="post")
    pred = model.predict(pad, verbose=0)
    pred_tokens = np.argmax(pred, axis=-1)[0]
    answer_text = decode_prediction(pred_tokens, index_word)
    return answer_text

def main():
    print("🔄 Modellar va tokenizer yuklanmoqda...")
    tokenizer, index_word, max_len, rnn_model, lstm_model = load_resources()
    print("✅ Hammasi yuklandi. Endi savol yozishingiz mumkin.")
    print("Chiqish uchun bo'sh satr (Enter) bosing.")

    while True:
        try:
            question = input("\nSavolingizni kiriting: ").strip()
        except EOFError:
            break

        if not question:
            print("Chiqildi.")
            break

        # avval qoidaviy javobni tekshiramiz
        rb_answer = rule_based_uz_answer(question)
        if rb_answer is not None:
            print("\n🧠 RNN javobi (qoidaviy):")
            print(rb_answer)
            print("\n🧠 LSTM javobi (qoidaviy):")
            print(rb_answer)
            continue

        print("\n🧠 RNN javobi:")
        rnn_answer = generate_answer(rnn_model, tokenizer, index_word, max_len, question)
        print(rnn_answer if rnn_answer else "(javob hosil qilinmadi)")

        print("\n🧠 LSTM javobi:")
        lstm_answer = generate_answer(lstm_model, tokenizer, index_word, max_len, question)
        print(lstm_answer if lstm_answer else "(javob hosil qilinmadi)")

if __name__ == "__main__":
    main()
