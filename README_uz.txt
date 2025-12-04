# RNN va LSTM asosida O'zbekcha savol-javob modeli

Bu loyiha o'zbek tilidagi ta'limga oid savol-javoblar asosida
ikki xil neyron tarmoq modelini o'qitadi:

- SimpleRNN asosidagi model
- LSTM asosidagi model

Dataset `data/uz_edu_qa_synthetic.csv` faylida saqlangan bo'lib, u quyidagi yo'nalishlarni o'z ichiga oladi:

- matematika (qo'shish, ayirish, ko'paytirish, bo'lish)
- geografiya (davlatlar va poytaxtlar)
- biologiya (asosiy tushunchalar)
- tarix (oddiy faktlar)
- informatika va kompyuter ilmlari
- O'zbekistondagi oliy ta'lim tizimi (bakalavr necha yil, magistr necha yil va h.k.)

Shuning uchun masalan:

- "Oliy ta'lim necha yil bo'ladi?"
- "O'zbekistonda bakalavr necha yil o'qiydi?"

kabi savollarga model (va qo'shimcha qoidaviy modul) aniq javob bera oladi.

## 1. Muhitni tayyorlash

1. Python 3.9+ versiyasi o'rnatilgan bo'lishi kerak.
2. Terminal / PowerShell / CMD oynasida ushbu papkaga keling:

```bash
cd rnn_lstm_qa_project_uz
```

3. Virtual muhit (ixtiyoriy, lekin tavsiya etiladi):

```bash
python -m venv venv
venv\Scripts\activate   # Windows
# yoki
source venv/bin/activate  # Linux/Mac
```

4. Kerakli kutubxonalarni o'rnating:

```bash
pip install -r requirements.txt
```

## 2. Dataset yaratish (ixtiyoriy)

Bu loyihada allaqachon tayyor 50 000 qatordan iborat `data/uz_edu_qa_synthetic.csv` mavjud.

Agar ko'proq (masalan 500 000 yoki 1 000 000) qatordan iborat dataset hosil qilmoqchi bo'lsangiz:

```bash
python generate_uz_edu_qa_dataset.py
```

Skript ichida `N_SAMPLES` qiymatini o'zgartirishingiz mumkin.

## 3. Modellarni o'qitish

```bash
python main_train.py
```

Skript quyidagilarni bajaradi:

- `data/uz_edu_qa_synthetic.csv` faylini o'qiydi
- matnlarni tokenizatsiya qiladi
- RNN modelini o'qitadi va `models/rnn_qa_model.h5` nomi bilan saqlaydi
- LSTM modelini o'qitadi va `models/lstm_qa_model.h5` nomi bilan saqlaydi
- `tokenizer.pkl` faylini yaratadi

## 4. Savol kiritib javob olish

O'qitish tugaganidan so'ng:

```bash
python inference_example.py
```

Bu skript:

- saqlangan RNN va LSTM modellarini yuklaydi
- tokenizerni yuklaydi
- terminalda savol kiritishga imkon beradi
- har bir savol uchun RNN va LSTM javoblarini chiqaradi

Agar savolingiz ma'lum bir qoidaga tushsa (masalan, "oliy ta'lim necha yil bo'ladi"), skript qo'shimcha ravishda
qoidaviy (rule-based) aniq javobni beradi va uni RNN ham, LSTM ham bir xil ko'rsatadi.

## 5. Loyiha tuzilmasi

- `data/uz_edu_qa_synthetic.csv` — o'zbek tilidagi savol-javoblar dataseti
- `generate_uz_edu_qa_dataset.py` — yangi/yirik dataset generatsiya qiluvchi skript
- `main_train.py` — RNN va LSTM modellarini o'qitish
- `inference_example.py` — savol kiritib javob olish
- `models/` — modellarning `.h5` fayllari shu yerga saqlanadi
- `tokenizer.pkl` — tokenizer va max_len haqidagi ma'lumotlar

