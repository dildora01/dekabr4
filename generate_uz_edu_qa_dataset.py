import csv
import random

OUTPUT_CSV = "data/uz_edu_qa_synthetic.csv"
N_SAMPLES = 500000  # xohlasangiz 1_000_000 yoki boshqa qiymatga o'zgartirishingiz mumkin

countries = {
    "O'zbekiston": "Toshkent",
    "Qozog'iston": "Astana",
    "Qirg'iziston": "Bishkek",
    "Tojikiston": "Dushanbe",
    "Rossiya": "Moskva",
    "AQSH": "Vashington",
    "Buyuk Britaniya": "London",
    "Fransiya": "Parij",
    "Germaniya": "Berlin",
    "Yaponiya": "Tokio",
}

bio_defs = [
    ("Fotosintez nima?",
     "Fotosintez — bu o‘simliklar yorug‘lik energiyasi yordamida suv va karbonat angidriddan organik moddalar sintez qiladigan jarayondir."),
    ("Hujayra nima?",
     "Hujayra — tirik organizmlarning tuzilishi va faoliyatining eng kichik birligi hisoblanadi."),
    ("DNK nima?",
     "DNK — bu organizmlarning irsiy maʼlumotlarini saqlovchi molekula."),
    ("Biologiyada to‘qima deganda nima tushuniladi?",
     "To‘qima — tuzilishi va vazifasi o‘xshash bo‘lgan hujayralar majmuasidir."),
    ("Organ nima?",
     "Organ — turli to‘qimalar yig‘indisidan tashkil topgan va maʼlum bir vazifani bajaruvchi tuzilma."),
]

history_facts = [
    ("Ikkinchi jahon urushi qachon tugagan?",
     "Ikkinchi jahon urushi 1945-yilda tugagan."),
    ("Buyuk Ipak yo‘li nima?",
     "Buyuk Ipak yo‘li — qadimda Sharq va G‘arb o‘rtasida savdo aloqalarini taʼminlagan karvon yo‘llari tizimi."),
    ("Amir Temur kim bo‘lgan?",
     "Amir Temur — Markaziy Osiyoda qudratli saltanat barpo etgan sarkarda va davlat arbobi."),
    ("Mustaqillik kuni O‘zbekistonda qachon nishonlanadi?",
     "O‘zbekistonda Mustaqillik kuni 1-sentyabr kuni nishonlanadi."),
]

cs_qa = [
    ("Algoritm nima?",
     "Algoritm — bu muammoni yechish yoki vazifani bajarish uchun aniq ketma-ket qadamlar to‘plamidir."),
    ("Dasturlashda o‘zgaruvchi nima?",
     "O‘zgaruvchi — bu dasturda maʼlum bir qiymatni saqlovchi nomlangan xotira maydoni."),
    ("Funktsiya nima (dasturlashda)?",
     "Funktsiya — bu aniq vazifani bajaruvchi va qayta-qayta chaqirilishi mumkin bo‘lgan kod bloki."),
    ("Maʼlumotlar bazasi nima?",
     "Maʼlumotlar bazasi — bu maʼlumotlarni tartibli ravishda saqlash va ularga qulay murojaat qilish imkonini beruvchi tizim."),
    ("Mashinali o‘qitish nima?",
     "Mashinali o‘qitish — bu kompyuterlar maʼlumotlar asosida mustaqil o‘rganib, oldindan aytish yoki qaror qabul qilishni o‘rganuvchi soha."),
]

edu_system_qa = [
    ("O‘zbekistonda oliy taʼlim necha yil davom etadi?",
     "O‘zbekistonda oliy taʼlimning bakalavriat bosqichi odatda 4 yil davom etadi."),
    ("Oliy taʼlimning bakalavriat bosqichi necha yil?",
     "Oliy taʼlimning bakalavriat bosqichi odatda 4 yil davom etadi."),
    ("Bakalavr darajasini olish uchun necha yil o‘qish kerak?",
     "Bakalavr darajasini olish uchun odatda 4 yil o‘qish kerak."),
    ("Magistratura necha yil davom etadi?",
     "Magistratura bosqichi odatda 2 yil davom etadi."),
    ("Oliy taʼlimning ikki bosqichi qaysilar?",
     "Oliy taʼlimning asosiy bosqichlari bakalavriat va magistratura hisoblanadi."),
]

def gen_math_add():
    a = random.randint(0, 100)
    b = random.randint(0, 100)
    q = f"{a} + {b} nechiga teng?"
    a_text = f"{a} + {b} = {a + b}."
    return q, a_text

def gen_math_sub():
    a = random.randint(0, 100)
    b = random.randint(0, a)
    q = f"{a} - {b} nechiga teng?"
    a_text = f"{a} - {b} = {a - b}."
    return q, a_text

def gen_math_mul():
    a = random.randint(0, 20)
    b = random.randint(0, 20)
    q = f"{a} × {b} nechiga teng?"
    a_text = f"{a} × {b} = {a * b}."
    return q, a_text

def gen_math_div():
    b = random.randint(1, 20)
    k = random.randint(1, 20)
    a = b * k
    q = f"{a} : {b} nechiga teng?"
    a_text = f"{a} : {b} = {k}."
    return q, a_text

def gen_geo():
    country = random.choice(list(countries.keys()))
    capital = countries[country]
    q = f"{country}ning poytaxti qaysi shahar?"
    a_text = f"{country}ning poytaxti {capital} shahri."
    return q, a_text

def gen_bio():
    return random.choice(bio_defs)

def gen_history():
    return random.choice(history_facts)

def gen_cs():
    return random.choice(cs_qa)

def gen_edu():
    return random.choice(edu_system_qa)

generators = [
    gen_math_add,
    gen_math_sub,
    gen_math_mul,
    gen_math_div,
    gen_geo,
    gen_bio,
    gen_history,
    gen_cs,
    gen_edu,
]

def main():
    random.seed(42)
    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "answer"])
        for i in range(N_SAMPLES):
            gen = random.choice(generators)
            q, a = gen()
            writer.writerow([q, a])
            if (i + 1) % 50000 == 0:
                print(f"{i+1} ta yozuv yaratildi...")
    print("✅ Dataset tayyor:", OUTPUT_CSV)

if __name__ == "__main__":
    main()
