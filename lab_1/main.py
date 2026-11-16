import nltk
import pymorphy3
from nltk.tokenize import sent_tokenize, word_tokenize

# Загружаем необходимые словари NLTK (quiet=True убирает лишний мусор в консоли)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# Инициализируем морфологический анализатор
morph = pymorphy3.MorphAnalyzer()

# Допустимые части речи по заданию: имя существительное (NOUN) или прилагательное (ADJF)
ALLOWED_POS = {"NOUN", "ADJF"}


def find_pairs(text):
    pairs = []
    # Сегментируем текст на предложения
    for sentence in sent_tokenize(text, language="russian"):
        # Токенизируем предложение на слова, отбрасывая знаки препинания и числа
        words = [t for t in word_tokenize(sentence, language="russian") if t.isalpha()]

        # Проходим по всем соседним парам слов внутри предложения
        for i in range(len(words) - 1):
            w1 = morph.parse(words[i])[0]
            w2 = morph.parse(words[i + 1])[0]

            # Условие 1: оба слова должны быть существительными или прилагательными
            if w1.tag.POS not in ALLOWED_POS or w2.tag.POS not in ALLOWED_POS:
                continue

            # Проверяем совпадение числа и падежа
            same_number = (w1.tag.number == w2.tag.number) and (w1.tag.number is not None)
            same_case = (w1.tag.case == w2.tag.case) and (w1.tag.case is not None)

            # Проверка рода: во множественном числе род отсутствует ("plur"),
            # а в единственном числе род должен строго совпадать
            if w1.tag.number == "plur":
                same_gender = True
            else:
                same_gender = (w1.tag.gender == w2.tag.gender) and (w1.tag.gender is not None)

            # Если все три грамматических признака совпадают — добавляем пару в леммах
            if same_number and same_case and same_gender:
                pairs.append(f"{w1.normal_form} {w2.normal_form}")

    return pairs


with open("input.txt", encoding="utf-8") as f:
    text = f.read()

# Вывод найденных пар на экран
for pair in find_pairs(text):
    print(pair)