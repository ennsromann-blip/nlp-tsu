import warnings
from itertools import combinations
import gensim

# Игнорируем предупреждения gensim для чистоты вывода
warnings.filterwarnings("ignore", category=RuntimeWarning)

# 1. Загрузка предобученной модели
print("Загрузка модели cbow.txt...")
kv = gensim.models.KeyedVectors.load_word2vec_format("cbow.txt", binary=False)


def to_noun(w):
    noun_w = f"{w}_NOUN"
    return noun_w if noun_w in kv.key_to_index else w


def is_noun(w):
    return w.endswith("_NOUN")


def get_top_10_nouns(positive, negative=None):
    """Вычисляет 10 самых близких слов (только существительных) для заданной формулы."""
    raw_results = kv.most_similar(positive=positive, negative=negative, topn=100)
    nouns_only = [word for word, score in raw_results if is_noun(word)]
    return nouns_only[:10]


# 3. Функция поиска подходящей линейной комбинации
def find_combination(target_a, target_b):
    print(f"\nПоиск комбинации для пары: '{target_a}' и '{target_b}'...")

    # Формируем пул кандидатов (слова, семантически близкие к обоим целевым словам)
    pool = set()
    for vec in [kv[target_a], kv[target_b], (kv[target_a] + kv[target_b]) / 2]:
        for w, _ in kv.similar_by_vector(vec, topn=200):
            if is_noun(w):
                pool.add(w)

    pool.discard(target_a)
    pool.discard(target_b)
    candidates = list(pool)[:150]  # Ограничиваем пул для ускорения перебора

    best_formula = None

    # Этап А: Перебор пар (только сложение: X + Y)
    for pos in combinations(candidates, 2):
        top10 = get_top_10_nouns(positive=list(pos))
        if target_a in top10 and target_b in top10:
            best_formula = (list(pos), [], top10)
            break

    # Этап Б: Если сложение не сработало, перебираем тройки
    if best_formula is None:
        print("Пары не хватило, пробуем комбинации с вычитанием (X + Y - Z)...")
        search_pool = candidates[:200]
        for pos in combinations(search_pool, 2):
            for neg in search_pool:
                if neg not in pos:
                    top10 = get_top_10_nouns(positive=list(pos), negative=[neg])
                    if target_a in top10 and target_b in top10:
                        best_formula = (list(pos), [neg], top10)
                        break
            if best_formula:
                break

    return best_formula


if __name__ == "__main__":
    WORD_A = to_noun("релиз")
    WORD_B = to_noun("монография")

    # Проверка наличия слов в словаре модели
    if WORD_A not in kv.key_to_index or WORD_B not in kv.key_to_index:
        print(f"Ошибка: слов {WORD_A} или {WORD_B} нет в словаре модели cbox.txt!")
    else:
        result = find_combination(WORD_A, WORD_B)

        if result is None:
            print("Не удалось найти комбинацию. Попробуйте увеличить размер пула кандидатов.")
        else:
            pos_words, neg_words, top10 = result

            # Красивый вывод формулы
            formula_parts = [w.split("_")[0] for w in pos_words]
            formula_str = " + ".join(formula_parts)
            if neg_words:
                formula_str += " - " + " - ".join([w.split("_")[0] for w in neg_words])

            print(f"НАЙДЕННАЯ ФОРМУЛА: {formula_str}")

            # Вывод топ-10
            print("Топ-10 ближайших существительных:")
            for i, w in enumerate(top10, 1):
                clean_w = w.split("_")[0]
                marker = " <-- (целевое слово)" if w in (WORD_A, WORD_B) else ""
                print(f"{i:2d}. {clean_w:15}{marker}")

            print(f"Результат: слова 'релиз' и 'монография' {'успешно' if WORD_A in top10 and WORD_B in top10 else 'НЕ'} попали в топ-10.")