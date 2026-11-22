from transformers import pipeline, AutoTokenizer

MODEL = "DeepPavlov/rubert-base-cased"
W1, W2 = "выходить", "играть"

tok = AutoTokenizer.from_pretrained(MODEL)
for w in (W1, W2):
    print(w, "->", tok.tokenize(w))


fill = pipeline("fill-mask", model=MODEL, top_k=20)

templates = [
    "Футболисты должны [MASK] на поле и показывать хорошую игру.",
    "Игроки будут [MASK] на поле с первых минут.",
    "Команда продолжает [MASK] на поле в атакующем стиле.",
    "Спортсмены готовы [MASK] на поле и бороться за победу.",
    "Футболисты могут [MASK] на поле и радовать болельщиков.",
    "Они хотят [MASK] на поле и побеждать.",
    "Команда должна [MASK] на поле уверенно.",
    "Игроки продолжают [MASK] на поле, несмотря на усталость.",
    "Футболисты должны [MASK] в матче и показывать результат.",
    "Команда будет [MASK] в этом матче.",
    "Они могут [MASK] в финале и выиграть.",
    "Актёры должны [MASK] на сцену и играть свои роли.",
    "Музыканты будут [MASK] на сцене весь вечер.",
    "Футболисты должны [MASK] на поле и играть в пас.",
]

def check(template):
    res = fill(template)
    words = [r["token_str"].strip() for r in res]
    has1 = W1 in words
    has2 = W2 in words
    return has1, has2, res

for t in templates:
    has1, has2, res = check(t)
    words = [r["token_str"].strip() for r in res]
    status = "OK  " if (has1 and has2) else "--  "
    print(status, t)
    if has1 and has2:
        print(f"    {W1}: {[r['score'] for r in res if r['token_str'].strip()==W1][0]:.4f}")
        print(f"    {W2}: {[r['score'] for r in res if r['token_str'].strip()==W2][0]:.4f}")
        print("    Топ-10:", [(r["token_str"].strip(), round(r["score"],4)) for r in res[:10]])
    else:
        found = [w for w in words if w in (W1, W2)]
        print("    Найдено:", found if found else "—")
        print("    Топ-10:", [(r["token_str"].strip(), round(r["score"],4)) for r in res[:10]])