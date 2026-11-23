import re
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import pymorphy3 as pymorphy

NAME = "ai-forever/rugpt3large_based_on_gpt2"
WORD1_LEMMA = "вспугнуть"
WORD2_LEMMA = "спина"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Запуск на устройстве: {device.upper()}")

tok = GPT2Tokenizer.from_pretrained(NAME, clean_up_tokenization_spaces=False)
model = GPT2LMHeadModel.from_pretrained(NAME).to(device)
model.eval()
morph = pymorphy.MorphAnalyzer()


def _lemma(w):
    return morph.parse(w)[0].normal_form


def generate(text, **kw):
    ids = tok.encode(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(ids, pad_token_id=tok.eos_token_id, **kw)
    return list(map(tok.decode, out))


def check(text):
    words = re.findall(r"[а-яё]+", text.lower())
    idx1 = [i for i, w in enumerate(words) if _lemma(w) == WORD1_LEMMA]
    if not idx1:
        return False
    for i in idx1:
        for j in range(i + 1, len(words)):
            if _lemma(words[j]) == WORD2_LEMMA:
                return True
    return False


def cut_to_last_sentence(text):
    m = list(re.finditer(r"[.!?…]", text))
    return text[:m[-1].end()] if m else text


PROMPT1 = "Я стоял неподвижно, глядя на птицу у самой кромки воды. Главное сейчас было — не"
HINT = " В этот момент он стоял к ней"
SEED1 = 2
SEED2 = 1

KW1 = dict(do_sample=True, max_length=100, top_k=50, top_p=0.95,
           temperature=1.0, num_beams=1, no_repeat_ngram_size=3, num_return_sequences=1)
KW2 = dict(do_sample=True, max_length=250, repetition_penalty=1.05,
           top_k=100, top_p=0.98, temperature=1.15, num_beams=1,
           no_repeat_ngram_size=3, num_return_sequences=1)



if __name__ == "__main__":
    torch.manual_seed(SEED1)
    part1 = generate(PROMPT1, **KW1)[0]

    prompt2 = cut_to_last_sentence(part1).rstrip() + HINT
    torch.manual_seed(SEED2)
    text = generate(prompt2, **KW2)[0]

    ok = check(text)

    print("РЕЗУЛЬТАТ")
    print("PROMPT1:", repr(PROMPT1))
    print("HINT:", repr(HINT))
    print("SEED1:", SEED1, "| SEED2:", SEED2)
    print()
    print(text)
    print()
    print("check() ->", ok)
    assert ok, "Не прошло check() — генерация не совпала с зафиксированным кейсом."