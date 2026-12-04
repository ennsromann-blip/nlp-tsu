import re
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
    set_seed,
)

# Часть 1: процессор «проповедник»

SLAVONISMS = [
    "аз", "глаголю", "глаголет", "дондеже", "зело", "паки", "понеже",
    "сей", "сия", "сие", "оный", "оная", "оное", "яко", "ибо", "токмо",
    "всуе", "десница", "шуйца", "лик", "аминь", "рцем", "даждь", "бо",
    "убо", "аще", "иже", "яже", "еже", "тако", "сице", "зде", "внемли",
    "внемлите", "се", "рече", "рекоша", "грядет", "сотвори", "воззвал",
    "узри", "узрите", "прииди", "приидите", "благодать", "благочестие",
    "смиренномудрие", "добродетель", "покаяние",
]

MODERN_WORDS = [
    "пожалуйста", "спасибо", "ок", "окей", "типа", "короче", "вообще",
    "на самом деле", "в общем", "давайте", "лайк", "понятно", "прикольно",
    "круто", "норм", "чё", "что-то", "как бы", "походу", "чё-то",
]

FUNNY_AFTER = {
    "и": ["ибо", "яко", "убо"],
    "но": ["понеже", "токмо"],
    "что": ["яко", "иже"],
    "это": ["сие", "сей"],
    "вот": ["се", "зде"],
}

RANKS = [
    (3, "мирянин"), (6, "послушник"), (9, "иерей"),
    (12, "епископ"), (10**9, "патриарх"),
]

_WORD_RE = {
    w: re.compile(rf"(?<![а-яё]){re.escape(w)}(?![а-яё])")
    for w in set(SLAVONISMS) | set(MODERN_WORDS)
}


def rank_for(score: float) -> str:
    for bound, title in RANKS:
        if score < bound:
            return title
    return RANKS[-1][1]


class PreacherLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        tokenizer,
        prompt_len: int,
        insert_every: int = 7,
        cooldown_after: int = 3,
        start_rank: float = 2.0,
        rank_gain: float = 1.8,
        rank_decay: float = 0.995,
        rank_loss: float = 0.5,
        repeat_block: int = 45,
        funny_boost: float = 3.5,
        loop_penalty: float = 50.0,
    ):
        self.tok = tokenizer
        self.prompt_len = prompt_len
        self.insert_every = insert_every
        self.cooldown_after = cooldown_after
        self.start_rank = start_rank
        self.rank_gain = rank_gain
        self.rank_decay = rank_decay
        self.rank_loss = rank_loss
        self.repeat_block = repeat_block
        self.funny_boost = funny_boost
        self.loop_penalty = loop_penalty

        self.word_forms = {}
        self.prefix_to_next = {}
        self.word_starts = {}

        for word in SLAVONISMS:
            forms = {
                tuple(ids)
                for v in (f" {word}", f" {word.capitalize()}")
                if (ids := tokenizer.encode(v, add_special_tokens=False))
            }
            if not forms:
                continue
            self.word_forms[word] = forms
            for f in forms:
                for cut in range(1, len(f)):
                    self.prefix_to_next.setdefault(f[:cut], set()).add(f[cut])
                piece = tokenizer.decode([f[0]], skip_special_tokens=True)
                if piece.startswith(" ") and piece.strip():
                    self.word_starts.setdefault(word, set()).add(f[0])

        self.max_word_len = max((len(f) for fs in self.word_forms.values() for f in fs), default=1)
        self.funny_triggers = {
            tuple(t_ids): [
                f_ids[0]
                for f in followers
                if (f_ids := tokenizer.encode(f" {f}", add_special_tokens=False))
            ]
            for trig, followers in FUNNY_AFTER.items()
            if (t_ids := tokenizer.encode(f" {trig}", add_special_tokens=False))
        }

        self.rank, self.last_hit, self.insert_mode = [], [], []
        self.cooldown, self.since_insert, self.recent, self.trace = [], [], [], []

    def _mask_except(self, row: torch.Tensor, keep_ids: set[int], floor: float) -> bool:
        valid = [i for i in keep_ids if 0 <= i < row.shape[0]]
        if not valid:
            return False
        idx = torch.tensor(valid, dtype=torch.long, device=row.device)
        saved = row[idx].clone()
        row.fill_(floor)
        row[idx] = saved
        return True

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch, vocab = scores.shape
        gen_len = input_ids.shape[1] - self.prompt_len
        floor = torch.finfo(scores.dtype).min / 2

        if gen_len <= 0 or len(self.rank) != batch:
            self.rank = [self.start_rank] * batch
            self.last_hit = [None] * batch
            self.insert_mode = [False] * batch
            self.cooldown = [0] * batch
            self.since_insert = [0] * batch
            self.recent = [[] for _ in range(batch)]
            self.trace = [(0, rank_for(self.start_rank))]

        for b in range(batch):
            tail = input_ids[b, self.prompt_len:].tolist()

            # 1. Дописываем начатый старославянизм до конца слова
            if self.insert_mode[b]:
                cont = set()
                for cut in range(1, min(len(tail), self.max_word_len) + 1):
                    cont |= self.prefix_to_next.get(tuple(tail[-cut:]), set())
                if self._mask_except(scores[b], cont, floor):
                    continue
                self.insert_mode[b] = False
                self.cooldown[b] = self.cooldown_after

            # 2. Обновляем «духовный сан» и счётчик паузы
            if gen_len > 0:
                self.rank[b] *= self.rank_decay
                text = self.tok.decode(tail[-10:], skip_special_tokens=True).lower()
                hits = [w for w in SLAVONISMS if _WORD_RE[w].search(text)]
                hit = hits[-1] if hits else None

                if hit and hit != self.last_hit[b]:
                    self.rank[b] += self.rank_gain
                    self.last_hit[b] = hit
                    self.since_insert[b] = 0
                    self.recent[b].append((gen_len, hit))
                else:
                    self.since_insert[b] += 1

                if any(_WORD_RE[w].search(text) for w in MODERN_WORDS):
                    self.rank[b] = max(0.0, self.rank[b] - self.rank_loss)

                if b == 0 and (cur := rank_for(self.rank[0])) != self.trace[-1][1]:
                    self.trace.append((gen_len, cur))

            # 3. Усиленный анти-луп (ловит повторы от 2 до 23 токенов и рубит следующий токен цикла)
            for period in range(2, 24):
                if len(tail) >= period * 2 and tail[-period:] == tail[-2 * period:-period]:
                    ridx = [i for i in set(tail[-period:]) if 0 <= i < vocab]
                    if ridx:
                        scores[b, ridx] -= self.loop_penalty
                    next_in_cycle = tail[-period]
                    if 0 <= next_in_cycle < vocab:
                        scores[b, next_in_cycle] -= self.loop_penalty
                    self.cooldown[b] = max(self.cooldown[b], 6)
                    break

            # 4. Смешные связки («и ибо», «но понеже», «вот се»)
            for trig_ids, follower_ids in self.funny_triggers.items():
                n = len(trig_ids)
                if len(tail) >= n and tuple(tail[-n:]) == trig_ids:
                    fidx = [i for i in follower_ids if 0 <= i < vocab]
                    if fidx:
                        scores[b, fidx] += self.funny_boost
                    break

            # 5. Принудительная вставка только на естественной границе слова/фразы
            self.recent[b] = [(p, w) for p, w in self.recent[b] if gen_len - p < self.repeat_block]
            blocked = {w for _, w in self.recent[b]}
            if self.last_hit[b]:
                blocked.add(self.last_hit[b])

            if self.cooldown[b] > 0:
                self.cooldown[b] -= 1
            elif self.since_insert[b] >= self.insert_every and tail:
                tail_str = self.tok.decode(tail[-4:], skip_special_tokens=True)
                if tail_str.endswith((" ", "\n", ".", "!", "?", ",", "—", "…")):
                    allowed = {
                        tid
                        for w, starts in self.word_starts.items()
                        if w not in blocked
                        for tid in starts
                    }
                    if self._mask_except(scores[b], allowed, floor):
                        self.insert_mode[b] = True

        return scores

    def report(self) -> str:
        return " -> ".join(f"{title} (токен {pos})" for pos, title in self.trace)


# Часть 2: демонстрация генерации

MODEL = "ai-forever/rugpt3large_based_on_gpt2"
PROMPTS = [
    "В субботу мы собирались поехать на дачу, но",
    "На совещании обсудили новый проект, и руководитель сказал, что",
    "В новостях сообщили, что цены на продукты снова выросли, и",
    "Помню, как в детстве мы с друзьями бегали во дворе, и",
    "Чтобы настроить роутер, нужно зайти в настройки и",
]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.clean_up_tokenization_spaces = False
    model = AutoModelForCausalLM.from_pretrained(MODEL).eval()

    gen_kwargs = dict(
        max_new_tokens=80,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.9,
        pad_token_id=tok.eos_token_id,
    )

    for prompt in PROMPTS:
        inputs = tok(prompt, return_tensors="pt")
        plen = inputs["input_ids"].shape[1]
        print("=" * 70, "\nПРОМПТ:", prompt)

        set_seed(42)
        base = model.generate(**inputs, **gen_kwargs)
        print("\nБез процессора\n", tok.decode(base[0], skip_special_tokens=True))

        proc = PreacherLogitsProcessor(tok, prompt_len=plen)
        set_seed(42)
        out = model.generate(
            **inputs, **gen_kwargs,
            logits_processor=LogitsProcessorList([proc]),
        )
        print("\nПроповедник-перестарался\n", tok.decode(out[0], skip_special_tokens=True))
        print("\nПуть:", proc.report())


if __name__ == "__main__":
    main()
