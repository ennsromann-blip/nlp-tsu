from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, set_seed
from slavonic_filter import PreacherLogitsProcessor

MODEL = "ai-forever/rugpt3large_based_on_gpt2"
PROMPTS = [
    "В субботу мы собирались поехать на дачу, но",
    "На совещании обсудили новый проект, и руководитель сказал, что",
    "В новостях сообщили, что цены на продукты снова выросли, и",
    "Помню, как в детстве мы с друзьями бегали во дворе, и",
    "Чтобы настроить роутер, нужно зайти в настройки и",
]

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
    out = model.generate(**inputs, **gen_kwargs, logits_processor=LogitsProcessorList([proc]))
    print("\nПроповедник-перестарался\n", tok.decode(out[0], skip_special_tokens=True))
    print("\nПуть:", proc.report())