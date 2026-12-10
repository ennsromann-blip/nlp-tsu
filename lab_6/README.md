```markdown
## 1. Запустить vLLM на CPU

Команда выбирает образ под архитектуру компьютера.
При первом запуске vLLM скачает веса модели в кеш.

> **Важно для Windows:** используйте **PowerShell** (не Git Bash) и правильный тег образа — `v0.34.0-x86_64` (тег `amd64` в репозитории отсутствует).

### Windows (PowerShell)

```powershell
mkdir "$HOME\.cache\huggingface\nlp-lab06" -Force
docker run --rm -d --name vllm-lab06 -p 127.0.0.1:8000:8000 --shm-size=4g --cap-add SYS_NICE --security-opt seccomp=unconfined -v "$HOME\.cache\huggingface\nlp-lab06:/root/.cache/huggingface" -e VLLM_CPU_KVCACHE_SPACE=1 "vllm/vllm-openai-cpu:v0.34.0-x86_64" Qwen/Qwen2.5-1.5B-Instruct --dtype=float16 --max-model-len=8192 --max-num-seqs=1 --enforce-eager --enable-auto-tool-choice --tool-call-parser=hermes --api-key=dummy
```

Если контейнер долго висит на инициализации и занимает >80% RAM, уменьшите контекст:

```powershell
docker stop vllm-lab06
docker rm vllm-lab06

docker run --rm -d --name vllm-lab06 -p 127.0.0.1:8000:8000 --shm-size=4g --cap-add SYS_NICE --security-opt seccomp=unconfined -v "$HOME\.cache\huggingface\nlp-lab06:/root/.cache/huggingface" -e VLLM_CPU_KVCACHE_SPACE=1 "vllm/vllm-openai-cpu:v0.34.0-x86_64" Qwen/Qwen2.5-1.5B-Instruct --dtype=float16 --max-model-len=2048 --max-num-seqs=1 --enforce-eager --enable-auto-tool-choice --tool-call-parser=hermes --swap-space 0 --disable-log-requests --api-key=dummy
```

## 2. Запустить клиент

```bash
cd Lab_work6_fixed
mvn -q compile exec:java
```

Для Windows:

```powershell
cd "C:\Users\User\Desktop\Lab_work6_fixed"
mvn -q compile exec:java
```

## 3. Пример запроса для проверки `fetchURL`

Проверка обработки бинарного контента (картинка):

```
Вы: Открой https://raw.githubusercontent.com/athameem/sample-images/main/nature/png/3e12e195-2a45-4b2a-90d6-72dc0bb30bfe.png и скажи, можно ли это прочитать
fetchURL: https://raw.githubusercontent.com/athameem/sample-images/main/nature/png/3e12e195-2a45-4b2a-90d6-72dc0bb30bfe.png (application/octet-stream)
Qwen: This resource cannot be read as text (Content-Type: application/octet-stream). Please try again carefully and provide a link to a textual page if possible.
Вы: /exit
```

Остановка контейнера:

```powershell
docker stop vllm-lab06
```
```
