# which-llm evaluation — 2026-12-10

- mode: `heuristic`
- split: `test` · samples: 623 (534 AI, 89 human)
- data: eval/data/raid.jsonl

## Overall

| flagged-as-AI (AI texts) | false alarms (human texts) | human labelled human | AUC | provider accuracy | answered | precision when answered |
|---|---|---|---|---|---|---|
| 11% | 0% | 2% | 0.76 | 3% | 5% | 55% |

## By source model

| label | model | n | flagged-as-AI | provider correct | answered |
|---|---|---|---|---|---|
| human | raid:human | 89 | 0% (false alarms) | | |
| meta | raid:llama-chat | 89 | 15% | 0% | 7% |
| mistral | raid:mistral | 89 | 3% | 0% | 0% |
| mistral | raid:mistral-chat | 89 | 11% | 0% | 8% |
| openai | raid:chatgpt | 89 | 18% | 8% | 8% |
| openai | raid:gpt3 | 89 | 1% | 0% | 0% |
| openai | raid:gpt4 | 89 | 20% | 10% | 10% |

## By domain

| domain | n | flagged-as-AI | false alarms | AUC |
|---|---|---|---|---|
| abstracts | 238 | 9% | 0% | 0.91 |
| books | 147 | 23% | 0% | 0.79 |
| news | 238 | 6% | 0% | 0.61 |

## Provider confusion (rows = true, columns = predicted)

| true \ pred | openai | anthropic | google | meta | mistral | deepseek | xai | - |
|---|---|---|---|---|---|---|---|---|
| meta | 5 | 1 |  |  |  |  |  | 83 |
| mistral | 6 |  | 1 |  |  |  |  | 171 |
| openai | 16 |  |  |  |  |  |  | 251 |
| human | 1 |  |  |  |  |  |  | 88 |

## Signals that fired (share of samples, by true label)

| signal | human | meta | mistral | openai |
|---|---|---|---|---|
| `ai:low_burstiness` | 24% | 73% | 73% | 75% |
| `ai:cliche` | 7% | 7% | 6% | 9% |
| `openai:delve` | 1% | 6% | 3% | 6% |
| `ai:transitions` | 2% | 4% | 1% | 6% |
| `human:high_burstiness` | 2% | 1% | 1% | 0% |
| `ai:summary_phrase` | 0% | 4% | 0% | 0% |
| `ai:headings` | 0% | 0% | 1% | 0% |
| `anthropic:vocabulary` | 0% | 1% | 0% | 0% |
| `google:key_sections` | 0% | 0% | 1% | 0% |
