# which-llm evaluation — 2026-12-10

- mode: `heuristic`
- split: `all` · samples: 23 (23 AI, 0 human)
- data: eval/samples

## Overall

| flagged-as-AI (AI texts) | false alarms (human texts) | human labelled human | AUC | provider accuracy | answered | precision when answered |
|---|---|---|---|---|---|---|
| 48% | – | – | – | 0% | 17% | 0% |

## By source model

| label | model | n | flagged-as-AI | provider correct | answered |
|---|---|---|---|---|---|
| anthropic | claude-app | 13 | 46% | 0% | 15% |
| openai | chatgpt-app | 10 | 50% | 0% | 20% |

## Provider confusion (rows = true, columns = predicted)

| true \ pred | openai | anthropic | google | meta | mistral | deepseek | xai | - |
|---|---|---|---|---|---|---|---|---|
| anthropic |  |  | 2 |  |  |  |  | 11 |
| openai |  |  | 2 |  |  |  |  | 8 |

## Signals that fired (share of samples, by true label)

| signal | anthropic | openai |
|---|---|---|
| `ai:bold_labels` | 62% | 70% |
| `human:high_burstiness` | 31% | 40% |
| `ai:headings` | 0% | 50% |
| `google:standalone_bold` | 15% | 10% |
| `ai:low_burstiness` | 8% | 10% |
| `google:key_sections` | 0% | 10% |
