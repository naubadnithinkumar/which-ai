# which-llm evaluation — 2026-12-10

- mode: `heuristic`
- split: `all` · samples: 22 (22 AI, 0 human)
- data: eval/samples

## Overall

| flagged-as-AI (AI texts) | false alarms (human texts) | human labelled human | AUC | provider accuracy | answered | precision when answered |
|---|---|---|---|---|---|---|
| 64% | – | – | – | 59% | 59% | 100% |

## By source model

| label | model | n | flagged-as-AI | provider correct | answered |
|---|---|---|---|---|---|
| anthropic | claude-app | 12 | 58% | 58% | 58% |
| openai | chatgpt-app | 10 | 70% | 60% | 60% |

## Provider confusion (rows = true, columns = predicted)

| true \ pred | openai | anthropic | google | meta | mistral | deepseek | xai | - |
|---|---|---|---|---|---|---|---|---|
| anthropic |  | 7 |  |  |  |  |  | 5 |
| openai | 6 |  |  |  |  |  |  | 4 |

## Signals that fired (share of samples, by true label)

| signal | anthropic | openai |
|---|---|---|
| `ai:bold_labels` | 67% | 70% |
| `anthropic:bold_line_headings` | 42% | 0% |
| `ai:template_placeholder` | 25% | 20% |
| `ai:headings` | 0% | 50% |
| `openai:bold_in_heading` | 0% | 50% |
| `anthropic:closing_offer` | 33% | 0% |
| `openai:padded_table` | 0% | 40% |
| `openai:summary_label` | 0% | 40% |
| `ai:standalone_bold_label` | 17% | 10% |
| `human:high_burstiness` | 17% | 10% |
| `openai:copy_artifacts` | 0% | 30% |
| `anthropic:period_bold_bullet` | 17% | 0% |
| `ai:low_burstiness` | 8% | 10% |
| `anthropic:product` | 8% | 0% |
| `anthropic:compact_table` | 8% | 0% |
| `google:key_sections` | 0% | 10% |
| `openai:chatgpt_assets` | 0% | 10% |
| `openai:citation_chip` | 0% | 10% |
