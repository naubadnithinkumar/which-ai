# Evaluation

The evaluation measures how accurate which-llm is on texts whose real author we know. It also helps tune
the fingerprints. Without these numbers, the tool's confidence scores are untested guesses.

## 1. Add labelled samples

Paste one answer per file:

```
eval/samples/
  openai/gpt-5-chatgpt-app/p01_1.txt
  openai/gpt-5-chatgpt-app/p02_1.txt
  anthropic/claude-sonnet-4-5-claude-app/p01_1.txt
  google/gemini-2.5-pro-app/p01_1.txt
  human/my-writing/p01_1.txt
  human/forum-posts/any-name.txt
```

| Part | What goes there |
|---|---|
| folder 1 | Provider id: `openai`, `anthropic`, `google`, `meta`, `mistral`, `deepseek`, `xai`, or `human`. |
| folder 2 | Any model name, ideally with the app or API it came from, because chat apps write differently from the raw API. |
| file name | Start with the prompt id from [PROMPTS.md](PROMPTS.md) (`p01`…`p20`). All answers to one prompt then stay in the same tune or test split. Human texts can have any name. |
| first line (optional) | `source: chatgpt.com, 2026-12-10, default settings`. It's read and removed. |

The quickest way to save an answer: copy it, then run
`eval/save.sh openai/gpt-5.5-chatgpt-app p01`. This saves the clipboard as the next free `p01_N.txt`.
For human texts, run `eval/save.sh human/my-writing <any-name>`.

How much data:
- **AI samples:** aim for all 20 prompts × each model you care about, with 2–3 regenerations if you can.
- **Human samples:** add **at least 50 human texts** in a similar mix of topics (emails, posts, notes, essays). Use only text you have the right to use. Without human samples, the evaluation can't measure false alarms, the error that hurts people.

You can also fill this automatically with your API keys, using [`ml/collect.py`](../ml/collect.py). It writes JSONL, which the scripts also read.

Real but older benchmark data (GPT-4, ChatGPT, Llama-2, Mistral and human text from RAID):

```bash
python eval/import_raid.py            # writes eval/data/raid.jsonl (not committed)
```

## 2. Measure

```bash
python eval/evaluate.py eval/samples                          # heuristic mode, test split
python eval/evaluate.py eval/samples eval/data/raid.jsonl     # several sources at once
python eval/evaluate.py eval/samples --mode hybrid --judge anthropic --limit 40   # paid judge calls
```

The script writes a markdown report to `eval/reports/` with these sections:
- **Overall:** flagged-as-AI rate, false alarms, AUC, provider accuracy, and how often the detector names a provider.
- **By source model:** the same numbers for each model folder.
- **By domain:** results per type of text, where the data records one.
- **Provider confusion matrix:** which providers get mistaken for which.
- **Signals:** which fingerprints fired, and for which labels.

## 3. Improve the fingerprints

```bash
python eval/mine_phrases.py eval/samples      # phrases each provider uses much more than the others
```

1. Review the suggestions by hand. Keep phrasing habits ("I'd be happy to", "Here's a breakdown"). Skip topic words and prompt echoes.
2. Add the habits you keep to `spec/signatures.json`.
3. Run `npm run sync-spec`.
4. Re-run the evaluation **on the test split**.

The miner only reads the tune split, so test-split numbers stay honest. Never tune by looking at test-split results.

## ChatGPT app vs Claude app (2026-12-10, heuristic mode, 22 samples, prompts p01–p10)

| | provider accuracy | names a provider | right when it names one |
|---|---|---|---|
| before | 0% | 17% | 0% |
| after | 59% | 59% | 100% |

⚠️ These numbers are **in-sample**: the new fingerprints were written after reading these 22 answers. The
honest test is fresh answers to **p11–p20**, which nobody has read yet.

The new fingerprints:
- **ChatGPT app:** `## **bold headings**`, padded markdown tables, `**In short:**`-style summary labels, and leftovers from copying out of the app (`images.openai.com`, `\` line ends, `&#x20;`, citation chips like `IRENA+1`).
- **Claude app:** bold-line section headings with no `#`, bullets like `- **Label.**`, closing offers ("If you tell me…, I can…"), compact tables, and product mentions.

Plain prose with no formatting (essays, stories, letters) still gets no provider. That's expected: these
fingerprints are formatting and phrasing habits. They also identify the *app's* copy format, not only the
model, so text pasted from the API or retyped elsewhere won't carry them.

## Baseline (2026-12-10, RAID data, heuristic mode, test split)

| flagged-as-AI | false alarms | AUC | provider accuracy | answered |
|---|---|---|---|---|
| 11% | 0% | 0.76 | 3% | 5% |

The detector is very cautious: it rarely accuses human text, but it misses most AI text and seldom names a provider.

RAID contains article-style text from older models, so the chat-style fingerprints rarely fire on it. Chat-app samples from current models are needed for a meaningful provider score.
