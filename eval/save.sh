#!/usr/bin/env bash
# Save the clipboard (or stdin) as a labelled sample.
#
#   eval/save.sh openai/gpt-5.5-chatgpt-app p01     -> eval/samples/openai/gpt-5.5-chatgpt-app/p01_1.txt
#   eval/save.sh openai/gpt-5.5-chatgpt-app p01     -> ..._2.txt if _1 already exists (regenerated answer)
#   eval/save.sh human/my-writing email-to-landlord -> eval/samples/human/my-writing/email-to-landlord.txt
#   some-command | eval/save.sh anthropic/claude-app p03   (reads stdin instead of the clipboard)
set -euo pipefail

PROVIDERS="openai anthropic google meta mistral deepseek xai human"
dir="$(cd "$(dirname "$0")" && pwd)/samples"

if [ $# -ne 2 ] || [[ "$1" != */* ]]; then
  echo "usage: eval/save.sh <provider>/<model> <prompt-id like p01 | name for human texts>" >&2
  echo "providers: $PROVIDERS" >&2
  exit 1
fi
provider="${1%%/*}"
model="${1#*/}"
name="$2"
if [[ " $PROVIDERS " != *" $provider "* ]]; then
  echo "unknown provider '$provider' (use one of: $PROVIDERS)" >&2
  exit 1
fi
if [[ "$provider" != human && ! "$name" =~ ^p[0-9]{2}$ ]]; then
  echo "for AI samples use the prompt id from eval/PROMPTS.md, e.g. p01" >&2
  exit 1
fi

if [ -t 0 ]; then text="$(pbpaste)"; else text="$(cat)"; fi
if [ -z "${text//[[:space:]]/}" ]; then
  echo "clipboard is empty: copy the answer first" >&2
  exit 1
fi

mkdir -p "$dir/$provider/$model"
if [[ "$name" =~ ^p[0-9]{2}$ ]]; then
  n=1
  while [ -e "$dir/$provider/$model/${name}_$n.txt" ]; do n=$((n + 1)); done
  file="$dir/$provider/$model/${name}_$n.txt"
else
  file="$dir/$provider/$model/$name.txt"
  if [ -e "$file" ]; then echo "$file already exists" >&2; exit 1; fi
fi

printf '%s\n' "$text" > "$file"
words=$(wc -w < "$file" | tr -d ' ')
echo "saved ${file#"$dir"/}  ($words words)"
echo "  starts: $(head -c 80 "$file" | tr '\n' ' ')…"
