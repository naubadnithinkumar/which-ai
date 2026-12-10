// Text statistics. Must stay numerically identical to packages/python/src/which_llm/stats.py.
import { round4 } from "./spec";
import type { Stats } from "./types";

const WORD = /\S+/g;
const SENT_SPLIT = /[.!?]+(?=\s|$)|\n+/;
const HAS_ALNUM = /[A-Za-z0-9]/;
const BULLET = /^\s*(?:[-*•]|\d+[.)])\s+/;
const HEADING = /^\s{0,3}#{1,6}\s/;
const BOLD = /\*\*[^*\n]+\*\*/g;
const BOLD_LINE = /^\s*\*\*[^*\n]+\*\*\s*$/;
const EMOJI = /[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/u;
const EMOJI_G = /[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/gu;
const NON_TOKEN = /[^a-z0-9']/g;
const TTR_WINDOW = 300;

const countMatches = (s: string, re: RegExp) => (s.match(re) ?? []).length;

export function computeStats(text: string): Stats {
  const words = text.match(WORD) ?? [];
  const nWords = words.length;

  const sentences = text.split(SENT_SPLIT).filter((s) => s !== undefined && HAS_ALNUM.test(s));
  const lens = sentences.map((s) => countMatches(s, WORD));
  const nSent = sentences.length;
  let sum = 0;
  for (const l of lens) sum += l;
  const mean = nSent ? sum / nSent : 0;
  let cv = 0;
  if (nSent >= 2 && mean > 0) {
    let v = 0;
    for (const l of lens) v += (l - mean) ** 2;
    cv = Math.sqrt(v / nSent) / mean;
  }

  const lines = text.split("\n").filter((l) => l.trim());
  const nLines = lines.length;
  const bullets = lines.filter((l) => BULLET.test(l)).length;
  const headings = lines.filter((l) => HEADING.test(l));
  const emojiHeadings = headings.filter((l) => EMOJI.test(l)).length;
  const boldLines = lines.filter((l) => BOLD_LINE.test(l)).length;

  const tokens = words
    .map((w) => w.toLowerCase().replace(NON_TOKEN, ""))
    .filter((t) => t)
    .slice(0, TTR_WINDOW);
  const ttr = tokens.length ? new Set(tokens).size / tokens.length : 0;
  const emDashes = text.split("—").length - 1;

  return {
    chars: Array.from(text).length, // code points, to match Python len()
    words: nWords,
    sentences: nSent,
    avg_sentence_len: round4(mean),
    sentence_len_cv: round4(cv),
    em_dash_per_100w: round4(nWords ? (emDashes * 100) / nWords : 0),
    bullet_ratio: round4(nLines ? bullets / nLines : 0),
    heading_count: headings.length,
    bold_count: countMatches(text, BOLD),
    emoji_count: countMatches(text, EMOJI_G),
    emoji_heading_count: emojiHeadings,
    bold_line_count: boldLines,
    type_token_ratio: round4(ttr),
  };
}
