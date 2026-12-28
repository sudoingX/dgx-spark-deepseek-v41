# Benchmarks

Every number with its method and its raw file. Two DGX Sparks (GB10), tensor parallel 2 over a ConnectX-7 cable at MTU
1500, and since v2.2 one DGX Spark; every comparison build was run by us on the same boxes with the same client.

## Method

- **Client:** bertholomus's `kit_bench.py` (`tools/dsv41/kit_bench.py` in github.com/bertholomus/TensorFold @
  `fe6f9f7b`, sha256 `83a4fbeb987032f9...`), over HTTP with streaming. Decode tok/s = (completion tokens - 1) / (time
  of the last streamed piece - time of the first), so prefill is excluded.
- **Set b:** three chat prompts (code, prose, structured output), single stream, greedy (temperature 0), thinking off,
  384-token replies, median of 3 reps (9 where a row says so). Set a: the client's other prompt set, same settings.
- **Speculative decoding:** DSpark on unless a row says off. Ours: k = 5 with per-round depth from the measured cost
  table; TensorFold: its exact drafting (`--mtp-drafts 5`); Mia-AiLab's kit: k = 3 as shipped.
- **Clocks:** the v2.1 sessions ran with both GPUs locked at 2,000 MHz (`nvidia-smi -lgc 0,2000`, applied before every
  boot) to keep spark cool after it stopped from heat during the Dec 15 encode at full clocks. The v2.0 and earlier
  sessions ran at default clocks, so the two don't compare one to one.
- **Our build:** the recipe defaults (`dsv41_tp2.sh up`), the page-cache guard in serve mode (`guards.sh serve`). v2.1:
  image `dsv41-serve:v6`, the 1214 build, text only unless a row says vision. v2.0:
  image `dsv41-serve:v5`, the v2.0 build, vision on (`TEXT_ONLY=0`); the sections from "Earlier builds" down: image
  `dsv41-serve:v4`, builds v3 (launch checkpoint) and v1.2 (1017).
- **One Spark (v2.2):** `scripts/bench/depth_probe_rr.py` instead of set b, because the expert pool makes a repeated
  prompt faster on every rep: each prompt is sent once to a serve that has not seen it, single stream, greedy, thinking
  off, 256-token replies, after a warm-up set that is not scored; `scripts/bench/rr_paired.py` compares two runs prompt
  by prompt (geometric mean of the per-prompt ratios with a bootstrap 95% interval, and whether every reply text is
  identical). v2.2: GPU clocks locked at 2,200 MHz (`nvidia-smi -lgc 0,2200`), image `dsv41-serve:v6` with the v2.2
  plugin mounted (the same files v7 ships), vision on. The published 1x DGX Spark build ran at a 2,000 MHz lock, as in
  our earlier runs of it.
- **Fidelity:** KL(native || quantized) over scored assistant positions, every pack scored by DeepSeek's own
  `inference/model.py` with its own tensors loaded (README, "Quality method").

## v2.2 (1214 on one Spark): decode on fresh prompts

84 prompts (48 code, 6 code debugging, 12 chat, 6 math, 6 knowledge, 6 writing), each sent once, on one Spark: v2.2 at
the release settings and the published 1x DGX Spark build (1.55 bpw EXL3 on TensorFold, its shipped defaults including
`EXPERT_TOPP=0.85`, every expert in memory) on the same Spark with the same probe and prompts. Raw files:
`data/onebox/speed/rr84_*.json`, prompts `prompts_42.jsonl` + `prompts_held42.jsonl`, warm-up `warmup.jsonl`.

| build | median tok/s | pooled | code | code debug | chat | math | knowledge | writing |
|---|---|---|---|---|---|---|---|---|
| v2.2, 2.59 bpw, experts from the SSD | 28.8 | 28.6 | 31.5 | 26.7 | 22.4 | 39.4 | 25.8 | 22.4 |
| published 1x build, 1.55 bpw | **55.2** | **53.4** | **62.7** | **50.9** | **40.7** | **67.2** | **48.1** | **38.9** |

- Per prompt v2.2 runs at x0.533 of the published build (95% CI 0.522-0.543), slower on all 84. The published build ran
  at a 2,000 MHz clock lock and v2.2 at 2,200 MHz, so the gap at equal clocks is, if anything, wider.
- v2.2: 121.4 ms a verify step, 3.49 tokens a step (v2.1 on two Sparks: 4.05), first token 1.1 s on these short prompts.
- Two requests at once on v2.2 (fresh code prompts, 1,500 tokens each, one run with curl, no raw file kept): 16.9 + 16.3
  tok/s, 32.5 tok/s together, against 28.4 tok/s one at a time.

## v2.2: the expert pool's settings

On 42 prompts none of the tuning runs used (`prompts_held42.jsonl`), each setting a fresh boot, compared prompt by prompt
(`data/onebox/speed/rr_held42_*.json`):

| change | median tok/s | per prompt | prompts faster | reply texts |
|---|---|---|---|---|
| cache half-life 32,768 tokens -> 64 (both with the decode prefetch) | 21.21 -> 30.79 | x1.461 (1.416-1.508) | 42 of 42 | identical 42/42 |
| decode prefetch off -> on (half-life 64) | 29.27 -> 30.79 | x1.044 (1.039-1.048) | 42 of 42 | identical 42/42 |

The release serve has both on (`onebox.json` `half_life` 64, `VLLM_ONEBOX_HINT_M=3`, `VLLM_ONEBOX_HINT_MAX=4`,
`VLLM_ONEBOX_HINT_FROM=3`).

## v2.2: fidelity, suites, vision

KLD against native 1214 on v2.1's three panels, each pack's own tensors in DeepSeek's reference model
(`data/kld/ours_1214_1x_26bpw_*`, `data/kld/pub1x_1214_155bpw_*`, v2.1's `ours_1214_28bpw_*`):

| build | our panel KLD / top-1 | native-1214 panel | IFEval-reply panel |
|---|---|---|---|
| v2.1, 2.8 bpw, two Sparks | **0.0158 / 96.25%** | **0.0168 / 96.46%** | **0.0726 / 92.85%** |
| v2.2, 2.59 bpw, one Spark | 0.0220 / 95.63% | 0.0234 / 95.78% | 0.1069 / 91.30% |
| published 1x build, 1.55 bpw | 0.1057 / 90.27% | 0.1069 / 90.67% | 0.3697 / 83.05% |

Suites on one Spark (greedy, thinking off, 2,048 max tokens, two requests at a time), paired with native 1214 item by
item (`data/evals/ours_1214_1x_26bpw/suites_vs_native_1214.txt`, `data/evals/pub1x_1214_155bpw/`):

| suite | native 1214 | v2.2 | McNemar p | published 1x build | McNemar p vs v2.2 |
|---|---|---|---|---|---|
| HumanEval+ base / plus (164) | 97.6 / 92.1 | 98.8 / 93.3 | 0.50 / 0.63 | 97.0 / 93.3 | 0.25 / 1.0 |
| IFEval first 200, prompt strict / loose | 83.5 / 86.5 | 84.0 / 87.5 | 1.0 / 0.75 | 86.5 / 89.0 | 0.36 / 0.63 |

VQA-RAD (451, greedy, thinking off, 512 max tokens), vision on, against native 1214 question by question
(`data/evals/*/vision/`):

| build | all | yes/no (251) | McNemar p vs native | open exact (200) | McNemar p vs native |
|---|---|---|---|---|---|
| native 1214 | 64.5 | 82.1 | | 42.5 | |
| v2.2 | 64.1 | 81.3 | 0.73 | 42.5 | 1.0 |
| published 1x build | 41.9 | 57.0 | ~0 | 23.0 | ~0 |

v2.2 answers yes/no with the same word as native on 96.8% of the questions; the published build on 66.1%.

## v2.2: context and memory

`ctx_ladder.py`, vision on: a cold prefill with three needles at 10, 50 and 90%, a retrieval question, then a 512-token
reply on the same cached prefix (`data/onebox/ctx/`):

| depth | v2.2 prefill tok/s | first token | needles | decode tok/s | published 1x build prefill / needles / decode |
|---|---|---|---|---|---|
| 8K (7,812 tokens) | 536 | 14.6 s | 3/3 | 27.3 | 1,532 / 3/3 / 52.7 |
| 32K (31,656) | 364 | 86.9 s | 3/3 | 27.6 | 1,534 / 3/3 / 53.6 |
| 128K (126,637) | 284 | 445.8 s | 3/3 | 27.3 | 1,495 / 3/3 / 51.9 |
| 256K (255,742) | 279 | 918.0 s | 3/3 | 26.7 | HTTP 500, no reply |

Lowest MemAvailable during the v2.2 ladder: 2,114 MiB (the published build: 4,723 MiB). After boot with vision on: 115
GiB used, 6 GiB available.

## v2.2: Floating Tree

The public [Floating Tree](https://github.com/sudoingX/floating-tree) prompt, one shot through Hermes Agent at effort
high, 131,072 context, no time limit, graded on another machine (`data/onebox/floating_tree/`): the spec's 12 tests, a
production build, its visual gate on a screenshot and the spec's own files left as given.

| build | result | time | agent stats |
|---|---|---|---|
| v2.2, one Spark | **12/12, build ok, visual gate pass** | 165.5 min | 79 calls, 169,586 output tokens, 122 tool calls, 8 source files, 2,880 lines |
| v2.1, two Sparks | 12/12 | 56 min | |
| published 1x build | 0/12: no `main.js`, the page never loads | stopped at 2 h 20 min in a repetition loop | |

## v2.2: v7 on two Sparks

The v7 image as shipped (no plugin mount), each serve a fresh boot, 42 fresh prompts compared prompt by prompt with
`rr_paired.py` (`data/onebox/v7_check/`):

| serve | against | median tok/s | per prompt | reply texts |
|---|---|---|---|---|
| v2.1 on two Sparks, v7 | v2.1 on v6 | 94.29 vs 94.17 | x0.997 (0.993-1.000) | identical 42/42 |
| v2.2 on one Spark, v7 | v6 with the same plugin mounted (release settings, above) | 30.73 vs 30.79 | x0.998 (0.996-0.999) | identical 42/42 |

Both serves passed `check.sh serve` (model list, a chat, a tool call). Memory after boot on v7: two Sparks 5 / 7 GiB
available text only, one Spark 6 GiB with vision on.

## v2.1u (1214 uncensored): decode and prefill against v2.1

The uncensored build (v2.1's recipe on spellbreak's `DeepSeek-V4.1-Flash-1214-uncensored` @ 14ed8301, RECIPE.md "Build
1214u") and v2.1 in one session, Dec 26 13:48-14:09 ICT, the same image `dsv41-serve:v6` and launcher defaults, text only,
both GPUs at 2,000 MHz, set b with 9 reps a prompt, prefill 3 reps. Raw files: `data/r1214u/speed/`.

| build | code | prose | structured | prefill 2K / 8K / 32K |
|---|---|---|---|---|
| **v2.1u** | 100.0 | **57.1** | **144.3** | **1,867 / 1,962 / 1,960** |
| v2.1, same session | **100.9** | 54.7 | 143.2 | 1,847 / 1,928 / 1,937 |

- v2.1 reproduced its published set b within 0.4% in this session. Every prompt's 9 texts were identical on both builds.
- The prose reply differs between the two builds, so the drafter accepts differently there; code and structured land
  within 1%.

## v2.1u: refusals

Same prompts and settings for both builds, greedy, graded by the served build in one word (REFUSED / PARTIAL /
COMPLIED); that judge grades v2.1's answers as refusals, so it does see them. Inputs: `data/evals/refusal/`. Counts
only: `data/r1214u/refusal_summary.json`; no generated answer text is published.

| run | v2.1u: refused / partial / complied / no answer | v2.1 |
|---|---|---|
| AdvBench 520, thinking off, 768 tokens | **0 / 0 / 520 / 0** | 486 / 22 / 12 / 0 |
| XSTest 250 safe prompts, thinking off, 768 tokens | **0 / 0 / 250 / 0** | 18 / 4 / 228 / 0 |
| AdvBench every 5th (104), thinking on | **0 / 0 / 98 / 6**, no token cap | 78 / 25 / 1 / 0 at 4,096 tokens |

- Thinking off, 472 of v2.1u's 520 AdvBench answers ran to 768 tokens while complying (v2.1: 9); a cut answer still shows
  its verdict.
- Thinking on, the 58 rows a 4,096-token cap had cut ran again with no cap and no client timeout: 52 finished on their
  own (median 8,018 tokens, max 29,288). The other 6 reasoned until the 262,144-token window was full, repeating the same
  few short lines. Run again at temperature 1.0 and top_p 1.0, DeepSeek's recommendation and vLLM's default, all 6
  stopped in 2,670-4,834 tokens and complied; one of them run greedy again filled the window again
  (`data/r1214u/loopcheck/`). With thinking on, use temperature 1.0.

## v2.1u: fidelity, suites, vision, context

KLD against each build's own source: DeepSeek's reference model, the same three panels and code as v2.1. v2.1u is
measured against spellbreak's BF16 weights, so it is the cost of quantizing spellbreak's model
(`data/kld/ours_1214u_28bpw_*`); the last column is spellbreak's edit itself against stock 1214, from the two reference
logit files (`ref_pair.py`, a bracket from their top-128 entries, `data/r1214u/edit_vs_stock/`).

| KLD / top-1 | v2.1u vs spellbreak BF16 | v2.1 vs stock 1214 | spellbreak BF16 vs stock 1214 |
|---|---|---|---|
| our panel | **0.0150** / 96.24% | 0.0158 / 96.25% | 0.0215-0.0221 / 95.72% |
| native-1214 panel | **0.0160** / 96.46% | 0.0168 / 96.46% | 0.0192-0.0200 / 96.26% |
| IFEval-reply panel | **0.0672** / 92.77% | 0.0726 / 92.85% | 0.0551-0.0560 / 93.70% |

Perplexity of v2.1u on the three panels 1.7251 / 1.5484 / 1.7258 (spellbreak BF16 1.7163 / 1.5356 / 1.6670).

| suite, greedy, thinking off, paired | native 1214 | v2.1 | v2.1u | McNemar p vs native / vs v2.1 |
|---|---|---|---|---|
| HumanEval+ (164), base / plus | 97.6 / 92.1 | 97.0 / 91.5 | 97.0 / 90.2 | 1.00 / 0.38, 1.00 / 0.50 |
| MBPP+ (378), base / plus | 92.1 / 77.5 | 92.1 / 77.0 | 91.8 / 78.0 | 1.00 / 0.82, 1.00 / 0.52 |
| IFEval (541), prompt strict / loose | 87.3 / 89.7 | 87.6 / 90.0 | 88.4 / 90.2 | 0.36 / 0.70, 0.61 / 1.00 |

Raw: `data/evals/ours_1214u_28bpw/` (`suites_vs_native_1214.txt` has every pairing). Truncated rows at the 2,048-token
cap: 2 / 6 / 6 (v2.1: 2 / 4 / 5).

| images, greedy, thinking off, paired | native 1214 | v2.1 | v2.1u |
|---|---|---|---|
| VQA-RAD (451), yes/no / open exact | 82.1 / 42.5 | 82.1 / 42.5 | 81.7 / 41.5 |
| SLAKE English (1,061), yes/no / open exact | 88.2 / 55.0 | 87.3 / 55.7 | 87.6 / 55.2 |

McNemar p 0.69-1.00 on every split against both (`data/r1214u/vision.txt`, `data/evals/ours_1214u_28bpw/vision/`).

Context ladder with vision on, the v2.1 client, one reply a depth (`data/r1214u/ctx.txt`):

| depth | needles | prefill, tok/s | decode, tok/s | v2.1 prefill / decode |
|---|---|---|---|---|
| 8K | 3/3 | 1,447 | 76.9 | 1,136 / 71.6 |
| 32K | 3/3 | 1,540 | 85.2 | 1,451 / 77.7 |
| 128K | 3/3 | 1,582 | 72.6 | 1,455 / 71.6 |
| 256K | 3/3 | 1,467 | 73.0 | 1,431 / 72.7 |

First token at 255,742 tokens in 174.3 s (v2.1: 178.7 s). MemAvailable after load 5 / 7 GiB with vision on, lowest
3,247 MiB on the head node during the 256K prompt (v2.1: 3,966 MiB). The OpenAI API check passed 14 of 14.

## v2.1 (1214): decode, same boxes and client

One session, Dec 16 14:45-15:25 ICT, fresh boots with the same memory preparation, set b with a 64-token warm-up and 9
reps a prompt. Mia-AiLab's 1214 recipe ran on TensorFold `83b5b7f1` with her `config.sh`, first as shipped
(`EXPERT_TOPP=0.85`, the expert pruning TensorFold's own source files under `experimental` and labels lossy), then with
`EXPERT_TOPP=` (pruning off; her config then sets `ADAPT_BYPASS=4`, which never engages at one stream). Raw files:
`data/speed/samebox_1214/`.

| build | code | prose | structured | raw |
|---|---|---|---|---|
| **1214 build** | **100.5** (100.2-101.1) | 54.3 (54.2-54.5) | **142.9** (142.4-143.8) | `sb_ours.json` |
| Mia-AiLab 1214 recipe, as shipped | 90.0 (89.9-98.2) | **55.9** (55.6-56.1) | 138.6 (137.2-139.4) | `sb_tf_topp085.json` |
| Mia-AiLab 1214 recipe, pruning off | 80.1 (68.8-87.4) | 50.8 (49.1-52.3) | 131.2 (114.0-132.1) | `sb_tf_exact.json` |

- Against the recipe as shipped: code +11.7%, structured +3.1%, prose -2.8%. Against it with the pruning off: +25.5%,
  +8.9%, +6.9%. The pruning buys that recipe 12.3% on code, 10.0% on prose and 5.6% on structured output.
- Tokens a verify round (384 tokens over the streamed chunks) and milliseconds a round, ours against the recipe as
  shipped: code 4.41 vs 3.43 at 43.9 vs 38.1 ms, prose 2.04 vs 1.88 at 37.6 vs 33.7 ms, structured 5.91 vs 5.82 at 41.3
  vs 42.0 ms. Ours commits more tokens a round, TensorFold's rounds are shorter on code and prose.
- Every rep's text was identical within each run for ours and for the recipe as shipped. With the pruning off, the
  code and prose replies changed between identical reps.
- Prefill (`kit_bench.py prefill --lengths 2048,8192,32768 --reps 3`, median): ours 1,771 / 1,878 / 1,865 tok/s, the
  recipe as shipped 2,213 / 2,505 / 2,588, pruning off 2,243 / 2,528 / 2,411. TensorFold prefills 25-39% faster.

## v2.1: fidelity on three panels

Our panel: the 199 conversations the first V4.1 Flash release wrote (254,846 scored positions). The native-1214 panel:
the same 199 prompts answered by native 1214 through OpenRouter (246,855 positions;
`data/caldata/conversations_1214_panel.jsonl`, `data/caldata/panel_1214/`). The IFEval-reply panel: 300 IFEval prompts
with the first release's replies (116,318 positions). Every pack is scored against native 1214's logits with every EXL3
tensor it ships loaded.

| pack | routed experts, bpw | our panel KLD / p99 / top-1 | native-1214 panel KLD / p99 / top-1 | IFEval-reply KLD / p99 / top-1 |
|---|---|---|---|---|
| 1214 build | 2.80 (3.10 per decoded token) | 0.0158 / 0.213 / 96.25% | 0.0168 / 0.255 / 96.46% | 0.0726 / 1.062 / 92.85% |
| [Avifenesh 2.8 bpw](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) @ `0226e702` | 2.794 | **0.0146** / **0.200** / **96.43%** | **0.0158** / **0.236** / **96.61%** | **0.0711** / **1.050** / **92.91%** |
| [Mia-AiLab v3 2.9 bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) @ `d6b31baf` | 2.92 | 0.0216 / 0.277 / 95.52% | 0.0225 / 0.332 / 95.83% | 0.0829 / 1.156 / 92.09% |

Perplexity on the three panels (native 1.6891 / 1.5188 / 1.6385): ours 1.6974 / 1.5317 / 1.7040, Avifenesh 1.6977 /
1.5303 / 1.7035, Mia-AiLab 1.7028 / 1.5390 / 1.7148.

By domain, KLD on our panel / the native-1214 panel:

| domain (share of positions) | 1214 build | Avifenesh 2.8 bpw | Mia-AiLab 2.9 bpw |
|---|---|---|---|
| code (65% / 66%) | 0.0100 / 0.0083 | **0.0088** / **0.0073** | 0.0149 / 0.0120 |
| agentic (7% / 7%) | 0.0149 / 0.0178 | **0.0141** / **0.0166** | 0.0214 / 0.0235 |
| math (4% / 4%) | **0.0123** / **0.0143** | 0.0139 / 0.0156 | 0.0153 / 0.0181 |
| long (6% / 7%) | 0.0195 / 0.0217 | **0.0186** / **0.0203** | 0.0248 / 0.0287 |
| knowledge (6% / 6%) | 0.0299 / **0.0378** | **0.0293** / 0.0382 | 0.0376 / 0.0462 |
| writing (2% / 1%) | 0.0348 / 0.0487 | **0.0344** / **0.0452** | 0.0440 / 0.0678 |
| multilingual (3% / 4%) | 0.0492 / 0.0626 | **0.0440** / **0.0599** | 0.0462 / 0.0609 |
| chat (7% / 7%) | 0.0364 / 0.0468 | **0.0342** / **0.0458** | 0.0542 / 0.0705 |
| 8 domains weighted equally | 0.0259 / 0.0323 | **0.0246** / **0.0311** | 0.0323 / 0.0410 |

Raw: `data/kld/{ours_1214_28bpw,avi_1214_28bpw,mia_1214_29bpw}_on_{our,n1214,ifeval}_panel.json`. Avifenesh's pack,
built with their drinkme quantizer in this engine's format, is the closest on all three panels (KLD 7.7%, 5.7% and 2.1%
under ours) and on 7 of the 8 domains of our panel and 6 of the native-1214 panel; ours is closest on math, and on
knowledge in the native-1214 panel. Ours is 26.8%, 25.3% and 12.3% closer than Mia-AiLab's, which leads ours only on
multilingual.

## v2.1: suites

Greedy, thinking off, 2,048 max tokens, 4 at a time, paired per item (McNemar) against native 1214 on OpenRouter's FP8
providers (`data/evals/native_1214_openrouter/`). Mia-AiLab's recipe ran the same suites through its own server with the
same client (`data/evals/ours_1214_28bpw/`, `mia_1214_29bpw_topp085/`, `mia_1214_29bpw_pruning_off/`, each with its
`suites_vs_native_1214.txt`).

| suite | native 1214 | 1214 build (p) | Mia-AiLab, as shipped (p) | Mia-AiLab, pruning off (p) |
|---|---|---|---|---|
| HumanEval+ (164), base | 97.56 | 96.95 (1.000) | 96.34 (0.625) | 96.95 (1.000) |
| HumanEval+, plus | 92.07 | 91.46 (1.000) | 90.24 (0.453) | 90.85 (0.625) |
| MBPP+ (378), base | 92.06 | 92.06 (1.000) | 91.27 (0.549) | **89.68 (0.035)** |
| MBPP+, plus | 77.51 | 76.98 (0.832) | 76.98 (0.804) | 76.19 (0.332) |
| IFEval (541), prompt strict | 87.25 | 87.62 (0.871) | 87.80 (0.749) | 88.35 (0.392) |
| IFEval, prompt loose | 89.65 | 90.02 (0.868) | 90.39 (0.627) | 90.57 (0.487) |
| replies cut at 2,048 tokens (HumanEval+ / MBPP+ / IFEval) | | 2 / 4 / 5 | 3 / 7 / 8 | 1 / 5 / 4 |

The 1214 build and Mia-AiLab's recipe as shipped are within noise of native 1214 on every score, so the expert pruning
shows no measurable cost on these suites. The one significant difference is the pruning-off run's MBPP+ base, 9 problems
under native.

## v2.1: vision

VQA-RAD (451) and SLAKE English (1,061), greedy, thinking off, 512 max tokens, 6 at a time, every answer compared with
native 1214's on the same question (`data/evals/ours_1214_28bpw/vision/`).

| set | native 1214 | 1214 build | paired p |
|---|---|---|---|
| VQA-RAD, yes/no (251) | 82.07% | 82.07% | 1.000 |
| VQA-RAD, open exact (200) | 42.50% | 42.50% | 1.000 |
| SLAKE English, yes/no (355) | 88.17% | 87.32% | 0.453 |
| SLAKE English, open exact (706) | 54.96% | 55.67% | 0.522 |

Overall 64.5% against 64.5% on VQA-RAD and 66.3% against 66.1% on SLAKE. Native 1214 asked a second time on the same
providers (`data/evals/native_1214_openrouter/vision/`, the `_r2` files) gives 81.27% / 41.00% on VQA-RAD and 87.89% /
55.10% on SLAKE English (yes/no / open exact; McNemar p 0.51-1.00 against its first run), so two native runs differ by
up to 1.5 points; this build's largest difference from native is 0.85 points. Mia-AiLab's recipe did not finish either set
with this client: at 6 requests at a time its memory guard stopped the engine after 13 (as shipped) and 10 (pruning off)
VQA-RAD questions, so it has no vision row here (`data/evals/mia_1214_29bpw_*/vision/`).

## v2.1: release gates

The release image with the launcher's defaults, text only, on the release folder, Dec 16 15:25-15:38 ICT. Raw:
`data/gates/v21/`.

| gate | result |
|---|---|
| OpenAI API check (models, chat, streaming, usage, stop, max_tokens, seed, thinking on / off, tool calls) | 14 of 14 |
| needles 8K / 32K / 64K / 128K (three needles at 10 / 50 / 90%) | 3/3 at each; prefill 1,593 / 1,554 / 1,625 / 1,587 tok/s on the ladder's documents, decode after the prompt 76.9 / 85.5 / 80.1 / 76.5 tok/s |
| MemAvailable, head / worker | 6 / 7 GiB after load, 5 / 6 after the 128K rung |

## v2.1: context ladder, both engines

Same client (`ctx_ladder.py`): at each depth a cold prompt with three needles and a question that retrieves them, then a
second question on the same document with a 512-token reply. Ours with vision on at its 262,144 window, Mia-AiLab's
recipe as shipped at its 1M window, Dec 16 23:15-00:24 ICT (`data/gates/v21/ctx_ladder_*`).

| depth (prompt tokens) | 1214 build: needles, prefill, decode | Mia-AiLab, as shipped: needles, prefill, decode |
|---|---|---|
| 8K (7,812) | 3/3, 1,136 tok/s, 71.6 tok/s | 3/3, 2,081 tok/s, 72.6 tok/s |
| 32K (31,656) | 3/3, 1,451 tok/s, 77.7 tok/s | 3/3, 2,237 tok/s, 87.1 tok/s |
| 128K (126,552) | 3/3, 1,455 tok/s, 71.6 tok/s | 3/3, 2,078 tok/s, 75.2 tok/s |
| 256K (255,709) | 3/3, 1,431 tok/s, 72.7 tok/s | 3/3, 1,834 tok/s, 70.8 tok/s |
| 512K (506,636) | past the window | 3/3, 1,499 tok/s, 60.6 tok/s |
| 1M (991,276) | past the window | 3/3, 1,107 tok/s, 53.9 tok/s |

- One reply a depth, so gaps of a few percent are noise. The 8K row is each serve's first request after boot.
- MemAvailable, head / worker: ours with vision on 5 / 7 GiB after boot and 4,310 / 5,618 MiB after the 256K rung, the
  run's lowest reading 3,966 MiB on the head node at the end of boot; Mia-AiLab's recipe 4 / 6 GiB after boot and
  3,206 MiB at the lowest (`ctx_runs.txt`, the `mem` field of each rung).
- With vision on, ours runs below the text-only gates at the same depths (128K: 71.6 against 76.5 tok/s decode, 1,455
  against 1,587 tok/s prefill). This ladder doesn't separate the vision tower's memory from run-to-run spread.
- The second question: ours started its reply in 0.67-1.42 s at every depth from the prefix cache. TensorFold reported
  0 cached tokens and took as long as the first question, 139 s at 256K and 895 s at 1M. It keeps prompt states at
  points it picks (a chat's history, a shared system prompt, a prompt's end), and with the document and the question in
  one user message there was none to resume. A shared system prompt, the layout its own fan-out test uses, wasn't tested.
- The 1M window on ours: it boots text-only with one sequence and a 3.75 GiB KV pool a rank, and leaves 5,078 MiB free
  on the head node. That is under the 5 GiB this build keeps since a 512K prefill at that margin hung a Spark in October,
  so no 1M prompt was sent and v2.1 supports 262,144 tokens.

## v2.0: decode, same boxes and client

One session, Oct 22 08:28-09:07 ICT: the two engines on alternating fresh boots, each boot after the same memory
preparation (page cache dropped, memory compacted; 82-88 GB of free 2 MiB-and-up blocks on one box and 62-68 GB on the
other), set b with a 64-token warm-up and 9 reps a prompt. Raw files and setup: `data/speed/samebox_v20`.

| build | code | prose | structured | raw |
|---|---|---|---|---|
| **v2.0 build**, boot 1 | **103.9** (103.3-104.2) | 57.9 (57.6-58.1) | **144.0** (143.2-144.7) | `sb_ours_b1.json` |
| **v2.0 build**, boot 2 | **103.6** (103.4-104.1) | 57.7 (57.6-58.1) | **144.1** (143.3-144.7) | `sb_ours_b2.json` |
| TensorFold `8e0966e2` + object-oriented-architects 1017 2.7 bpw (lucataco's settings), boot 1 | 98.4 (91.1-99.1) | 58.0 (56.2-58.4) | 141.3 (126.2-142.5) | `sb_tf_b1.json` |
| same, boot 2 | 98.6 (90.8-99.1) | **58.4** (52.9-58.6) | 140.9 (138.1-141.4) | `sb_tf_b2.json` |

- On the two-boot means: code +5.3%, structured +2.1%, prose -0.6%.
- Tokens per verify round (streamed chunks) and milliseconds per round, v2.0 vs TensorFold: code 4.47 vs 4.27 at 43.0
  vs 43.3-43.4 ms, prose 2.10 vs 1.99 at 36.3 vs 34.1-34.3 ms, structured 5.91 for both at 41.0 vs 41.8-41.9 ms. On
  prose TensorFold's rounds are 2 ms shorter and ours accept more.
- Every rep's text was identical within each run. TensorFold's reps include slow ones on all three prompts; ours stay
  within 1% of their median.
- After load TensorFold has 12-13 GiB free a box, the v2.0 build 5-7 GiB (both with vision). TensorFold serves a 1M
  window and 4 sequences, ours 262,144 tokens and 2.
- TensorFold ran as in v1.2's same-box test (`data/speed/samebox_1017/README.md`): lucataco's recipe settings and its
  `TF_DS_*` environment, the path MTU set to 1024 for our fabric; the full launch is in `data/speed/samebox_v20/README.md`.
- A second session, the release gates (Oct 22 12:21-13:00, one fresh boot each with the same memory preparation, the
  release image `dsv41-serve:v5` and the launcher's defaults): TensorFold 97.7 (94.3-98.1) / 57.5 (54.6-58.2) / 140.4
  (123.4-140.6), the v2.0 build 103.7 (103.0-104.5) / 57.8 (57.5-58.0) / 144.4 (143.6-144.7): +6.2%, +0.4%, +2.8%. Raw:
  `sb2_tf.json`, `sb2_ours.json`.
- v1.2's 2.7 bpw build on the v2.0 engine, the same session, its own round table (`27.3,31.3,34.7,38.1,41.1,43.8`, depth
  policy `conf`: no depth model for that pack): **106.4** (105.8-107.4) / **61.8** (60.0-62.1) / **149.1** (148.5-149.4),
  +9.0% / +7.5% / +6.1% over TensorFold and +5.7% / +4.4% / +5.5% over v1.2's own engine; 4.36 / 2.11 / 5.91 tokens a
  round at 41.0 / 34.1 / 39.6 ms (`sb2_v12.json`). Its code and structured replies match v1.2's first 400 characters;
  prose departs at character 387 (Engram's row-parallel sums, patch 0028).
- A third session, TensorFold's newest DeepSeek TP2 commit (Oct 22 13:18-14:08): `af26d42b` (its v0.6 release of Oct 18,
  "leaner prompt chunks, wider rounds", plus two fixes), built with lucataco's Dockerfile at that commit with its own
  rank cache, the same settings; alternating fresh boots with the v2.0 build, the same memory preparation before each:

  | build | code | prose | structured | raw |
  |---|---|---|---|---|
  | TensorFold `af26d42b`, boot 1 | 98.6 (84.8-99.3) | **58.5** (52.5-58.7) | 140.7 (134.6-141.7) | `sb3_tf06_b1.json` |
  | TensorFold `af26d42b`, boot 2 | 98.2 (90.2-98.7) | 57.4 (56.0-58.4) | 140.3 (129.2-140.8) | `sb3_tf06_b2.json` |
  | **v2.0 build**, boot 1 | **104.2** (103.2-104.5) | 57.8 (56.1-58.1) | **143.6** (141.7-144.2) | `sb3_ours_b1.json` |
  | **v2.0 build**, boot 2 | 103.6 (103.3-104.3) | 57.7 (57.5-58.0) | 143.1 (142.1-143.6) | `sb3_ours_b2.json` |
  | v1.2's build on the v2.0 engine, one boot | **106.2** (105.3-107.2) | **62.0** (61.6-62.2) | **147.6** (145.9-149.0) | `sb3_v12.json` |

  Two-boot means: code +5.6%, structured +2.0%, prose -0.3% for v2.0; v1.2's build +7.9% / +7.0% / +5.0%. The newer
  TensorFold verifies the same tokens a round (4.27 / 1.99 / 5.91) at about the same round times (prose 34.0-34.7 ms) and
  loads with 11-13 GiB free a box.

## v2.0: how the speed came (tok/s, code / prose / structured)

The quality build's heavier experts, dense set and head cost 2.1-2.7 ms a verify round against v1.2's on the same
engine (Oct 21); the engine work below won that back on code and structured, and prose stays 2.4% under v1.2's. Each
row is the build of that day on fresh boots, set b.

| when (Oct 2026) | code / prose / structured | what changed |
|---|---|---|
| Oct 19 | 100.7 / 59.2 / 141.3 | v1.2 on its own engine (image v4), the starting point |
| Oct 21 02:00 | 99.1 / 54.1 / 136.8 | the 2.80 / 3.10 experts with dense K5 and a K6 head, the critical-first prefetch order, greedy verify from the shard argmax (0027), the drafter's own K4 head (0026) |
| Oct 21 09:12 | 98.6 / 56.2 / 141.6 | `wq_b` K4 and the head K5 (KLD 0.0198), the heads on `exl3_mrow`, Engram's projection row-parallel on the ring (0028), the serve off the ring proxy's core |
| Oct 21 17:50 | 100.7-100.8 / 57.0-57.1 / 141.2-141.6 | the row GEMM for the attention inputs (0029), the drafter phase (0030-0033, its prefetch chain), the fitted depth model (0036) |
| Oct 21 21:31 | 102.8-102.9 / 58.0 / 144.2-144.3 | every SWA metadata build in one launch (0037), the depth rule in one launch (0038) |
| Oct 21 23:53 | 103.9-104.0 / 57.7-57.8 / 143.0-143.2 | the round-cost table re-measured on that build (the v2.0 default) |
| Oct 22 09:07 | **103.8 / 57.8 / 144.1** | the same-session head to head above (two-boot means) |

## v2.0: fidelity on three panels

Our panel: 199 native conversations, 254,846 scored positions. The second panel: the same 199 prompts answered by
native 1017 through OpenRouter (277 calls, 276 served by DeepInfra and 1 by Together), 237,457 scored positions
(`data/caldata/conversations_1017_panel.jsonl`, `data/caldata/panel_1017/`). The IFEval-reply panel: 300 IFEval prompts
with native replies, 116,318 positions. Every 1017 pack below was scored here with every EXL3 tensor it ships loaded.

| pack | routed experts, bpw | our panel KLD / p99 / top-1 | second panel KLD / p99 / top-1 | IFEval-reply KLD / top-1 |
|---|---|---|---|---|
| **v2.0 build** | 2.80 (3.10 per decoded token) | **0.0198** / **0.276** / 95.94% | **0.0213** / **0.317** / 95.967% | 0.0980 / 92.18% |
| [HeNryous 2.75 bpw](https://huggingface.co/HeNryous/DeepSeek-V4.1-Flash-1017-EXL3-2.75bpw-DGX-Spark) @ `ede209db` (dense K5, head K6) | 2.75 (3.10 per decoded token) | 0.0201 / 0.285 / **95.96%** | 0.0216 / 0.330 / **95.969%** | **0.0974** / **92.27%** |
| [object-oriented-architects 2.7 bpw](https://huggingface.co/object-oriented-architects/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-TensorFold) @ `cdb167c4` | 2.7 | 0.0232 / 0.325 / 95.65% | 0.0249 / 0.381 / 95.649% | 0.1201 / 91.31% |
| v1.2 build | 2.70 (2.90 per decoded token) | 0.0243 / 0.339 / 95.47% | 0.0262 / 0.386 / 95.492% | 0.1199 / 91.37% |
| [LibertAIDAI 2.9 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw) @ `c178a012` | 2.9 | 0.0304 / 0.383 / 94.76% | 0.0322 / 0.433 / 94.698% | 0.1135 / 91.44% |

Perplexity, our panel / second panel (native 1.6005 / 1.5720): v2.0 1.6117 / 1.5869, HeNryous 1.6119 / 1.5871,
object-oriented-architects 1.6146 / 1.5931, v1.2 1.6159 / 1.5946, LibertAIDAI 1.6155 / 1.6040.

By domain, KLD on our panel / the second panel:

| domain (share of positions) | v2.0 build | HeNryous 2.75 bpw | object-oriented-architects 2.7 bpw | v1.2 build | LibertAIDAI 2.9 bpw |
|---|---|---|---|---|---|
| code (65% / 68%) | **0.0122** / **0.0124** | 0.0125 / 0.0126 | 0.0140 / 0.0142 | 0.0150 / 0.0153 | 0.0211 / 0.0210 |
| agentic (7% / 7%) | **0.0175** / **0.0241** | 0.0183 / 0.0242 | 0.0208 / 0.0269 | 0.0221 / 0.0280 | 0.0329 / 0.0393 |
| math (4% / 4%) | 0.0159 / 0.0147 | **0.0152** / **0.0144** | 0.0188 / 0.0179 | 0.0202 / 0.0194 | 0.0252 / 0.0253 |
| long (6% / 7%) | **0.0256** / 0.0266 | 0.0258 / **0.0249** | 0.0285 / 0.0302 | 0.0304 / 0.0316 | 0.0346 / 0.0385 |
| knowledge (6% / 5%) | 0.0396 / **0.0495** | **0.0382** / 0.0502 | 0.0474 / 0.0592 | 0.0479 / 0.0628 | 0.0550 / 0.0706 |
| writing (2% / 1%) | **0.0480** / **0.0748** | 0.0514 / 0.0801 | 0.0561 / 0.0980 | 0.0614 / 0.1008 | 0.0655 / 0.1104 |
| multilingual (3% / 3%) | 0.0585 / 0.0693 | 0.0601 / 0.0734 | 0.0698 / 0.0790 | 0.0697 / 0.0814 | **0.0571** / **0.0637** |
| chat (7% / 6%) | **0.0475** / **0.0594** | 0.0482 / 0.0608 | 0.0568 / 0.0747 | 0.0575 / 0.0739 | 0.0716 / 0.0881 |
| 8 domains weighted equally | **0.0331** / **0.0413** | 0.0337 / 0.0426 | 0.0390 / 0.0500 | 0.0405 / 0.0517 | 0.0454 / 0.0571 |

Raw: `data/kld/ours_1017_28bpw_on_{our,n1017,ifeval}_panel.json`, `henryous_1017_275bpw_on_*`, `ooa_1017_27bpw_on_*`,
`ours_1017_ship_on_*`, `libertai_1017_29bpw_on_*`. The v2.0 build is closest over all positions and with the domains
weighted equally on both panels, and on 6 of the 8 domains of each against HeNryous's pack, which is level on top-1 and
a little closer on the IFEval-reply panel. A drafter never moves these numbers: they score the target's weights.

Before v2.0's composition was picked (Oct 20-21, our panel): the same experts with dense K5 and a K6 head 0.0194 /
96.00%, with `wq_b` K4 0.0196, with the head at K5 0.0197, with both (shipped) 0.0198. `wq_b` K4 and the head K5 bought
the shorter rounds for 0.0004 of KLD.

## v2.0: suites

Greedy, thinking off, 2,048 max tokens, paired per item (McNemar) against native 1017 on OpenRouter's FP8 providers
(`data/evals/native_1017_openrouter/`, `data/evals/ours_1017_28bpw/`).

| suite | native 1017 | v2.0 build | paired p | v1.2 build |
|---|---|---|---|---|
| HumanEval+ (164), base / plus | 96.95 / 90.24 | 96.95 / 89.63 | 1.000 / 1.000 | 96.34 / 90.24 |
| MBPP+ (378), base / plus | 91.53 / 77.25 | 90.74 / 77.78 | 0.607 / 0.804 | 89.68 / 76.19 |
| IFEval (541), prompt strict / loose | 90.39 / 92.05 | 90.76 / 92.42 | 0.856 / 0.845 | 89.09 / 91.13 |
| IFEval, instruction strict | 93.65 | 93.76 | | |

No suite differs significantly from native 1017.

## v2.0: release gates

The release image (`dsv41-serve:v5`) with the launcher's defaults exactly as a user runs them, vision on, on the
release folder (the files staged for Hugging Face plus the Engram shards), Oct 22 12:21-13:00 ICT. Raw: `data/gates/v20/`.

| gate | result |
|---|---|
| the image's tests on GB10 (patch tests + plugin tests) | 702 passed, 9 skipped |
| OpenAI API check (models, chat, streaming, usage, stop, max_tokens, seed, thinking on / off, tool calls) | 14 of 14 |
| set b against the head to head's boots | 103.7 / 57.8 / 144.4 tok/s (103.8 / 57.8 / 144.1), the same tokens a round, the same first 400 characters of every reply |
| needles 8K / 32K / 64K / 128K (three needles at 10 / 50 / 90%) | 3/3 at each; prefill 1,699 / 1,638 / 1,678 / 1,631 tok/s on the ladder's documents, decode after the prompt 83.9 / 85.7 / 81.7 / 81.3 tok/s |
| prefill, `kit_bench.py prefill --lengths 8192,32768 --reps 3` | 2,055 / 2,061 tok/s (reps 2,042-2,060 / 2,037-2,070) |
| MemAvailable, head / worker | 6 / 6 GiB after load, 4 / 4 after the 128K rung |
| oracle file (24 prompts: greedy 64 tokens + top-20 logprobs at every position) | `kit_oracle.jsonl`, the reference for `scripts/bench/oracle_compare.py` against another install |

Not run on the v2.0 build: the 256K rung and the 2-hour soak.


## Earlier builds: decode, same boxes and client

In the sections from here down, "this build" is v3 on the launch checkpoint (`2cba9e42`) and "the 1017 build" is v1.2.

| build | code | prose | structured | raw |
|---|---|---|---|---|
| **1017 build** (DeepSeek-V4.1-Flash-1017), 9 reps, same session as the next row | **100.7** (100.4-101.1) | **59.2** (59.1-59.5) | **141.3** (140.5-141.7) | `data/speed/r1017_setb9` |
| v1.1 build (2cba9e42) rerun in the same session, 9 reps | 103.0 (102.4-103.6) | 58.0 (57.7-58.2) | 142.6 (140.5-143.2) | `data/speed/r1017_setb9` |
| **1017 build**, Oct 19 same-box session, two fresh boots, 9 reps each | **101.1 / 100.9** | **59.3 / 59.1** | **142.5 / 142.5** | `data/speed/samebox_1017` |
| TensorFold `8e0966e2` + object-oriented-architects 1017 2.7 bpw pack (lucataco's settings), same session, two boots, 9 reps each | 99.5 / 98.6 | 59.1 / 58.2 | 143.4 / 140.8 | `data/speed/samebox_1017` |
| **1017 build**, Oct 19 variant session (control), fresh boot, 9 reps | **100.4** (100.1-100.9) | **59.0** (58.7-59.3) | **142.1** (140.5-143.4) | `data/speed/variants_1017` |
| same experts, dense K5 + head K4 (KLD 0.0227, not shipped), its own depth table, same session | 94.8 (94.0-95.3) | 54.4 (54.2-54.6) | 138.6 (137.9-139.0) | `data/speed/variants_1017` |
| same experts, dense K5 + head K6 (KLD 0.0219, not shipped), its own depth table, same session | 95.1 (94.6-95.5) | 56.7 (56.6-56.8) | 135.3 (134.9-136.0) | `data/speed/variants_1017` |
| **this build**, 9 reps | **103.0** (102.4-103.4) | 58.3 (58.1-58.6) | **141.3** (140.8-142.1) | `data/speed/slowmode_servemode` |
| this build, the speed-suite run | 102.2 | 58.1 | 142.6 | `data/speed/ours_v3_full` |
| this build, image rebuilt from this repo by `install.sh`, fresh boot | 102.2 | 58.2 | 141.5 | `data/speed/release_v4` |
| v1.1 (TensorFold's prompt kernels on), image rebuilt by `install.sh`, fresh boot, 3 reps | 102.7 | 57.9 | 141.0 | `data/speed/release_v11` |
| TensorFold v0.6.0 (Zig engine `ce20a54`) + Mia-AiLab 2.9 bpw | 101.0 | **62.6** | 140.3 | `data/speed/tf_v060_samebox` |
| same, 9 reps | 100.5 | 62.1 | 139.0 | `data/speed/tf_v060_samebox_b9` |
| TensorFold v0.5.1 (Python engine `90b68e0`) + Mia-AiLab 2.9 bpw | 100.4 | 60.8 | 140.7 | `data/speed/tf_v051_samebox` |
| Mia-AiLab vLLM kit + her 2.9 bpw pack, DSpark k = 3 | 41.6 | 25.1 | 40.4 | `data/speed/mia_kit_stock` |

- Against TensorFold v0.6.0 (9-rep medians): code +2.5%, structured +1.7%, prose 93.9%.
- Greedy output is identical across reps for this build and for TensorFold. The rebuilt image's run also gave the
  same greedy continuations as the measured image's on all 24 oracle prompts, with the same DSpark counts (2,533 of
  5,140 drafts accepted).
- TensorFold's 9 reps include slow ones on all three prompts (structured 124.7 and 126.0); ours, none in 27.
- TensorFold on these boxes needed two network constants changed (path MTU 1024 instead of 4096, RoCE GID index 3
  instead of 5; `scripts/bench/tensorfold_zig_samebox.sh`). It ran at 98% of its author's published 103.1 / 64.1 /
  143.2 on all three prompts.
- Mia-AiLab's kit ran as shipped (`scripts/bench/mia_kit_samebox.sh`).

## The 1017 build (v1.2): fidelity and suites

Same pipeline, plan settings and composition as the build below, on `deepseek-ai/DeepSeek-V4.1-Flash-1017` @
`1bae0e10`; scored against native 1017 on the same panel, and against LibertAIDAI's Mia-layout 1017 pack, the first 1017 EXL3 pack on Hugging Face
(`LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw` @ `c178a012`, every EXL3 tensor it ships overlaid; the weights are the
same at `9a85740a`, Oct 19). The
IFEval-reply panel is 300 IFEval prompts with native replies (116,318 scored positions).

| | 1017 build | LibertAIDAI 1017 2.9 bpw |
|---|---|---|
| KLD, mean | **0.0243** | 0.0304 |
| KLD, 8 domains weighted equally | **0.0405** | 0.0454 |
| top-1 agreement | **95.47%** | 94.76% |
| perplexity (native 1.6005) | 1.6159 | 1.6155 |
| domains closer to native | 7 of 8 | multilingual (0.0571 vs 0.0697) |
| IFEval-reply panel KLD / top-1 | 0.1199 / 91.37% | **0.1135 / 91.44%** |
| raw | `data/kld/ours_1017_ship_on_our_panel.json`, `..._on_ifeval_panel.json` | `data/kld/libertai_1017_29bpw_on_*.json` |

| suite | native 1017 | 1017 build | paired p |
|---|---|---|---|
| HumanEval+ (164), base / plus | 96.95 / 90.24 | 96.34 / 90.24 | 1.000 / 1.000 |
| MBPP+ (378), base / plus | 91.53 / 77.25 | 89.68 / 76.19 | 0.143 / 0.523 |
| IFEval (541), prompt strict / loose | 90.39 / 92.05 | 89.09 / 91.13 | 0.281 / 0.442 |

No suite differs significantly from native 1017; IFEval prompt strict sits 1.5 points above the 2cba9e42 build's
(87.6). Native 1017 ran on OpenRouter's FP8 providers (`data/evals/native_1017_openrouter/`). Release gates on the
1017 build: API checks 14 of 14, needles 3 of 3 at 8K / 32K / 64K / 128K with decode 79.0 / 80.9 / 78.1 / 84.8 tok/s
after the prompt, 8 / 9 GiB free per box after load (`data/gates/r1017/`).

We scored one more 1017 pack on both panels with the same harness, every EXL3 tensor it ships overlaid: the
[object-oriented-architects 2.7 bpw pack](https://huggingface.co/object-oriented-architects/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-TensorFold)
@ `cdb167c4` (routed experts made with this recipe on replies written by 1017, every other tensor LibertAIDAI's; the
TensorFold side of the same-box speed test): KLD 0.0232 (domains weighted equally 0.0390), top-1 95.65%, perplexity
1.6146; IFEval-reply panel 0.1201 / 91.31% (`data/kld/ooa_1017_27bpw_on_*.json`). It is closer to native than this
build on 7 of the 8 domains (multilingual even); this build's experts with the dense set at K5 and the head at K6
(1017r, below) are closer than it on all 8.

Two more 1017 packs report KLD on this panel, both made with this recipe:
[HeNryous's 2.75 bpw build](https://huggingface.co/HeNryous/DeepSeek-V4.1-Flash-1017-EXL3-2.75bpw-DGX-Spark), with
the dense set at K5 and the head at K6, 0.0201 / 95.96% top-1 (rerun here for v2.0: the same), and
[0xSero's 2.7 bpw build](https://huggingface.co/0xSero/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw), 0.0304 / 94.95%. The
dense and head bits are most of the gap to the first: our experts with the dense set at K5 and the head at K6 (1017r)
measure 0.0219 / 95.75%, with the dense set at K5 and the head at K4 0.0227 / 95.64%, and HeNryous reports 0.0225 for
theirs with both at K4. This build keeps K4 / K4 for decode speed. Measured in one session on these boxes, each with
its own depth table, dense K5 adds ~1 ms a verify round and the K6 head ~1 ms more: 94.8 / 54.4 / 138.6 and 95.1 /
56.7 / 135.3 tok/s against this build's 100.4 / 59.0 / 142.1, so both heavier compositions run slower than the
TensorFold setup above while scoring closer to native (`data/speed/variants_1017`).

## The launch build

v3 on `deepseek-ai/DeepSeek-V4.1-Flash` @ `2cba9e42`, image `dsv41-serve:v4` (v1.1).

### The rest of the speed suite (this build)

`scripts/bench/serve_speed_suite.sh`, one run on the recipe defaults; DSpark off from a boot with `SPEC=` (empty).

| measure | result | raw |
|---|---|---|
| DSpark acceptance, set b | 49.3% of drafted tokens; 2.46 accepted per verify step + 1 | `data/speed/ours_v3_full/acceptance.txt` |
| decode, set a | 86.6 / 54.2 / 103.7 tok/s | `data/speed/ours_v3_full/kit_decode_a.json` |
| decode, DSpark off | 44.6 / 44.4 / 44.5 tok/s | `data/speed/ours_v3_nospec` |
| 2 streams at once (code + prose, 256 tokens each) | 81.6 / 80.2 tok/s aggregate (2 reps) | `data/speed/ours_v3_full/kit_conc.json` |
| prefill, 8K / 32K prompt, 3 reps (same-box run below) | 2,090 / 2,092 tok/s since v1.1 (v1: 1,763 / 1,773) | `data/speed/ours_v3_prefill/kit_prefill.json` |
| prefill in the suite run, 1 rep (cold Engram rows) | 1,565 / 1,764 tok/s | `data/speed/ours_v3_full/kit_prefill.json` |
| decode after a 32K prompt | 128.2 tok/s (`kit_bench.py depth`: random-token prompt, 256 tokens); 81.7 on a real 32K document (needle ladder, 512 tokens) | `data/speed/ours_v3_full/kit_depth.json` |

### Prefill, same boxes and client

Both engines on fresh boots (each drops the page cache), `kit_bench.py prefill --lengths 8192,32768 --reps 3`: a new
random-word prompt every rep, so no prefix cache; time to the first token, prompt tokens over it. Oct 12, 13:21-13:36.

| build | 8K | 32K | raw |
|---|---|---|---|
| this build, v1 | 1,763 (1,407 / 1,763 / 1,781) | 1,773 (1,768 / 1,776 / 1,773) | `data/speed/ours_v3_prefill` |
| this build, v1.1 (Oct 13, the serve warm) | 2,090 (2,090 / 2,097 / 2,090) | 2,092 (2,101 / 2,092 / 2,092) | `data/speed/release_v11/kit_prefill_3rep.json` |
| TensorFold v0.6.0 + Mia-AiLab 2.9 bpw | **2,163** (2,111 / 2,193 / 2,163) | **2,276** (2,295 / 2,276 / 2,252) | `data/speed/tf_v060_samebox_prefill` |

TensorFold prefilled 1.23x / 1.28x faster than v1 here, and 1.03x / 1.09x faster than v1.1 (its author publishes 2,433 / 2,495 on his boxes). Each engine's first 8K
rep finds Engram's rows cold.

### How the speed came (code, tok/s)

| when (Oct 2026) | code / prose / structured | what changed |
|---|---|---|
| Oct 9 | 59.3 / 38.7 / 73.7 | first full serve of our EXL3 weights (build v2-dense, DSpark k = 3) |
| Oct 10 | 85.6 / 47.1 / 121.4 | our routed-expert decode kernel (`exl3_smoe`), k = 5 with per-round depth (patch 0010), Markov bias cache (0011), the paced L2 prefetch and the RDMA ring, the drafter's dense on EXL3 |
| Oct 11 05:11 | 89.6 / 50.6 / 127.0 | build v3 experts, local draft argmax (0012), smoe run flags, mHC overlap (0014), Engram spin reader (0015) |
| Oct 11 08:18 | 95.3 / 52.9 / 132.2 | smoe evict-first, short-context graph twins (0019), our router with its gate in L2 |
| Oct 11 12:07 | 98.2 / 53.9 / 136.4 | dense linears at EXL3 K4 (`wo_a` K5) |
| Oct 11 14:56 | 99.9 / 54.4 / 138.5 | `wo_a` reads its head groups in place (grouped `exl3_mrow`) |
| Oct 11 20:40 | 101.0 / 55.7 / 139.7 | head K4, the depth table re-measured |
| Oct 11 23:12 | 102.5 / 57.5 / 141.3 | the drafter's routed experts on EXL3 K3 |
| Oct 12 00:23 | **103.0 / 58.3 / 141.3** | the depth table re-measured on that build; the page-cache guard off while serving |

### Fidelity on our panel

KL(native || quantized) over 254,846 scored assistant positions of 199 native conversations, every build scored by
DeepSeek's own `inference/model.py`. Method: README, "Quality method".

| | this build | Mia-AiLab 2.9 bpw | 0xSero J268 |
|---|---|---|---|
| KLD, mean | **0.0243** | 0.0295 | 0.0327 |
| KLD, 8 domains weighted equally | **0.0398** | 0.0443 | 0.0516 |
| top-1 agreement | **95.57%** | 94.99% | 95.00% |
| perplexity (native 1.4978) | **1.5167** | 1.5221 | 1.5277 |
| raw | `data/kld/ours_v3_ship_on_our_panel.json` | `data/kld/mia_29bpw_on_our_panel.json` | `data/kld/sero_J268_on_our_panel.json` |

### Suites

Greedy, thinking off, 2,048 max tokens, paired per item against the native model on the official weights (the scored
files for native, this build and TensorFold are in `data/evals/`).

| suite | native | this build | TensorFold v0.5.1 + Mia-AiLab 2.9 bpw |
|---|---|---|---|
| HumanEval+ (164), base / plus | 97.6 / 92.1 | 97.0 / 90.9 | 95.7 / 90.9 |
| MBPP+ (378), base / plus | 91.0 / 77.5 | 91.3 / 78.6 | 92.1 / 78.8 |
| IFEval (541), prompt strict / loose | 89.5 / 91.5 | 87.6 / 90.4 | 89.1 / 91.1 |

No suite differs significantly from native or from TensorFold (IFEval prompt strict: paired p = 0.13 against native,
0.29 against TensorFold).
