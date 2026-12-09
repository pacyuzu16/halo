# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, openrouter
- Team lead: @pacyuzu16
- Branch of the public fork that holds the final code: work
- Writeup: https://huggingface.co/spaces/pacyuzu/kinyamath
- Post on X: https://x.com/tfisrw/status/2130686468804755811

## What changed and why

Kinyarwanda-speaking pupils learn math in Kinyarwanda, but the base model solves few Kinyarwanda word problems and
rarely answers in Kinyarwanda. We translated GSM8K's training questions and worked solutions with NLLB-200
(`scripts/kinyamath/translate_nllb.py`). A translation was kept only if it preserves every number and scores as
Kinyarwanda. Halo gains a `language` reward term (`halo/rewards/graders/language.py`) that scores how much of a reply
is in a target language. It filters the data, scores the eval, and prices GRPO rollouts.

We also translated MetaMathQA's rewordings of the same training questions (`scripts/kinyamath/build_rephrased.py`),
which doubles the Kinyarwanda worked solutions and shows each problem in more than one wording.

Training has two stages. Stage 1 is Halo SFT (`examples/sft/qwen3/qwen3-4b-kinyamath-sft.yaml`, 2 epochs) on the
Kinyarwanda rows mixed with English GSM8K rows. Without English rows our first model scored 0.082 on English GSM8K;
with them, 0.82. Stage 2 is online GRPO
(`examples/grpo/online/qwen3/online-grpo-qwen3-4b-kinyamath.yaml`): 300 steps, reward = correct answer + 0.5 x
Kinyarwanda score. It ran on Modal with Halo's patched vLLM server on one H100 and the trainer on another, weights
synced over NCCL (`scripts/kinyamath/online_grpo_modal.py`).

Every setting was chosen on a separate validation set: 223 GSM8K training questions that never reached training,
translated by Gemini through OpenRouter (`scripts/kinyamath/build_validation.py`). The test sets were scored once, on
the chosen model. The steps on validation are in the manifest's `notes`.

## Result

AfriMGSM-kin accuracy, mean of 3 seeds: 0.032 for the base model and 0.436 for ours. The 250 Kinyarwanda test problems
were never used in training. The box must match the reference. Sampling: seeds 0, 1 and 2, temperature 0.7, top_p 0.95,
at most 1024 new tokens, training seed 42, H100.

- AfriMGSM-kin, correct and written in Kinyarwanda: 0.016 → 0.436
- AfriMGSM-kin, share of replies in Kinyarwanda: 0.203 → 0.977
- AfriMGSM-kin, mean reply tokens: 854 → 174
- fresh Rwandan-context problems (fresh:2026:300), accuracy: 0.29 → 0.98
- fresh Rwandan-context problems (fresh:2026:300), correct and in Kinyarwanda: 0.211 → 0.964
- English GSM8K test, first 500 problems, English prompt (regression check): 0.904 → 0.82

## How to reproduce

Stage 1, SFT (one H100, about 11 minutes):

```bash
python scripts/training/sft.py examples/sft/qwen3/qwen3-4b-kinyamath-sft.yaml --report_to=none --output_dir=/tmp/kinyamath-sft
```

Stage 2, online GRPO from the published stage-1 model (two H100s on Modal; step 300 is the submitted model):

```bash
python -m modal run scripts/kinyamath/online_grpo_modal.py --name ogrpo --config examples/grpo/online/qwen3/online-grpo-qwen3-4b-kinyamath.yaml
```

Score a model with `python scripts/kinyamath/evaluate.py --model <model> --output results/<name>`; add
`--data gsm8k-en --limit 500` and the English prompt from `scripts/kinyamath/task.yaml` for the English check.

## What it builds on

facebook/nllb-200-3.3B (translation), openai/gsm8k train split (questions and worked solutions), meta-math/MetaMathQA (rewordings of those questions), masakhane/afrimgsm
Kinyarwanda test split (evaluation only), Gemini 3.5, 3.6 and 3.7 Flash through OpenRouter (validation set
translation only).

## Limits

The training questions are machine-translated, so their wording is narrower than AfriMGSM's human translations.
English GSM8K drops from 0.904 to 0.82, and general chat was not measured. Stage 2 needs two GPUs and a vLLM server,
so the one-command reproduction covers stage 1.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @pacyuzu16, 2026-12-02
