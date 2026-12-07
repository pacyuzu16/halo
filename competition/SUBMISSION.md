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
- Post on X: https://x.com/wel0verw/status/2128820473740021989

## What changed and why

Kinyarwanda-speaking pupils learn math in Kinyarwanda, but the base model solves few Kinyarwanda word problems and
rarely answers in Kinyarwanda. We translated GSM8K's training questions and worked solutions with NLLB-200
(`scripts/kinyamath/translate_nllb.py`). A translation was kept only if it preserves every number and scores as
Kinyarwanda. We then fine-tuned with Halo SFT (`examples/sft/qwen3/qwen3-4b-kinyamath-sft.yaml`). Halo gains a
`language` reward term (`halo/rewards/graders/language.py`) that scores how much of a reply is in a target language.
It filters the data, scores the eval, and prices GRPO rollouts. The fine-tune's settings, 3 epochs at learning rate
2e-5, were chosen among five on a separate validation set: 223 GSM8K training questions that never reached training,
translated by Gemini through OpenRouter (`scripts/kinyamath/build_validation.py`). There they scored 0.428 against
0.363 for our first setting, 2 epochs at 1e-5, which scored 0.26 on AfriMGSM-kin.

## Result

AfriMGSM-kin accuracy, mean of 3 seeds: 0.032 for the base model and 0.339 for ours. The 250 Kinyarwanda test problems
were never used in training. The box must match the reference. Sampling: seeds 0, 1 and 2, temperature 0.7, top_p 0.95,
at most 1024 new tokens, training seed 42, one H100.

- AfriMGSM-kin, correct and written in Kinyarwanda: 0.016 → 0.316
- AfriMGSM-kin, share of replies in Kinyarwanda: 0.203 → 0.937
- AfriMGSM-kin, mean reply tokens: 854 → 160
- fresh Rwandan-context problems (fresh:2026:300), accuracy: 0.29 → 0.904
- fresh Rwandan-context problems (fresh:2026:300), correct and in Kinyarwanda: 0.211 → 0.83

## How to reproduce

```bash
python scripts/training/sft.py examples/sft/qwen3/qwen3-4b-kinyamath-sft.yaml --report_to=none --output_dir=/tmp/kinyamath-sft
```

One H100; about 8 minutes. Score a model with
`python scripts/kinyamath/evaluate.py --model <model> --output results/<name>`.

## What it builds on

facebook/nllb-200-3.3B (translation), openai/gsm8k train split (questions and worked solutions), masakhane/afrimgsm
Kinyarwanda test split (evaluation only), Gemini 3.5, 3.6 and 3.7 Flash through OpenRouter (validation set
translation only).

## Limits

The training questions are machine-translated, so their wording is narrower than AfriMGSM's human translations. We did
not measure English math or general chat after the fine-tune. Offline GRPO from the SFT model made it worse at both
doses we tried. The submitted model is the SFT model.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @pacyuzu16, 2026-12-02
