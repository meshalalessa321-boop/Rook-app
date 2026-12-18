# Rook instruction-response experiment (isolated)

## Purpose

Rook Brain currently learns full-sequence next-token prediction from a mixed text
corpus. This experiment tests whether supervised response-span training improves
the behavior tested by the browser chat: responding to the latest user message.

It is deliberately separate from the main pretraining objective. It does not
insert an identity prompt or prescribe a personality.

## Project-direction change

The main project specification previously rejected assistant-only response
training. This branch does not silently rewrite that rule. It adds an optional,
isolated experiment for comparison. Keep or discard it based on evidence.

## Dataset

- OpenAssistant/oasst1, English messages.
- License shown by the official dataset card: Apache-2.0.
- Source: https://huggingface.co/datasets/OpenAssistant/oasst1
- Excludes deleted messages, negative-review messages, and rows explicitly
  marked synthetic.
- Uses the message-tree structure. Complete trees are split before examples
  are created, preventing sibling branches from crossing train/validation/test.
- Context uses the same neutral Person A / Person B labels as the browser chat.

OASST1 is an assistant-style dataset. Its responses can be imperfect, verbose,
biased, or incorrect. The license does not guarantee answer quality.

## Training method

- Load only a verified Rook Brain checkpoint produced by rook_brain.py.
- Verify the full-sequence objective, model position scheme, BPE vocabulary,
  and tokenizer checksum before training.
- Keep Rook's architecture, base weights, and tokenizer. No pretrained model
  or external inference API is used.
- Apply loss only to response tokens and the response end token. Prompt tokens
  provide context but are not targets in this experiment.
- Use a conservative learning rate and short run; retain the best validation
  checkpoint.
- Compare base and candidate response-token loss on held-out conversation trees.

## Safety rails

- The base checkpoint is read-only and never overwritten.
- Candidate checkpoint and report go to a separate output directory.
- Workflow is manual-only; it does not run on a schedule or on pushes.
- Candidate is uploaded as an artifact only. It is never published to the
  production rook-model branch or stable release.
- Lower OASST1 response loss is not enough to deploy. Candidate must also pass
  the fixed Rook capability benchmark and browser inference review.

## How to run

1. Find a successful Rook Brain workflow run that uploaded
   rook-brain-checkpoint-N, where N is the run number.
2. Copy that workflow's run ID and exact checkpoint artifact name.
3. In GitHub Actions, run Rook Instruction Tuning Experiment manually.
4. Supply the source run ID and artifact name. Start with 1,000 steps.
5. Download rook-instruction-candidate-N and inspect instruction-report.json.
   The experiment does not change the live model.

For local testing:

    python training/finetune_rook_instruction.py \
      --base-checkpoint path/to/best.pt \
      --out-dir training/artifacts/rook-instruction-experiment \
      --steps 1000 --batch 4 --accum 2 --lr 1e-5

Run tests:

    python -m unittest discover -s training -p 'test_rook_instruction.py' -v

## Acceptance criteria

A candidate is promising only if:

1. Held-out OASST1 response-token loss improves over the base checkpoint.
2. It improves the existing eight-prompt baseline and a broader fixed benchmark
   covering conversation, instruction following, reasoning, reading, arithmetic,
   memory, summarization, and coherent continuation.
3. It does not become more repetitive, generic, or less coherent.
4. Improvements persist across multiple prompts and are not memorized wording.

Loss improvement is a screening signal, not proof of capability.
