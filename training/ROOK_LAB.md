# Rook Lab: many independent candidates

This experiment is a screening tournament, not a production change.

## What it creates

The manual workflow `.github/workflows/rook-lab.yml` trains 18 separate Rook candidates. Every candidate starts with random weights and gets its own temporary output folder. No candidate can overwrite the main Rook checkpoint or the published browser model.

The candidates explore:
- Model sizes from roughly 6 million to roughly 175 million parameters.
- Different learning speeds and dropout settings.
- Shorter and longer context windows.
- Deeper versus wider model shapes.
- More emphasis on everyday dialogue in the training mixture.

## How the comparison works

All candidates use the same prepared corpus and 4,096-token tokenizer. Each gets the same wall-clock training budget, selected when manually starting the workflow. This tests which model makes the best use of the same amount of computer time. Larger models may complete fewer training steps.

The workflow saves each candidate's parameter count, settings, training steps, validation loss, held-out test loss, training mixture, and generated samples. It saves the combined comparison as a downloadable GitHub Actions artifact named `rook-lab-comparison`; it does not rewrite or force-push a results branch.

## Important limits

- The first round is a short screening run, not enough training to produce a finished model.
- A lower text-prediction loss does not prove reasoning, memory, or good conversation.
- The generated samples and the fixed behavioral benchmark must be reviewed before selecting finalists.
- The largest candidates may be too slow or run out of memory on the standard GitHub runner. A failed large candidate is recorded as a failed experiment, not silently replaced with a smaller model.
- No candidate is automatically promoted, deployed, or allowed to replace the existing Rook.

## Start a tournament

Open the repository's Actions tab, select **Rook Lab — 18 independent candidates**, choose a training budget, and run the workflow manually. Results appear as the `rook-lab-comparison` artifact on that run.
