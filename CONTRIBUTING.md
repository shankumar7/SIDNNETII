# Contributing to SignNet II

Thanks for your interest in improving SignNet II. Bug reports, new signs, better training data and code changes are all welcome.

## Reporting a problem

Open an [issue](https://github.com/shankumar7/signnet-ii/issues/new/choose) and include:

- what you did, what you expected and what happened instead;
- your operating system, Python version and `pip show mediapipe` output;
- for recognition problems, which sign was misread and, if you can, a short clip or photo.

## Setting up

```bash
git clone https://github.com/shankumar7/signnet-ii.git
cd signnet-ii
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
ruff check .
```

Python 3.10 to 3.12 is supported (MediaPipe does not support 3.13 yet).

## Adding a sign

1. Add example photos to `data/dataset/<word>/`. Photos should show the signer's upper body, so the model can learn where the hands are relative to the body. Different people, lighting and backgrounds help most.
2. Add a reference image to `assets/signs/<word>.jpg`.
3. Add the word to `LABELS` in `signnet/vocabulary.py`, and any synonyms to `_ALIASES`.
4. Rebuild the features and model:
   ```bash
   python scripts/extract_landmarks.py
   python scripts/train.py --models body
   ```
5. Report the new cross-validation numbers in your pull request.

## Pull requests

- Keep each pull request to one change, and describe what it changes and why.
- Add or update tests in `tests/` for behaviour you change.
- Make sure `pytest` and `ruff check .` pass; CI runs both.
- If you change the model or features, include before and after numbers from `scripts/train.py`. Results must come from the grouped cross-validation, so augmented copies of one photo never end up in both the training and test folds.

By contributing you agree that your contributions are licensed under the [MIT License](LICENSE) and that you will follow the [Code of Conduct](CODE_OF_CONDUCT.md).
