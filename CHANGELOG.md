# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [2.1.0] - 2026-12-03

### Added
- Body context: MediaPipe Holistic tracks the upper body and both hands. The model now knows where the signing hand is relative to the chest and face, and what the second hand is doing.
- Continuous integration: lint and tests on Python 3.10 and 3.12 for every push and pull request.
- Contributing guide, code of conduct, security policy, citation file, issue and pull request templates.
- `pyproject.toml` with package metadata and tool configuration.

### Changed
- Grouped cross-validation accuracy rose from 82.8 % to 89.0 % (macro-F1 0.757 to 0.880). On the same photos, hand shape alone scores 82.1 %, so the gain comes from the body context. The largest gains are on *love* (45 % to 90 %), *sorry* (38 % to 67 %) and *help* (68 % to 79 %).
- Hands are found in 476 of the 527 training photos, up from 395, so the model also trains on more data.
- Landmark augmentation moved to `signnet/augment.py`, so the tests no longer need TensorFlow.

## [2.0.0] - 2026-12-02

### Added
- Two-way desktop app: sign to text from a webcam or video, and text to sign from any sentence.
- Stability filter, so a held sign is written once.
- Joint-distance features with an SVM classifier, compared against the original neural model and transformer variants under grouped cross-validation.
- Logo, demo images, unit tests and documentation.

### Changed
- Rebuilt the original prototype into the `signnet` package.

[2.1.0]: https://github.com/shankumar7/signnet-ii/compare/43a6da9...v2.1.0
[2.0.0]: https://github.com/shankumar7/signnet-ii/commit/43a6da9
