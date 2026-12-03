<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img alt="SignNet II" src="assets/logo-light.svg" width="480">
  </picture>

  <p>
    Real-time, two-way translation between American Sign Language and English,<br>
    built on hand-landmark tracking, running on an ordinary laptop CPU.
  </p>

  <p>
    <img alt="Python" src="https://img.shields.io/badge/python-3.9–3.12-4F46E5">
    <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-SVM-4F46E5">
    <img alt="MediaPipe" src="https://img.shields.io/badge/MediaPipe-Hands-4F46E5">
    <img alt="License" src="https://img.shields.io/badge/license-MIT-4F46E5">
  </p>
</div>

<br>

People who sign and people who don't usually need an interpreter to talk. SignNet II closes that gap in both directions on an ordinary laptop: it reads signs from a webcam and writes them as English, and it turns typed English back into signs.

<table>
  <tr>
    <th width="45%">Sign → Text</th>
    <th>Text → Sign</th>
  </tr>
  <tr>
    <td><img src="docs/images/sign_to_text.gif" alt="Signs from the sample video recognised frame by frame"></td>
    <td><img src="docs/images/text_to_sign.png" alt="How can I help you, shown as five signs"></td>
  </tr>
  <tr>
    <td>The sample video: hand skeleton, predicted word, confidence and the sentence so far.</td>
    <td>“How can I help you?” as a sequence of signs.</td>
  </tr>
</table>

## Highlights

- **Two-way.** Sign to text from a webcam or video, and text to sign from any sentence.
- **Real time on a CPU.** A hand becomes 42 numbers per frame, so recognition runs at webcam speed without a GPU, and the app does not need TensorFlow.
- **Works for any signer.** Keypoints are made independent of hand position, hand size and left or right hand before the model sees them.
- **Builds sentences, not just labels.** A sign is written once it is held steadily, so holding a sign does not repeat it every frame.
- **Measured honestly.** Results come from grouped cross-validation, so augmented copies of the same photo never leak between training and testing.

## How it works

```mermaid
flowchart LR
    subgraph S2T["Sign → Text"]
        A[Webcam / video frame] --> B[MediaPipe Hands<br/>21 keypoints]
        B --> C[Normalise<br/>wrist-relative, unit scale,<br/>left hands mirrored]
        C --> D[Hand-shape features<br/>42 coordinates +<br/>210 joint distances]
        D --> K[SVM classifier]
        K --> E[Word + confidence]
        E --> F[Stability filter] --> G[Sentence]
    end
    subgraph T2S["Text → Sign"]
        H[Typed sentence] --> I[Tokenise + map<br/>phrases and synonyms]
        I --> J[Sign sequence<br/>with unknown words marked]
    end
```

**Sign to text.** Each frame goes through MediaPipe Hands, which returns 21 keypoints for the hand. The keypoints are shifted so the wrist is at the origin, scaled to unit size, and mirrored for left hands, so the same sign gives the same numbers wherever and however big the hand is. The hand is then described by those 42 coordinates plus the distances between every pair of joints (210 values). The distances capture the hand shape directly: how far apart the fingertips are and how curled each finger is. An RBF support vector machine classifies the result into one of 18 words. A stability filter only writes a word once it has been the top prediction in 6 of the last 10 frames, so a held sign is written once.

**Text to sign.** The sentence is lower-cased and split into words, multi-word phrases such as *thank you* are matched first, and common variants (*thanks*, *yeah*, *wants*) map to the sign they share. Each recognised word is shown as its reference sign; words outside the vocabulary are shown greyed out so the reader knows they were not signed.

## Results

Evaluated with grouped 5-fold cross-validation on 395 samples (194 distinct photos, 18 signs). The dataset contains up to three augmented copies of each photo, so all copies of a photo are kept in the same fold. A random split would let the model see near-identical copies of its test images and report inflated accuracy.

| Model | Accuracy | Macro-F1 |
|:--|--:|--:|
| Original prototype: 1×1 CNN + attention + LSTM | 73.8 % ± 7.9 | 0.670 |
| Transformer encoder over the 21 joints | 72.6 % ± 4.1 | 0.662 |
| Transformer + augmentation (rotation, scale, noise) | 75.2 % ± 8.4 | 0.697 |
| Transformer + joint-distance branch + augmentation | 75.7 % ± 9.0 | 0.669 |
| **Joint-distance features + SVM (shipped)** | **82.8 % ± 8.1** | **0.757** |

The neural models in [`signnet/model.py`](signnet/model.py) were the starting point, but with fewer than 200 distinct photos they could not beat a well-chosen representation. Adding pairwise joint distances helped every classifier tried, and the SVM on those features generalised best, while also being faster and lighter. The full numbers are in [`reports/metrics.json`](reports/metrics.json).

<p align="center">
  <img src="docs/images/confusion_matrix.png" alt="Confusion matrix" width="560">
</p>

The remaining mistakes are informative. *Help* and *how* are two-handed signs, but only one hand is tracked. *I*, *love* and *sorry* are all made against the chest, and the model sees hand shape but not where the hand is relative to the body. Both point to the next improvements below.

## Getting started

Requires Python 3.9 to 3.12 (MediaPipe does not support 3.13 yet) and a webcam for live use.

```bash
git clone https://github.com/shankumar7/SIDNNETII.git
cd SIDNNETII
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

The trained model is included, so the app works straight away. In the app:

- **Sign to Text** tab: click *Start webcam* and sign one of the 18 words, or *Open video…* and pick `data/sample_video.mp4`.
- **Text to Sign** tab: type a sentence, press *Translate*, then *Play* to step through the signs one at a time.

<p align="center"><img src="docs/images/app.png" alt="The SignNet II app recognising the sign for sorry" width="760"></p>

### Rebuilding the model

```bash
pip install -r requirements-dev.txt   # adds TensorFlow for the comparison models
python scripts/extract_landmarks.py   # images  -> data/landmarks.npz
python scripts/train.py               # compare all models, train the shipped one (≈20 min on CPU)
python scripts/make_demo.py           # regenerate the images in this README
pytest                                # unit tests
```

## Vocabulary

SignNet II recognises 18 everyday ASL signs:

> I · apple · can · get · good · have · help · how · like · love · my · no · sorry · thank you · want · yes · you · your

Adding a sign means adding a folder of example photos to `data/dataset/<word>/`, a reference image to `assets/signs/`, the word to `signnet/vocabulary.py`, and retraining.

## Project structure

```
app.py                     Desktop app (Tkinter)
signnet/
  landmarks.py             MediaPipe tracking and keypoint normalisation
  classifier.py            Shipped model: joint-distance features + SVM
  model.py                 Neural models used for comparison, augmentation
  translator.py            Sign-to-text with sentence building, text-to-sign
  vocabulary.py            Signs, phrases and synonyms
scripts/                   Landmark extraction, training, demo generation
data/dataset/              Training photos, one folder per sign
models/                    Trained model
reports/                   Evaluation results
assets/                    Logo and reference sign images
docs/                      Project abstract, report and README images
tests/                     Unit tests
```

## Limitations and next steps

- **One hand, no body context.** Tracking both hands and adding MediaPipe Pose would separate *help* from *how*, and *I* from *love* and *sorry*, the main sources of error today.
- **Static signs only.** Each frame is classified on its own. Signs that depend on movement need a sequence model over several frames; the landmark pipeline already produces the per-frame input for that.
- **Small vocabulary and dataset.** 18 signs from 194 distinct photos. More signers, lighting and backgrounds would make it more robust, and would give the transformer models in `signnet/model.py` enough data to be worth revisiting.
- **Text to sign uses reference images.** A natural next step is an animated avatar driven by keypoints.
- **Word-for-word output.** ASL grammar differs from English; a gloss-to-English language model would make sentences read naturally.

## Credits

- Training images: [ASL Dataset](https://universe.roboflow.com/asl-dataset/asl-dataset-p9yw80) on Roboflow Universe.
- Hand tracking: [MediaPipe Hands](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker).
- The original project abstract and report are in [`docs/`](docs).

## License

[MIT](LICENSE)
