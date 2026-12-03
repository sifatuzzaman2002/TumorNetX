# TumorNetX

**Hybrid CNN–Vision Transformer for brain tumor MRI classification.**

TumorNetX combines a fine-tuned **ConvNeXt-T** (CNN) with a fine-tuned **BEiT-B/16**
(vision transformer). The two feature vectors are normalised, concatenated, and passed
to a compact classifier. The final model is a **2-seed ensemble** with horizontal-flip
test-time augmentation.

> **Research prototype only.** Not a medical device. Do not use for clinical diagnosis
> or treatment decisions.

---

## Live demo

After deployment, add your Streamlit URL here:

```
https://<your-app-name>.streamlit.app
```

---

## Classes

- Glioma
- Meningioma
- No Tumor
- Pituitary

## Model

| Component | Details |
|---|---|
| CNN branch | ConvNeXt-T (`convnext_tiny`), ImageNet pre-trained, fine-tuned |
| ViT branch | BEiT-B/16 (`beit_base_patch16_224`), ImageNet pre-trained, fine-tuned |
| Fusion | LayerNorm → concatenation → 512-d MLP |
| Input | 320×320 RGB (brain crop, flat-field, intensity normalisation, CLAHE, detail channel) |
| Ensemble | seed 42 + seed 43, softmax average, horizontal-flip TTA |
| Weights | [sifatlab/brain-tumor-afhnet-weights_TumorNetX](https://huggingface.co/sifatlab/brain-tumor-afhnet-weights_TumorNetX) |

## Reported results

| Evaluation | Accuracy | Macro-F1 | MCC |
|---|---:|---:|---:|
| Internal locked test (2,027 images) | 89.05% | 89.00% | 85.49% |
| External PMRAM, zero-shot (6,617 images) | 96.87% | 96.95% | 95.83% |

Baselines on the same internal test set:

| Model | Accuracy |
|---|---:|
| ConvNeXt-T | 87.62% |
| BEiT-B/16 | 87.57% |
| Late fusion (soft vote) | 88.75% |
| **TumorNetX (H5 proposed)** | **89.05%** |

The test set and PMRAM were not used for model selection. See `research_summary.md`
in the thesis repository for the full protocol, confidence intervals, ablation, and
statistical tests.

### Deployment smoke test

These checks confirm that the web app is wired correctly; they are **not** a new
benchmark.

- Both checkpoints load with **0 missing and 0 unexpected keys**.
- The SHA256 of both weight files matches the files hosted on Hugging Face.
- Notebook and app logits are **bit-identical** (max absolute difference `0.0`) on
  the same preprocessed image.
- App preprocessing is **pixel-identical** to Section 11 of the training notebook.
- In a 24-image spot check, the app classified **21/24 (87.5%)** correctly, close to
  the reported 89.05% locked-test accuracy.
- One seed + TTA takes about **2–3 seconds per image on CPU**; the 2-seed ensemble
  takes about **5 seconds**.

## Run locally

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the default seed-42 checkpoint (about 229 MB) from Hugging
Face and caches it locally. Turning on the 2-seed ensemble downloads another 229 MB.

## Deploy on Streamlit Community Cloud

1. Push this folder to a **public GitHub repository** (code only; do not commit weights).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. **Create app** → select the repository, branch `main`, main file `app.py`.
4. In **Advanced settings**, choose Python 3.12.
5. Deploy. The first build installs PyTorch and downloads the weights; it can take
   5–10 minutes.

Free Streamlit apps sleep after 12 hours without traffic. The first visit wakes the app.

## Project structure

```
TumorNetX/
├─ app.py                 # Streamlit UI
├─ model.py               # CNN + ViT + concat fusion
├─ preprocess.py          # exact Section 11 preprocessing
├─ inference.py           # Hugging Face download, 2-seed ensemble, TTA
├─ requirements.txt
├─ runtime.txt
├─ .streamlit/config.toml
├─ LICENSE
└─ README.md
```

## Data

- Internal: `primary_512` + `secondary_mri`; leakage-audited split
  (5,273 train / 874 validation / 2,027 locked test).
- External: PMRAM (Bangladeshi brain cancer MRI), 6,617 images after de-duplication.
- The model was not trained on PMRAM.

## License

- **Code:** MIT — see `LICENSE`.
- **Model weights:** CC BY-NC 4.0 — non-commercial research use.
- **Datasets and pre-trained backbones:** follow their original licenses and cite them.

## Disclaimer

TumorNetX is an academic research prototype. It can be wrong, including confidently
wrong. It must not be used as a substitute for professional medical advice, diagnosis,
or treatment. Do not upload identifiable patient data to the public demo.
