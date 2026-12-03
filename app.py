"""TumorNetX - Streamlit app.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import base64
import hashlib
import html as _html
import io
import json
from datetime import datetime, timezone
from string import Template

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from inference import CLASS_NAMES, WEIGHTS_REPO, TumorNetXPredictor

try:  # optional: "paste from clipboard" button
    from streamlit_paste_button import paste_image_button
except Exception:  # the app still works with upload only
    paste_image_button = None

st.set_page_config(page_title="TumorNetX", page_icon="🧠", layout="centered")

TEST_ACC = "89.05%"
LIGHT, DARK = "☀️ Light", "🌙 Dark"

PALETTE = {
    LIGHT: dict(bg="#ffffff", text="#0f172a", sub="#64748b", surface="#f1f5f9", border="#e2e8f0", accent="#0f766e",
                soft="rgba(20,184,166,.10)", wbg="#fffbeb", wbd="#f59e0b", wtx="#92400e",
                ebg="#fef2f2", ebd="#ef4444", etx="#991b1b"),
    DARK: dict(bg="#0b1220", text="#e2e8f0", sub="#94a3b8", surface="#111a2e", border="#243049", accent="#2dd4bf",
               soft="rgba(45,212,191,.10)", wbg="#2a2110", wbd="#b45309", wtx="#fcd34d",
               ebg="#2a1215", ebd="#b91c1c", etx="#fca5a5"),
}

CSS = Template("""
<style>
.stApp{--bg:$bg;--text:$text;--sub:$sub;--surface:$surface;--border:$border;--accent:$accent;--soft:$soft;--wbg:$wbg;--wbd:$wbd;--wtx:$wtx;--ebg:$ebg;--ebd:$ebd;--etx:$etx;}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stHeader"]{background:var(--bg)!important;}
footer,#MainMenu{visibility:hidden;}
.block-container,[data-testid="stMainBlockContainer"]{max-width:980px!important;padding-top:5rem!important;padding-bottom:3rem!important;}
.stApp p,.stApp li,.stApp label,.stApp h2,.stApp h3,.stApp td,.stApp th{color:var(--text)!important;}
[data-testid="stCaptionContainer"] p,[data-testid="stImageCaption"]{color:var(--sub)!important;}
[data-testid="stHeader"] button,[data-testid="stHeader"] a,[data-testid="stHeader"] span{color:var(--text)!important;}

button[data-baseweb="tab"] p{color:inherit!important;}
button[data-baseweb="tab"]{color:var(--sub)!important;}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--accent)!important;}
div[data-baseweb="tab-highlight"]{background-color:var(--accent)!important;}
div[data-baseweb="tab-border"]{background-color:var(--border)!important;}

[data-testid="stFileUploaderDropzone"]{background:var(--surface)!important;border:1px dashed var(--border)!important;border-radius:14px;}
[data-testid="stFileUploaderDropzone"] *{color:var(--sub)!important;}
[data-testid="stFileUploaderDropzone"] button{background:var(--bg)!important;color:var(--text)!important;border:1px solid var(--border)!important;}
[data-testid="stFileUploaderDropzone"] button *{color:var(--text)!important;}
[data-testid="stFileUploaderFile"] *{color:var(--text)!important;}

.stButton button,[data-testid="stDownloadButton"] button{background:var(--surface)!important;border:1px solid var(--border)!important;border-radius:10px;}
.stButton button:hover,[data-testid="stDownloadButton"] button:hover{border-color:var(--accent)!important;}
label[data-baseweb="checkbox"]:has(input:checked)>span:first-child{background-color:var(--accent)!important;border-color:var(--accent)!important;}
.stApp table{border-color:var(--border)!important;}
.stApp th,.stApp td{border-color:var(--border)!important;}
.stApp th{background:var(--surface)!important;}
[data-testid="stMetricValue"]{color:var(--text)!important;}

#hero{display:flex;align-items:center;gap:16px;}
#hero .badge{width:58px;height:58px;border-radius:16px;display:flex;align-items:center;justify-content:center;font-size:30px;
  background:linear-gradient(135deg,#14b8a6,#0f766e);box-shadow:0 6px 18px rgba(15,118,110,.30);flex-shrink:0;}
#hero h1{font-size:2.3rem;font-weight:800;letter-spacing:-0.03em;margin:0;padding:0;line-height:1.1;color:var(--text);}
#hero h1 span{color:var(--accent);}
#hero .tag{margin-top:6px;color:var(--accent);font-size:1.02rem;font-style:italic;font-weight:500;}
#hero .sub{margin-top:2px;color:var(--sub);font-size:.85rem;}
.chips{margin:.9rem 0 .4rem 0;}
.chips span{display:inline-block;font-size:.78rem;padding:4px 13px;margin:0 8px 8px 0;border-radius:999px;border:1px solid var(--accent);color:var(--accent);background:var(--soft);}

.hint{padding:14px 18px;border-radius:12px;background:var(--soft);color:var(--text);border:1px solid var(--border);margin-top:.6rem;}
.top{font-size:1.7rem;font-weight:800;color:var(--accent);line-height:1.1;}
.top small{font-size:.95rem;font-weight:500;color:var(--sub);margin-left:8px;}
.bar{margin:10px 0;}
.bar .row{display:flex;justify-content:space-between;font-size:.92rem;margin-bottom:4px;color:var(--text);}
.bar .track{height:9px;border-radius:6px;background:var(--border);}
.bar .fill{height:9px;border-radius:6px;background:var(--accent);opacity:.55;}
.bar.first .fill{opacity:1;}
.bar.first .row{font-weight:700;}
.summary{border:1px solid var(--border);border-left:4px solid var(--accent);border-radius:12px;padding:14px 18px;margin:1rem 0 .8rem 0;background:var(--surface);color:var(--text);line-height:1.55;}
.summary .lvl{display:inline-block;font-size:.75rem;font-weight:700;padding:2px 10px;border-radius:999px;background:var(--soft);color:var(--accent);margin-bottom:6px;}
.summary .cls{color:var(--sub);font-size:.9rem;margin-top:6px;}
.warn{border:1px solid var(--wbd);background:var(--wbg);color:var(--wtx);border-radius:12px;padding:14px 18px;margin:.8rem 0 1rem 0;line-height:1.55;font-size:.93rem;}
.warn b{color:var(--wtx);}
.bad{border:1px solid var(--ebd);background:var(--ebg);color:var(--etx);border-radius:12px;padding:14px 18px;margin:.8rem 0 1rem 0;line-height:1.55;font-size:.93rem;}
.bad b{color:var(--etx);}
.warn ul{margin:6px 0 0 0;padding-left:20px;}

.sec{font-size:1.15rem;font-weight:700;color:var(--text);margin:1.5rem 0 .6rem 0;}
.lead{color:var(--sub);line-height:1.65;margin-bottom:.4rem;}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;}
.card{border:1px solid var(--border);background:var(--surface);border-radius:14px;padding:14px 16px;}
.card .k{font-size:.74rem;text-transform:uppercase;letter-spacing:.06em;color:var(--sub);}
.card .v{font-size:1.25rem;font-weight:700;color:var(--text);margin-top:4px;}
.card .d{font-size:.8rem;color:var(--sub);margin-top:2px;}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;}
.step{border:1px solid var(--border);border-radius:14px;padding:14px 16px;}
.step b.n{display:inline-flex;width:26px;height:26px;border-radius:50%;align-items:center;justify-content:center;background:var(--accent);color:var(--bg);font-size:.8rem;margin-bottom:8px;}
.step .h{font-weight:700;color:var(--text);}
.step .t{color:var(--sub);font-size:.88rem;line-height:1.55;margin-top:2px;}
.plain{color:var(--text);line-height:1.7;font-size:.95rem;}

#quote{margin-top:1.8rem;padding:.7rem 1.1rem;border-left:3px solid var(--accent);background:var(--soft);border-radius:0 12px 12px 0;color:var(--accent);font-style:italic;font-size:.95rem;}
#note{color:var(--sub);font-size:.82rem;border-top:1px solid var(--border);padding-top:.9rem;margin-top:1.2rem;line-height:1.6;}
</style>
""")

# -------------------------------------------------------------------------------- theme + header
theme = st.session_state.get("theme", LIGHT)
st.markdown(CSS.substitute(PALETTE.get(theme, PALETTE[LIGHT])), unsafe_allow_html=True)

h_left, h_right = st.columns([5, 2])
with h_left:
    st.markdown(
        """
<div id="hero">
  <div class="badge">🧠</div>
  <div>
    <h1>Tumor<span>NetX</span></h1>
    <div class="tag">Seeing deeper into the brain, one scan at a time.</div>
    <div class="sub">Brain-tumor classification from MRI &middot; ConvNeXt-T + BEiT-B hybrid</div>
  </div>
</div>
<div class="chips"><span>Glioma</span><span>Meningioma</span><span>Pituitary</span><span>No Tumor</span></div>
""",
        unsafe_allow_html=True,
    )
with h_right:
    st.radio("Theme", [LIGHT, DARK], key="theme", horizontal=True, label_visibility="collapsed")

# -------------------------------------------------------------------------------- helpers
CLASS_INFO = {
    "Glioma": "Glioma is a tumor type that arises from glial (supporting) cells of the brain.",
    "Meningioma": "Meningioma is a tumor that arises from the meninges, the membranes covering the brain and spinal cord.",
    "Pituitary": "Pituitary tumor is a growth in the pituitary gland at the base of the brain.",
    "No Tumor": "No Tumor means the model found no pattern it associates with the three tumor classes. "
                "This does not rule out a tumor.",
}

NOT_100 = (
    f"<b>This result is not 100% accurate.</b> TumorNetX reached {TEST_ACC} accuracy on its locked test set, "
    "so roughly 1 image in 9 (about 11%) can be classified wrongly, and the model can be wrong even when it "
    "shows a high confidence. Accuracy also depends on the image source (66.9% on one internal source, 95.5% on "
    "the other). It is a research prototype, not a diagnosis. Every case must be reviewed by a qualified radiologist."
)



def input_check(data: bytes):
    """Cheap sanity check: does this look like a brain-MRI slice?
    Returns (level, reasons) with level 'ok', 'warn' (unusual) or 'bad' (almost certainly not an MRI)."""
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return "bad", ["the file could not be read as an image"]
    h, w = im.shape[:2]
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    chroma = im.astype(np.int16).max(axis=2) - im.astype(np.int16).min(axis=2)
    colorful = float((chroma > 30).mean())          # MRI slices are grey; photos are not
    dark = float((g < 25).mean())                    # MRI slices normally have a dark background
    bad, warn = [], []
    if colorful > 0.10:
        bad.append("it is a colour image (brain MRI slices are grey-scale)")
    if float(g.std()) < 8:
        bad.append("it is almost blank or flat")
    if min(h, w) < 64:
        warn.append("it is very small")
    if max(h, w) / max(1, min(h, w)) > 1.8:
        warn.append("its shape is unusual for a single MRI slice")
    if not bad and dark < 0.08:
        warn.append("it has almost no dark background, which is unusual for an MRI slice")
    if bad:
        return "bad", bad
    return ("warn", warn) if warn else ("ok", [])


def notice_html(notes) -> str:
    if not notes:
        return ""
    items = "".join(f"<li>{n}</li>" for n in notes)
    return f'<div class="warn">⚠️ <b>Please check the image.</b><ul>{items}</ul></div>'


@st.cache_resource(max_entries=1, show_spinner=False)
def get_predictor(use_ensemble: bool) -> TumorNetXPredictor:
    return TumorNetXPredictor(use_ensemble=use_ensemble)


def overlay(base_gray: np.ndarray, cam: np.ndarray) -> np.ndarray:
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    base = np.repeat(base_gray[..., None], 3, axis=2).astype(np.float32)
    return np.clip(0.55 * base + 0.45 * heat.astype(np.float32), 0, 255).astype(np.uint8)


def bars_html(probs) -> str:
    out = ""
    for rank, i in enumerate(np.argsort(-probs)):
        pct = float(probs[i]) * 100
        out += (
            f'<div class="bar {"first" if rank == 0 else ""}"><div class="row"><span>{CLASS_NAMES[i]}</span>'
            f"<span>{pct:.1f}%</span></div>"
            f'<div class="track"><div class="fill" style="width:{pct:.1f}%"></div></div></div>'
        )
    return out


def confidence_level(p: float) -> str:
    if p >= 0.90:
        return "High confidence"
    if p >= 0.70:
        return "Moderate confidence"
    return "Low confidence"


def summary_html(probs) -> str:
    order = np.argsort(-probs)
    top, second = int(order[0]), int(order[1])
    p = float(probs[top])
    lvl = confidence_level(p)
    extra = {
        "High confidence": "The model is fairly sure, but that is its own estimate and not a guarantee.",
        "Moderate confidence": "The model is only moderately sure. Please treat this result with extra care.",
        "Low confidence": "The model is unsure. This result should not be relied on.",
    }[lvl]
    return (
        f'<div class="summary"><span class="lvl">{lvl}</span><br>'
        f"TumorNetX classifies this image as <b>{CLASS_NAMES[top]}</b> with a probability of <b>{p * 100:.1f}%</b>. "
        f"The next most likely class is {CLASS_NAMES[second]} ({float(probs[second]) * 100:.1f}%). {extra}"
        f'<div class="cls">{CLASS_INFO[CLASS_NAMES[top]]}</div></div>'
        f'<div class="warn">⚠️ {NOT_100}</div>'
    )


def img_b64(arr, max_w: int = 640, quality: int = 85) -> str:
    im = arr if isinstance(arr, Image.Image) else Image.fromarray(arr)
    im = im.convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, max(1, int(im.height * max_w / im.width))))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


REPORT_CSS = """
body{font-family:Arial,Helvetica,sans-serif;color:#0f172a;max-width:820px;margin:24px auto;padding:0 18px;line-height:1.5;}
h1{margin:0;font-size:26px;} h1 span{color:#0f766e;} h2{font-size:16px;margin:22px 0 8px 0;border-bottom:1px solid #e2e8f0;padding-bottom:4px;}
.meta{color:#64748b;font-size:13px;margin-top:4px;}
.res{border:1px solid #99d5cf;background:#f0fdfa;border-radius:10px;padding:14px 18px;margin-top:16px;}
.res .big{font-size:24px;font-weight:700;color:#0f766e;}
table{border-collapse:collapse;width:100%;font-size:14px;} td,th{border:1px solid #e2e8f0;padding:6px 10px;text-align:left;} th{background:#f1f5f9;}
.imgs img{max-width:100%;border:1px solid #e2e8f0;border-radius:8px;margin:6px 0;}
.warn{border:2px solid #f59e0b;background:#fffbeb;color:#92400e;border-radius:10px;padding:12px 16px;margin-top:18px;font-size:14px;}
.foot{color:#64748b;font-size:12px;margin-top:22px;border-top:1px solid #e2e8f0;padding-top:8px;}
.btn{margin-top:18px;padding:8px 16px;border:0;border-radius:8px;background:#0f766e;color:#fff;font-size:14px;cursor:pointer;}
@media print{.noprint{display:none!important;} body{margin:0;max-width:none;}}
"""


def build_report(name: str, preview, probs, use_ensemble: bool, tta: bool, panels, notes=()) -> str:
    order = np.argsort(-probs)
    top = int(order[0])
    p = float(probs[top])
    rows = "".join(f"<tr><td>{CLASS_NAMES[i]}</td><td>{float(probs[i]) * 100:.2f}%</td></tr>" for i in order)
    imgs = ""
    if preview is not None:
        imgs += f'<div class="imgs"><div class="meta">Uploaded image</div><img src="data:image/jpeg;base64,{img_b64(preview, 520)}"></div>'
    if panels is not None:
        imgs += ('<div class="imgs"><div class="meta">Grad-CAM (target = predicted class): model input | ConvNeXt-T | BEiT-B | fused</div>'
                 f'<img src="data:image/jpeg;base64,{img_b64(panels, 1000)}"></div>')
    note_html = ("<div class=\"warn\"><b>Image check:</b> " + _html.escape("; ".join(notes)) + ".</div>") if notes else ""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    mode = ("2-seed ensemble" if use_ensemble else "single seed") + (", flip-TTA on" if tta else ", flip-TTA off")
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>TumorNetX report</title><style>{REPORT_CSS}</style></head><body>
<h1>🧠 Tumor<span>NetX</span> &mdash; MRI classification report</h1>
<div class="meta">Generated {now} &middot; File: {_html.escape(name)}</div>
<div class="res"><div class="big">{CLASS_NAMES[top]}</div>
<div>Probability {p * 100:.1f}% &middot; {confidence_level(p)}</div>
<div class="meta" style="margin-top:6px">{_html.escape(CLASS_INFO[CLASS_NAMES[top]])}</div></div>
{note_html}
<h2>Class probabilities</h2><table><tr><th>Class</th><th>Probability</th></tr>{rows}</table>
<h2>Images</h2>{imgs}
<div class="warn"><b>Important: this result is not 100% accurate.</b> TumorNetX reached {TEST_ACC} accuracy on its locked test set, so roughly 1 image in 9 (about 11%) can be classified wrongly, even when the confidence looks high. Accuracy also varies with the image source (66.9% on one internal source, 95.5% on the other; 96.87% on an external cohort, zero-shot). This report is not a diagnosis. Every case must be reviewed by a qualified radiologist.</div>
<h2>Model</h2><div class="meta">ConvNeXt-T + BEiT-B/16 hybrid (AFH-Net), concat fusion, input 320&times;320. Run mode: {mode}. Weights: {_html.escape(WEIGHTS_REPO)}.</div>
<div class="foot">TumorNetX is a research prototype. It is not a medical device and must not be used for clinical decisions. Do not upload identifiable patient data.</div>
<button class="btn noprint" onclick="window.print()">Print / Save as PDF</button>
</body></html>"""


def print_button(report_html: str) -> None:
    payload = json.dumps(report_html).replace("</", "<\\/")
    components.html(
        """<button id="p" style="padding:9px 18px;border:0;border-radius:10px;background:#0f766e;color:#fff;
font-size:15px;cursor:pointer;font-family:sans-serif;">🖨️ Print report</button>
<script>
const R = __REPORT__;
document.getElementById('p').onclick = function () {
  const w = window.open('', '_blank');
  if (!w) { alert('Please allow pop-ups for this site, or use the Download button.'); return; }
  w.document.write(R); w.document.close(); w.focus();
  setTimeout(function () { w.print(); }, 500);
};
</script>""".replace("__REPORT__", payload),
        height=56,
    )


ABOUT_HTML = f"""
<div class="sec" style="margin-top:.4rem">About TumorNetX</div>
<div class="lead">TumorNetX looks at a brain MRI slice and estimates which of four classes it most resembles:
Glioma, Meningioma, Pituitary tumor, or No Tumor. It is a research prototype built for a thesis, to show how two
kinds of neural networks can work together.</div>

<div class="sec">How it works</div>
<div class="steps">
  <div class="step"><b class="n">1</b><div class="h">Prepare</div><div class="t">The brain is cropped, the image is resized to 320&times;320 and cleaned
  (uneven brightness removed, contrast improved).</div></div>
  <div class="step"><b class="n">2</b><div class="h">Analyse</div><div class="t">Two networks read the image: a CNN (ConvNeXt-T) and a vision
  transformer (BEiT-B/16). Their findings are combined.</div></div>
  <div class="step"><b class="n">3</b><div class="h">Report</div><div class="t">You get a probability for each class and a Grad-CAM map that shows
  which regions influenced the decision.</div></div>
</div>

<div class="sec">At a glance</div>
<div class="cards">
  <div class="card"><div class="k">Classes</div><div class="v">4</div><div class="d">Glioma, Meningioma, Pituitary, No Tumor</div></div>
  <div class="card"><div class="k">Input</div><div class="v">320&times;320</div><div class="d">single MRI slice</div></div>
  <div class="card"><div class="k">Backbones</div><div class="v">CNN + ViT</div><div class="d">ConvNeXt-T and BEiT-B/16</div></div>
  <div class="card"><div class="k">Test accuracy</div><div class="v">{TEST_ACC}</div><div class="d">2,027 locked test images</div></div>
  <div class="card"><div class="k">External test</div><div class="v">96.87%</div><div class="d">PMRAM, 6,617 images, zero-shot</div></div>
</div>

<div class="sec">Data</div>
<div class="plain">Training used two internal sources (primary_512 and secondary_mri) with a leakage-checked split:
5,273 training, 874 validation and 2,027 locked test images. The external PMRAM set was never used for training or
model selection.</div>

<div class="sec">Please keep in mind</div>
<div class="warn" style="margin-top:0">⚠️ TumorNetX reaches {TEST_ACC}, not 100%, so wrong classifications do happen.
Accuracy changes with scanner, protocol and image source (66.9% on one internal source, 95.5% on the other).
The output is a probability, not a diagnosis, and a radiologist must review every case.
This public demo is for research only: please do not upload images that identify a patient.</div>

<div class="sec">License</div>
<div class="plain">Code: MIT. Model weights: CC BY-NC 4.0 (non-commercial research use).</div>
"""


def clear_all() -> None:
    p = st.session_state.get("pasted")
    if p:
        st.session_state["paste_ignore"] = hashlib.md5(p).hexdigest()
    st.session_state["up_n"] = st.session_state.get("up_n", 0) + 1
    for k in ("pasted", "latest_src", "h_upload", "h_paste", "res_key", "res"):
        st.session_state.pop(k, None)


tab_predict, tab_perf, tab_about = st.tabs(["🔎 Classify", "📊 Performance", "📄 About"])

# -------------------------------------------------------------------------------- classify
with tab_predict:
    c1, c2, c3 = st.columns(3)
    use_ensemble = c1.checkbox("2-seed ensemble (slower)", value=False,
                               help="Paper mode. Averages seed 42 and seed 43. Uses more memory.")
    tta = c2.checkbox("Flip-TTA", value=True, help="Also looks at the mirrored image. Slightly more accurate, a bit slower.")
    show_cam = c3.checkbox("Grad-CAM", value=True, help="Shows where the model looked.")

    uploaded = st.file_uploader(
        "Add a brain MRI slice: drag & drop or browse",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        help="Use a de-identified image. Do not upload patient data.",
        key=f"up_{st.session_state.get('up_n', 0)}",
    )

    if paste_image_button is not None:
        try:
            res = paste_image_button("📋 Paste image from clipboard", background_color="#0f766e",
                                     hover_background_color="#115e59", key="paste_btn")
            if res is not None and res.image_data is not None:
                buf = io.BytesIO()
                res.image_data.convert("RGB").save(buf, format="PNG")
                pb = buf.getvalue()
                if hashlib.md5(pb).hexdigest() != st.session_state.get("paste_ignore"):
                    st.session_state["pasted"] = pb
        except Exception:
            pass

    # use whichever image (upload or paste) is the newest
    cands, names = {}, {}
    if uploaded is not None:
        cands["upload"], names["upload"] = uploaded.getvalue(), uploaded.name
    if st.session_state.get("pasted"):
        cands["paste"], names["paste"] = st.session_state["pasted"], "pasted image"
    latest = st.session_state.get("latest_src")
    for src in ("upload", "paste"):
        if src not in cands:
            st.session_state.pop("h_" + src, None)
            continue
        h = hashlib.md5(cands[src]).hexdigest()
        if st.session_state.get("h_" + src) != h:
            st.session_state["h_" + src] = h
            latest = src
    st.session_state["latest_src"] = latest
    src = latest if latest in cands else (next(iter(cands)) if cands else None)
    data = cands.get(src)
    fname = names.get(src, "")

    if data is None:
        st.markdown('<div class="hint">Add an MRI image to see the predicted class, probabilities and Grad-CAM.</div>',
                    unsafe_allow_html=True)
    else:
        st.button("✖ Clear image", on_click=clear_all)
        try:
            preview = Image.open(io.BytesIO(data)).convert("RGB")
        except Exception:
            preview = None

        level, reasons = input_check(data)
        go = True
        if level == "bad":
            if preview is not None:
                st.image(preview, caption="Your image", width=260)
            st.markdown(
                '<div class="bad">🚫 <b>This image is not consistent with a brain MRI / tumor analysis.</b><br>'
                + "It looks unrelated to a brain MRI scan: " + "; ".join(reasons) + ". "
                "TumorNetX only works on brain MRI slices (Glioma, Meningioma, Pituitary, No Tumor). "
                "Any tumor result for this image would be meaningless, so no prediction is shown. "
                "Please upload a grey-scale brain MRI slice.</div>",
                unsafe_allow_html=True,
            )
            go = st.checkbox("Analyse anyway (the result will NOT be meaningful)", key="override")

        if go:
            notes = list(reasons) if level in ("warn", "bad") else []
            if level == "bad":
                notes.insert(0, "This image does not look like a brain MRI, so the result below is not meaningful")
            try:
                key = (hashlib.md5(data).hexdigest(), use_ensemble, tta, show_cam)
                if st.session_state.get("res_key") != key:
                    with st.spinner("Loading the model (the first start takes a few minutes)..."):
                        predictor = get_predictor(use_ensemble)
                    predictor.tta = tta
                    with st.spinner("Analysing..."):
                        probs = predictor.predict(data)
                    panels = None
                    if show_cam:
                        with st.spinner("Computing Grad-CAM..."):
                            base, cc, cv_, fu = predictor.gradcam(data, target=int(probs.argmax()))
                            panels = np.concatenate(
                                [np.repeat(base[..., None], 3, axis=2), overlay(base, cc), overlay(base, cv_), overlay(base, fu)], axis=1)
                    st.session_state["res"] = dict(probs=probs, panels=panels, device=predictor.device_name)
                    st.session_state["res_key"] = key
                res = st.session_state["res"]
                probs, panels = res["probs"], res["panels"]
                top = int(probs.argmax())
                if float(probs[top]) < 0.55:
                    notes.append("the model is unsure about this image (top probability below 55%)")

                left, right = st.columns(2, gap="large")
                if preview is not None:
                    left.image(preview, caption="Your image", use_container_width=True)
                right.markdown(
                    f'<div class="top">{CLASS_NAMES[top]}<small>{probs[top] * 100:.1f}% probability</small></div>' + bars_html(probs),
                    unsafe_allow_html=True,
                )
                st.markdown(notice_html(notes) + summary_html(probs), unsafe_allow_html=True)

                if panels is not None:
                    st.image(panels, caption="Grad-CAM (target = predicted class): model input | ConvNeXt-T | BEiT-B | fused",
                             use_container_width=True)

                report = build_report(fname or "image", preview, probs, use_ensemble, tta, panels, notes)
                b1, b2 = st.columns(2)
                with b1:
                    print_button(report)
                with b2:
                    st.download_button("⬇️ Download report (HTML)", data=report, file_name="TumorNetX_report.html", mime="text/html")
                st.caption("Print report: opens the report in a new tab. Choose “Save as PDF” in the print window to keep a PDF copy.")
                st.caption(f"Device: {res['device']} · {'2-seed ensemble' if use_ensemble else 'single seed'} · "
                           f"{'TTA on' if tta else 'TTA off'}")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                st.caption("If this is the first run, the model weights may still be downloading. Please try again in a moment.")

# -------------------------------------------------------------------------------- performance
with tab_perf:
    st.subheader("Reported performance")
    st.caption(
        "H5 Proposed (concat fusion + robust training, 2-seed ensemble, horizontal-flip TTA). "
        "Numbers are from the locked test set and the external PMRAM cohort."
    )
    a, b, c, d = st.columns(4)
    a.metric("Internal test accuracy", TEST_ACC)
    b.metric("Internal macro-F1", "89.00%")
    c.metric("Internal MCC", "85.49%")
    d.metric("Internal macro-AUC", "98.08%")
    a, b, c, d = st.columns(4)
    a.metric("PMRAM accuracy", "96.87%")
    b.metric("PMRAM macro-F1", "96.95%")
    c.metric("PMRAM MCC", "95.83%")
    d.metric("Test images", "2,027")
    st.markdown(
        """
**Comparison on the internal test set**

| Model | Accuracy |
|---|---:|
| ConvNeXt-T (CNN baseline) | 87.62% |
| BEiT-B/16 (ViT baseline) | 87.57% |
| Late fusion (soft vote) | 88.75% |
| **TumorNetX (H5 proposed)** | **89.05%** |
"""
    )
    st.caption(
        "PMRAM numbers are zero-shot (the model was not trained on PMRAM). "
        "Accuracy differs by image source: 66.9% on primary_512, 95.5% on secondary_mri."
    )

# -------------------------------------------------------------------------------- about
with tab_about:
    st.markdown(ABOUT_HTML, unsafe_allow_html=True)

st.markdown('<div id="quote">&ldquo;Every scan tells a story &mdash; TumorNetX helps read it.&rdquo;</div>', unsafe_allow_html=True)
st.markdown(
    '<div id="note"><b>Research prototype. Not a medical device and not for clinical use.</b> '
    "TumorNetX can be wrong, including confidently wrong. Do not use it for diagnosis or treatment decisions, "
    "and do not upload identifiable patient data.</div>",
    unsafe_allow_html=True,
)
