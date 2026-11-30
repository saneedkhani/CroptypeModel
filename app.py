"""GeoCrop crop-type demo (Streamlit).

    streamlit run app.py            (from the repository root, with the environment activated)

Shows, for any validated run or production package in outputs/model/:
  * predictions for an uploaded pixel table (CSV / parquet with the 77 feature columns, optional cropland probability)
  * predictions for real Test A test pixels (needs src/data/processed/) next to the CDL label
  * per pixel: final crop type, confidence, cropland-gate decision, all class probabilities and the raw JSON output
  * the model card, validation / Test A / Test B scores and the current ranking (outputs/logs/test/ranking.csv)
Values are shown as computed; the raw JSON tab has the unrounded numbers (AGENTS.md "UI principles").
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.code.common import FEATURES, Paths, read_json  # noqa: E402
from src.code.engine import DEFAULT_CROPLAND_THRESHOLD, Predictor  # noqa: E402

paths = Paths(ROOT)
st.set_page_config(page_title="GeoCrop crop type", layout="wide")


def list_models() -> dict[str, dict]:
    out = {}
    for mp in sorted(paths.model.glob("*/export_manifest.json")):
        man = read_json(mp)
        if man.get("meta", {}).get("smoke"):
            continue
        f = man["export"].get("frozen") or man["export"]["export"]
        out[f"run {man['run']} - {man['model']} (val macro F1 {man['val_metrics']['macro_F1']:.3f})"] = dict(
            path=mp.parent / f, run=man["run"], manifest=man)
    for card in sorted((paths.model / "production").glob("*/model_card.json")):
        c = read_json(card)
        f = card.parent / "model" / ("model_frozen.pt" if (card.parent / "model" / "model_frozen.pt").exists() else "model_export.pt")
        out[f"package {c['package']} - {c['model']}"] = dict(path=f, run=c.get("metrics_run"), card=c)
    return out


@st.cache_resource
def load_predictor(path: str) -> Predictor:
    return Predictor(path, "auto")


def result_frame(pr: Predictor, out: dict) -> pd.DataFrame:
    df = pd.DataFrame(dict(used=out["used"], cdl_code=out["cdl_code"], crop_name=out["class_name"], confidence=out["confidence"]))
    for k in range(out["topk_index"].shape[1]):
        df[f"top{k + 1}"] = [pr.names[i] if i >= 0 else "" for i in out["topk_index"][:, k]]
        df[f"top{k + 1}_prob"] = out["topk_prob"][:, k]
    return df


def pixel_detail(pr: Predictor, x: np.ndarray, cp: float | None, threshold: float, label: str | None = None):
    P = pr.predict_proba(x[None])[0]
    used = cp is None or (np.isfinite(cp) and cp >= threshold)
    raw = dict(cropland_probability=None if cp is None else float(cp), cropland_threshold=threshold, cropland_gate_passed=bool(used),
               predicted_cdl_code=int(pr.codes[P.argmax()]) if used else 0, predicted_class=pr.names[int(P.argmax())] if used else None,
               confidence=float(P.max()) if used else None, true_class=label,
               probabilities={n: float(p) for n, p in sorted(zip(pr.names, P), key=lambda t: -t[1])})
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Crop type", raw["predicted_class"] or "ignored (not cropland)")
        st.metric("Confidence", "-" if raw["confidence"] is None else f"{raw['confidence']:.4f}")
        st.write(f"Cropland gate: probability {'not given' if cp is None else f'{cp:.4f}'} vs threshold {threshold} -> "
                 f"**{'used' if used else 'ignored'}**")
        if label is not None:
            st.write(f"CDL label: **{label}**")
    with c2:
        top = pd.DataFrame(dict(class_name=pr.names, probability=P)).sort_values("probability", ascending=False).head(10)
        st.bar_chart(top.set_index("class_name"))
    with st.expander("raw JSON output"):
        st.code(json.dumps(raw, indent=1))


models = list_models()
st.title("GeoCrop crop-type classification")
if not models:
    st.warning("No validated model yet. Train and validate a run first, e.g.\n\n"
               "`python -m src.code.train train --model tempcnn --from-hpo` then `python -m src.code.validate --run tempcnn_A_hpo`")
    st.stop()
with st.sidebar:
    choice = st.selectbox("Model", list(models))
    threshold = st.slider("Cropland gate threshold", 0.0, 1.0, float(DEFAULT_CROPLAND_THRESHOLD), 0.01)
    pick_p = paths.logs / "test" / "production_pick.json"
    if pick_p.exists():
        pick = read_json(pick_p)
        st.caption(f"Production pick ({pick['rule']}): **{pick['production_run']}** - {pick['reason']}")
sel = models[choice]
pr = load_predictor(str(sel["path"]))
tab_file, tab_test, tab_model, tab_rank = st.tabs(["Pixel table", "Test pixels", "Model", "Ranking"])

with tab_file:
    st.write(f"Upload a CSV / parquet with the {len(FEATURES)} feature columns ({FEATURES[0]} ... {FEATURES[-1]}).")
    up = st.file_uploader("pixel table", type=["csv", "parquet"])
    if up is not None:
        df = pd.read_parquet(up) if up.name.endswith(".parquet") else pd.read_csv(up)
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            st.error(f"{len(missing)} feature columns missing, e.g. {missing[:5]}")
        else:
            X = df[FEATURES].to_numpy(np.float32)
            bad = ~np.isfinite(X).all(1)
            if bad.any():
                st.error(f"{int(bad.sum())} rows with missing / non-finite features - fix them first")
            else:
                cands = ["(none: no cropland gate)"] + [c for c in df.columns if c not in FEATURES]
                ccol = st.selectbox("cropland probability column", cands)
                cp = None if ccol == cands[0] else df[ccol].to_numpy(np.float32)
                out = pr.predict(X, cp, threshold)
                res = pd.concat([df[[c for c in df.columns if c not in FEATURES]].reset_index(drop=True), result_frame(pr, out)], axis=1)
                st.write(f"{len(res):,} pixels | used {int(out['used'].sum()):,} | ignored by the gate {int((~out['used']).sum()):,}")
                st.dataframe(res, width="stretch")
                st.download_button("download predictions (CSV)", res.to_csv(index=False), "croptype_predictions.csv")
                i = st.number_input("pixel row for details", 0, len(res) - 1, 0)
                pixel_detail(pr, X[i], None if cp is None else float(cp[i]), threshold)

with tab_test:
    try:
        from src.code.dataset import PixelData

        data = PixelData(paths)
    except FileNotFoundError as e:
        st.info(f"Processed data not found ({e}).")
        data = None
    if data is not None:
        n = st.slider("number of Test A test pixels", 100, 20000, 2000, 100)
        seed = st.number_input("sample seed", 0, 10_000, 0)
        X, y, idx = data.get("A", "te", limit=int(n), seed=int(seed))
        out = pr.predict(X)
        names = data.classes("A")["index_to_name"]
        res = pd.concat([pd.DataFrame(dict(pixel=idx, label=[names[k] for k in y])), result_frame(pr, out)], axis=1)
        st.write(f"accuracy on these {len(res):,} pixels: **{float((res.label == res.crop_name).mean()):.4f}** "
                 "(the full Test A result is in the Model tab)")
        st.dataframe(res, width="stretch")
        i = st.number_input("row for details", 0, len(res) - 1, 0, key="test_row")
        pixel_detail(pr, X[i], None, threshold, names[int(y[i])])

with tab_model:
    st.subheader("Model")
    st.json(dict(file=str(sel["path"].relative_to(ROOT)), **{k: v for k, v in pr.meta.items() if k not in ("normaliser",)}))
    run = sel.get("run")
    tdir = paths.logs / "test" / str(run)
    if (tdir / "testA_metrics.json").exists():
        st.subheader(f"Test A ({run})")
        st.json(read_json(tdir / "testA_metrics.json")["metrics"])
        if (tdir / "testA_per_class.csv").exists():
            st.dataframe(pd.read_csv(tdir / "testA_per_class.csv"), width="stretch")
    if (tdir / "testB_summary.csv").exists():
        st.subheader(f"Test B - leave one area out ({run})")
        st.dataframe(pd.read_csv(tdir / "testB_summary.csv"), width="stretch")
    if "card" in sel:
        st.subheader("Package model card")
        st.json(sel["card"])

with tab_rank:
    rp = paths.logs / "test" / "ranking.csv"
    if rp.exists():
        st.dataframe(pd.read_csv(rp), width="stretch")
    else:
        st.info("No ranking yet: python -m src.code.test compare")
