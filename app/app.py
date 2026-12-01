
import csv
import hashlib
import html
import io

import numpy as np
import pandas as pd
import streamlit as st

import inference

from config import (
    ARTIFACT_DIR,
    CALIBRATION_TEMPERATURE,
    CLASS_NAMES,
    GATE_CLASS_NAMES,
    IMG_SIZE,
    KL_DESCRIPTIONS,
    MAX_UPLOAD_MB,
    MODE_ENSEMBLE,
    MODE_LABELS,
    MODE_SINGLE,
    REFERRAL_REFERENCE,
    REFERRAL_THRESHOLD,
    SEVERITY_CLASS_NAMES,
    SUPPORTED_TYPES,
    required_files,
)

from explainability import compute_gradcam, overlay_heatmap
from preprocessing import ImageReadError, preprocess_bytes

# New knee X-ray validation system
from knee_validator import load_detector, validate_knee_image


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="KL-UHE | Knee OA Grading Research Demo",
    page_icon="🦴",
    layout="wide",
)


# ============================================================
# 2. APPLICATION DESIGN
# ============================================================

STYLE = """
<style>
.block-container {
    max-width: 1120px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

:root {
    --accent: #0F766E;
    --accent-soft: rgba(15,118,110,0.12);
    --line: rgba(127,127,127,0.28);
    --card: rgba(127,127,127,0.06);
}

.hero h1 {
    font-size: 2.6rem;
    margin: 0;
    letter-spacing: -0.02em;
}

.hero p {
    font-size: 1.05rem;
    opacity: 0.8;
    margin: 0.35rem 0 0.9rem 0;
}

.tag {
    display: inline-block;
    padding: 0.18rem 0.7rem;
    margin-right: 0.4rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid var(--line);
    background: var(--card);
}

.tag.accent {
    background: var(--accent-soft);
    border-color: var(--accent);
    color: var(--accent);
}

.pipeline {
    display: flex;
    gap: 0.6rem;
    margin: 1.1rem 0 1.4rem;
    flex-wrap: wrap;
}

.pipe-item {
    flex: 1 1 160px;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 0.75rem 0.9rem;
    background: var(--card);
}

.pipe-item b {
    display: block;
    font-size: 0.95rem;
}

.pipe-item span {
    font-size: 0.8rem;
    opacity: 0.75;
}

.pipe-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.6rem;
    height: 1.6rem;
    border-radius: 50%;
    background: var(--accent);
    color: white;
    font-weight: 700;
    font-size: 0.85rem;
    margin-bottom: 0.35rem;
}

.step-head {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.2rem;
}

.step-head .num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 2rem;
    height: 2rem;
    border-radius: 50%;
    background: var(--accent);
    color: white;
    font-weight: 700;
}

.step-head .title {
    font-size: 1.25rem;
    font-weight: 700;
}

.step-desc {
    opacity: 0.75;
    margin: 0 0 0.8rem 2.75rem;
    font-size: 0.93rem;
}

.chips {
    margin-top: 0.4rem;
}

.chip {
    display: inline-block;
    padding: 0.15rem 0.6rem;
    margin: 0 0.3rem 0.3rem 0;
    border-radius: 8px;
    font-size: 0.78rem;
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 600;
}

.chip.warn {
    background: rgba(217,119,6,0.15);
    color: #b45309;
}

.grade-card {
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 1.1rem 1.3rem;
    background: var(--card);
    height: 100%;
}

.grade-card .label {
    font-size: 0.82rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    opacity: 0.7;
    font-weight: 600;
}

.grade-card .grade {
    font-size: 3.4rem;
    font-weight: 800;
    line-height: 1.1;
    color: var(--accent);
}

.grade-card .desc {
    opacity: 0.8;
    font-size: 0.93rem;
    margin-top: 0.2rem;
}

.grade-card .meta {
    margin-top: 0.7rem;
    font-size: 0.85rem;
    opacity: 0.8;
}

.status-card {
    border-radius: 16px;
    padding: 1.1rem 1.3rem;
    height: 100%;
    border: 1px solid;
}

.status-card.review {
    background: rgba(217,119,6,0.10);
    border-color: rgba(217,119,6,0.55);
}

.status-card.ok {
    background: rgba(15,118,110,0.08);
    border-color: rgba(15,118,110,0.45);
}

.status-card.na {
    background: var(--card);
    border-color: var(--line);
}

.status-card .label {
    font-size: 0.82rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    opacity: 0.7;
    font-weight: 600;
}

.status-card .headline {
    font-size: 1.35rem;
    font-weight: 700;
    margin: 0.2rem 0 0.4rem;
}

.status-card .body {
    font-size: 0.9rem;
    opacity: 0.85;
}

.bars-title {
    font-weight: 700;
    margin-bottom: 0.15rem;
}

.bars-sub {
    font-size: 0.8rem;
    opacity: 0.7;
    margin-bottom: 0.6rem;
}

.bar-row {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin: 0.38rem 0;
}

.bar-label {
    width: 5.2rem;
    font-size: 0.85rem;
    font-weight: 600;
}

.bar-track {
    flex: 1;
    height: 0.8rem;
    border-radius: 999px;
    background: rgba(127,127,127,0.18);
    overflow: hidden;
}

.bar-fill {
    height: 100%;
    border-radius: 999px;
    background: rgba(15,118,110,0.45);
}

.bar-fill.top {
    background: var(--accent);
}

.bar-value {
    width: 3.4rem;
    text-align: right;
    font-size: 0.85rem;
    font-variant-numeric: tabular-nums;
}

.footer-note {
    opacity: 0.65;
    font-size: 0.82rem;
    margin-top: 1.5rem;
}
</style>
"""

st.markdown(STYLE, unsafe_allow_html=True)


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def show_image(image, caption=None):
    try:
        st.image(image, caption=caption, width="stretch")
    except Exception:
        st.image(
            image,
            caption=caption,
            use_container_width=True,
        )


def step_header(number, title, description):
    st.markdown(
        f'<div class="step-head">'
        f'<span class="num">{number}</span>'
        f'<span class="title">{html.escape(title)}</span>'
        f'</div>'
        f'<div class="step-desc">'
        f'{html.escape(description)}'
        f'</div>',
        unsafe_allow_html=True,
    )


def bars_html(title, subtitle, labels, values, highlight=None):
    rows = []

    for i, (label, value) in enumerate(zip(labels, values)):
        css = "bar-fill top" if i == highlight else "bar-fill"
        pct = float(np.clip(value, 0.0, 1.0)) * 100.0

        rows.append(
            f'<div class="bar-row">'
            f'<div class="bar-label">{html.escape(label)}</div>'
            f'<div class="bar-track">'
            f'<div class="{css}" style="width:{pct:.1f}%"></div>'
            f'</div>'
            f'<div class="bar-value">{pct:.1f}%</div>'
            f'</div>'
        )

    return (
        f'<div class="bars-title">{html.escape(title)}</div>'
        f'<div class="bars-sub">{html.escape(subtitle)}</div>'
        + "".join(rows)
    )


# ============================================================
# 4. LOAD TRAINED MODELS
# ============================================================

@st.cache_resource(show_spinner="Loading KL-UHE models...")
def get_bundle(mode):
    return inference.load_bundle(mode)


@st.cache_resource(show_spinner="Loading knee X-ray validator...")
def get_knee_validator():
    return load_detector()


# ============================================================
# 5. CSV EXPORT
# ============================================================

def build_csv(result, validator_score, validator_threshold):
    buffer = io.StringIO()
    writer = csv.writer(buffer)

    writer.writerow(["field", "value"])

    writer.writerow([
        "model_configuration",
        MODE_LABELS[result["mode"]],
    ])

    writer.writerow(["knee_validation", "Passed"])
    writer.writerow([
        "knee_validator_score",
        f"{validator_score:.6f}",
    ])
    writer.writerow([
        "knee_validator_threshold",
        f"{validator_threshold:.6f}",
    ])

    writer.writerow(["predicted_grade", result["grade"]])
    writer.writerow(["gate_decision", result["gate_label"]])

    for label, value in zip(
        GATE_CLASS_NAMES, result["gate_probs"]
    ):
        writer.writerow([
            f"gate_probability_{label}",
            f"{value:.6f}",
        ])

    for label, value in zip(
        CLASS_NAMES, result["five_probs"]
    ):
        writer.writerow([
            f"composed_score_{label}",
            f"{value:.6f}",
        ])

    writer.writerow([
        "gate_entropy_normalized_uncalibrated",
        f"{result['entropy_raw']:.6f}",
    ])

    if result["referral_available"]:
        writer.writerow([
            "gate_entropy_normalized_calibrated",
            f"{result['entropy_cal']:.6f}",
        ])
        writer.writerow([
            "referral_threshold",
            REFERRAL_THRESHOLD,
        ])
        writer.writerow([
            "flagged_for_review",
            result["referred"],
        ])

    writer.writerow([
        "notice",
        "Research prototype; not a diagnosis or medical device",
    ])

    return buffer.getvalue()


# ============================================================
# 6. RESULT VISUALIZATION
# ============================================================

def render_results(
    result,
    pre,
    cam_pack,
    validator_score,
    validator_threshold,
):
    grade = result["grade"]

    left, right = st.columns([1, 1.15], gap="large")

    # Predicted grade
    with left:
        st.markdown(
            f'<div class="grade-card">'
            f'<div class="label">Predicted KL grade</div>'
            f'<div class="grade">{html.escape(grade)}</div>'
            f'<div class="desc">'
            f'{html.escape(KL_DESCRIPTIONS[grade])}'
            f'</div>'
            f'<div class="meta">'
            f'Gate decision: '
            f'<b>{html.escape(result["gate_label"])}</b>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Uncertainty and referral status
    with right:
        if result["referral_available"]:
            value = result["entropy_cal"]

            if result["referred"]:
                css = "review"
                headline = "Flagged for clinical review"
                body = (
                    "Gate uncertainty is above the referral "
                    "threshold. The automated grade should "
                    "not be relied on."
                )
            else:
                css = "ok"
                headline = "Not flagged by the referral rule"
                body = (
                    "Gate uncertainty is at or below the "
                    "threshold. This does not confirm that "
                    "the grade is correct."
                )

            st.markdown(
                f'<div class="status-card {css}">'
                f'<div class="label">Referral status</div>'
                f'<div class="headline">{headline}</div>'
                f'<div class="body">{body}<br>'
                f'Calibrated gate entropy '
                f'<b>{value:.3f}</b> '
                f'vs threshold '
                f'<b>{REFERRAL_THRESHOLD:.4f}</b> '
                f'(raw entropy '
                f'{result["entropy_raw"]:.3f}).'
                f'</div></div>',
                unsafe_allow_html=True,
            )

        else:
            st.markdown(
                '<div class="status-card na">'
                '<div class="label">Referral status</div>'
                '<div class="headline">'
                'Referral rule unavailable'
                '</div>'
                '<div class="body">'
                'The threshold was derived for the full '
                'ensemble, so it is not applied in '
                'single-model mode.'
                f'<br>Raw normalized gate entropy: '
                f'{result["entropy_raw"]:.3f}'
                '</div></div>',
                unsafe_allow_html=True,
            )

    # Probability distributions
    st.write("")
    c1, c2, c3 = st.columns(3, gap="large")

    gate_highlight = result["gate_index"]

    severity_highlight = (
        result["grade_index"] - 2
        if result["grade_index"] >= 2
        else None
    )

    with c1:
        st.markdown(
            bars_html(
                "Stage 1 — Gate",
                "KL0 / KL1 / OA probabilities",
                GATE_CLASS_NAMES,
                result["gate_probs"],
                gate_highlight,
            ),
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            bars_html(
                "Stage 2 — Severity",
                "KL2–KL4 scores if the case is OA",
                SEVERITY_CLASS_NAMES,
                result["severity_probs"],
                severity_highlight,
            ),
            unsafe_allow_html=True,
        )

    with c3:
        st.markdown(
            bars_html(
                "Five-class score distribution",
                "Gate × severity",
                CLASS_NAMES,
                result["five_probs"],
                result["grade_index"],
            ),
            unsafe_allow_html=True,
        )

    top_composed = int(np.argmax(result["five_probs"]))

    if top_composed != result["grade_index"]:
        st.caption(
            f"Highest composed score: "
            f"{CLASS_NAMES[top_composed]}. "
            f"Displayed hard grade follows the original "
            f"hierarchical decision rule ({grade})."
        )

    # Grad-CAM
    st.write("")
    st.markdown("**Grad-CAM — Gate model explanation**")

    if cam_pack is not None:
        g1, g2, g3 = st.columns(3, gap="medium")

        with g1:
            show_image(pre.roi, "Model input (ROI)")

        with g2:
            show_image(
                cam_pack["heat"],
                "Grad-CAM heatmap",
            )

        with g3:
            show_image(
                cam_pack["overlay"],
                "Grad-CAM overlay",
            )

        st.caption(
            f"Computed using the "
            f"{cam_pack['architecture']} gate model. "
            "Heatmaps are exploratory model explanations, "
            "not clinical evidence."
        )

    else:
        st.caption(
            "Grad-CAM could not be generated "
            "for this image."
        )

    # Ordinal model outputs
    with st.expander("Ordinal threshold outputs"):
        st.write(
            f"P(severity ≥ KL3): "
            f"**{result['threshold_probs'][0]:.4f}**"
        )
        st.write(
            f"P(severity ≥ KL4): "
            f"**{result['threshold_probs'][1]:.4f}**"
        )

        st.caption(
            "The ordinal model predicts two thresholds. "
            "The original hard grading decision is preserved."
        )

    # Model details
    with st.expander("Model details"):
        st.write(
            f"Configuration: **{MODE_LABELS[result['mode']]}**"
        )
        st.write(f"Device: `{result['device']}`")

        members = pd.DataFrame(
            [
                [arch] + [
                    f"{100 * v:.1f}%"
                    for v in probs
                ]
                for arch, probs in zip(
                    result["architectures"],
                    result["member_gate_probs"],
                )
            ],
            columns=["Gate model"] + GATE_CLASS_NAMES,
        )

        st.dataframe(
            members,
            hide_index=True,
            use_container_width=True,
        )

        st.write(
            f"Knee validator score: "
            f"**{validator_score:.4f}**"
        )
        st.write(
            f"Knee validator threshold: "
            f"**{validator_threshold:.4f}**"
        )

        st.caption(
            "The knee validator is a separate input "
            "screening model. Its score is not a "
            "KL grade probability."
        )

    # Research limitations
    with st.expander("Referral rule and research limitations"):
        ref = REFERRAL_REFERENCE

        st.write(
            f"The gate referral rule uses temperature "
            f"scaling (T = "
            f"{CALIBRATION_TEMPERATURE:.4f}) "
            f"and an entropy threshold of "
            f"{REFERRAL_THRESHOLD:.4f}."
        )

        st.write(
            f"On the original study test set "
            f"({ref['test_images']:,} images), "
            f"{100 * ref['coverage']:.1f}% were retained."
        )

        st.write(
            f"Five-class error: "
            f"{100 * ref['error_non_referred']:.1f}% "
            f"among retained images and "
            f"{100 * ref['error_referred']:.1f}% "
            f"among referred images."
        )

        st.write(
            "These are original study results, "
            "not validation results for the new "
            "knee X-ray detector."
        )

        st.write(
            "The ROI crop is heuristic. "
            "The grading model has not been clinically "
            "validated. The new knee validation layer "
            "also requires independent evaluation."
        )

    # CSV export
    st.download_button(
        "Download result summary (CSV)",
        data=build_csv(
            result,
            validator_score,
            validator_threshold,
        ).encode("utf-8"),
        file_name="kl_uhe_result.csv",
        mime="text/csv",
    )


# ============================================================
# 7. SIDEBAR
# ============================================================

with st.sidebar:
    st.header("Model configuration")

    modes = inference.available_modes()

    if not modes:
        st.error("No complete set of checkpoints found.")
        selected_mode = None

    elif len(modes) == 1:
        selected_mode = modes[0]
        st.write(MODE_LABELS[selected_mode])

    else:
        selected_mode = st.radio(
            "Inference mode",
            modes,
            format_func=lambda m: MODE_LABELS[m],
        )

    st.caption(
        f"Device: `{inference.DEVICE}` | "
        f"Input: {IMG_SIZE} × {IMG_SIZE}"
    )

    st.divider()

    st.markdown("**Input validation**")
    st.write("Knee X-ray / Non-knee screening")

    st.divider()

    st.markdown("**KL-UHE hierarchy**")
    st.write("Gate: KL0 / KL1 / OA")
    st.write("Severity: KL2 / KL3 / KL4")

    st.divider()

    st.caption(
        "Uploaded images are processed in memory "
        "and are not saved by this application."
    )


# ============================================================
# 8. MAIN PAGE HEADER
# ============================================================

st.markdown(
    '<div class="hero">'
    '<h1>KL-UHE</h1>'
    '<p>Hierarchical Knee Osteoarthritis Grading '
    'with Image Validation and Uncertainty Support</p>'
    '<span class="tag accent">Research Prototype</span>'
    '<span class="tag">Knee X-ray Validation</span>'
    '<span class="tag">KL0–KL4</span>'
    '<span class="tag">Not a Medical Device</span>'
    '</div>',
    unsafe_allow_html=True,
)

st.warning(
    "This application is an academic research "
    "demonstration. It does not provide clinical "
    "diagnosis or treatment recommendations."
)

st.markdown(
    '<div class="pipeline">'
    '<div class="pipe-item">'
    '<div class="pipe-num">1</div>'
    '<b>Upload</b><span>Knee radiograph</span>'
    '</div>'
    '<div class="pipe-item">'
    '<div class="pipe-num">2</div>'
    '<b>Validate</b><span>Knee / Non-knee</span>'
    '</div>'
    '<div class="pipe-item">'
    '<div class="pipe-num">3</div>'
    '<b>Preprocess</b><span>CLAHE + ROI</span>'
    '</div>'
    '<div class="pipe-item">'
    '<div class="pipe-num">4</div>'
    '<b>Inference</b><span>KL-UHE model</span>'
    '</div>'
    '<div class="pipe-item">'
    '<div class="pipe-num">5</div>'
    '<b>Results</b><span>KL + Grad-CAM</span>'
    '</div>'
    '</div>',
    unsafe_allow_html=True,
)


# ============================================================
# 9. CHECK EXISTING KL-UHE CHECKPOINTS
# ============================================================

if selected_mode is None:
    st.error(
        "The trained KL-UHE checkpoints "
        "were not found."
    )

    st.write(
        "Place your original trained checkpoint "
        "files inside:"
    )

    st.code(str(ARTIFACT_DIR), language="text")

    for mode in (MODE_ENSEMBLE, MODE_SINGLE):
        with st.expander(MODE_LABELS[mode]):
            for path in required_files(mode):
                status = "✅" if path.is_file() else "❌"
                st.write(f"{status} {path.name}")

    st.stop()


# ============================================================
# 10. STEP 1 — UPLOAD IMAGE
# ============================================================

with st.container(border=True):
    step_header(
        1,
        "Upload a radiograph",
        f"Upload PNG, JPEG, BMP or TIFF "
        f"(maximum {MAX_UPLOAD_MB} MB).",
    )

    uploaded = st.file_uploader(
        "Knee radiograph",
        type=SUPPORTED_TYPES,
        label_visibility="collapsed",
    )

if uploaded is None:
    st.session_state.pop("analysis", None)
    st.info("Upload a knee radiograph to begin.")
    st.stop()

file_bytes = uploaded.getvalue()

if len(file_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
    st.error("Uploaded image exceeds the size limit.")
    st.stop()

# Unique image identifier
digest = hashlib.sha256(file_bytes).hexdigest()[:16]


# ============================================================
# 11. ORIGINAL PREPROCESSING
# ============================================================

if st.session_state.get("pre_digest") != digest:
    st.session_state.pop("analysis", None)

    try:
        st.session_state["pre"] = preprocess_bytes(
            file_bytes
        )

        st.session_state["pre_digest"] = digest
        st.session_state["pre_error"] = None

    except ImageReadError as exc:
        st.session_state["pre"] = None
        st.session_state["pre_digest"] = digest
        st.session_state["pre_error"] = str(exc)

    except Exception as exc:
        st.session_state["pre"] = None
        st.session_state["pre_digest"] = digest
        st.session_state["pre_error"] = (
            f"Image processing failed: "
            f"{type(exc).__name__}"
        )

if st.session_state.get("pre_error"):
    st.error(st.session_state["pre_error"])
    st.stop()

pre = st.session_state["pre"]

st.markdown("**Uploaded image preview**")

preview_col1, preview_col2, preview_col3 = st.columns(3)

with preview_col2:
    show_image(
        pre.gray,
        f"Image preview "
        f"({pre.gray.shape[1]} × {pre.gray.shape[0]})",
    )


# ============================================================
# 12. STEP 2 — NEW KNEE X-RAY VALIDATION
# ============================================================

with st.container(border=True):
    step_header(
        2,
        "Knee X-ray validation",
        "Verify that the uploaded image resembles "
        "a knee radiograph before KL grading.",
    )

    try:
        detector = get_knee_validator()

        with st.spinner("Validating knee X-ray..."):
            knee_ok, knee_score, knee_threshold = (
                validate_knee_image(
                    pre.gray,
                    detector,
                )
            )

    except Exception as exc:
        st.session_state.pop("analysis", None)

        st.error(
            "Knee X-ray validation is unavailable. "
            "KL grading has been blocked."
        )

        st.caption(
            f"Details: {type(exc).__name__}: {exc}"
        )

        st.info(
            "Complete Step C training and confirm that "
            "'knee_xray_detector.pth' exists in "
            "the artifacts folder."
        )

        st.stop()

    # Reject non-knee images
    if not knee_ok:
        st.session_state.pop("analysis", None)

        st.error(
            "Invalid or unsupported image: "
            "Unable to verify this image as a knee X-ray."
        )

        st.warning(
            "KL-UHE grading was not performed. "
            "Please upload a suitable knee radiograph."
        )

        st.caption(
            f"Validator score: {knee_score:.4f} | "
            f"Threshold: {knee_threshold:.4f}"
        )

        st.stop()

    # Knee image accepted
    st.success(
        "Preliminary knee X-ray screening passed."
    )

    st.caption(
        f"Validator score: {knee_score:.4f} | "
        f"Decision threshold: {knee_threshold:.4f}"
    )

    st.caption(
        "This is an experimental screening decision, "
        "not a clinical confirmation."
    )


# ============================================================
# 13. STEP 3 — PREPROCESSING DISPLAY
# ============================================================

with st.container(border=True):
    step_header(
        3,
        "Image preprocessing",
        "Grayscale → CLAHE → Canny-based ROI crop "
        "→ 224 × 224 → ImageNet normalization.",
    )

    q1, q2, q3 = st.columns(3)

    with q2:
        show_image(
            pre.roi,
            "ROI supplied to the KL-UHE models",
        )

    warn = pre.roi_method.startswith("Centre")

    chip_class = "chip warn" if warn else "chip"

    st.markdown(
        f'<div class="chips">'
        f'<span class="{chip_class}">'
        f'{html.escape(pre.roi_method)}'
        f'</span>'
        f'<span class="chip">CLAHE 2.0</span>'
        f'<span class="chip">{IMG_SIZE} × {IMG_SIZE}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if warn:
        st.warning(
            "The ROI locator used a centre-crop "
            "fallback. Check that the knee joint "
            "is visible in the displayed ROI."
        )

    st.caption(
        "The ROI crop is heuristic and is not "
        "validated anatomical segmentation."
    )


# ============================================================
# 14. STEP 4 — RUN KL-UHE INFERENCE
# ============================================================

with st.container(border=True):
    step_header(
        4,
        "Run hierarchical KL-UHE model",
        "Predict KL0–KL4 using the original "
        "gate and ordinal severity models.",
    )

    st.write(
        f"Model configuration: "
        f"**{MODE_LABELS[selected_mode]}**"
    )

    run = st.button(
        "Run KL-UHE analysis",
        type="primary",
    )

    if run:
        try:
            bundle = get_bundle(selected_mode)

            tensor = inference.image_to_tensor(
                pre.model_image
            )

            with st.spinner("Running KL-UHE inference..."):
                result = inference.predict(
                    bundle,
                    tensor,
                )

                # Grad-CAM explanation
                try:
                    cam = compute_gradcam(
                        bundle.gate_models[0],
                        tensor,
                        result["gate_index"],
                    )

                    heat, overlay = overlay_heatmap(
                        pre.roi,
                        cam,
                    )

                    cam_pack = {
                        "heat": heat,
                        "overlay": overlay,
                        "architecture": bundle.architectures[0],
                    }

                except Exception:
                    cam_pack = None

            # Save only current image analysis in session
            st.session_state["analysis"] = {
                "digest": digest,
                "mode": selected_mode,
                "result": result,
                "cam": cam_pack,
                "validator_score": knee_score,
                "validator_threshold": knee_threshold,
            }

        except FileNotFoundError as exc:
            st.error(str(exc))

        except (RuntimeError, KeyError, TypeError) as exc:
            st.error(
                "The KL-UHE checkpoints could not "
                "be loaded or used."
            )
            st.caption(str(exc))

        except Exception as exc:
            st.error(
                f"Inference failed: "
                f"{type(exc).__name__}: {exc}"
            )


# ============================================================
# 15. STEP 5 — SHOW RESULTS
# ============================================================

analysis = st.session_state.get("analysis")

if (
    analysis
    and analysis["digest"] == digest
    and analysis["mode"] == selected_mode
):
    with st.container(border=True):
        step_header(
            5,
            "Results and explanation",
            "KL grade, model scores, referral status, "
            "Grad-CAM and CSV export.",
        )

        render_results(
            result=analysis["result"],
            pre=pre,
            cam_pack=analysis["cam"],
            validator_score=analysis["validator_score"],
            validator_threshold=analysis["validator_threshold"],
        )


# ============================================================
# 16. FOOTER
# ============================================================

st.markdown(
    '<div class="footer-note">'
    'KL-UHE academic research prototype. '
    'The knee X-ray validator is an additional '
    'experimental input screening component. '
    'Its performance must be evaluated separately '
    'from the original KL-UHE grading results. '
    'Neither component is a clinically validated '
    'diagnostic medical device.'
    '</div>',
    unsafe_allow_html=True,
)
