"""Build-Your-Own-ISP demo: a Gradio app that steps through a tiny camera pipeline.

Run locally with ``python app.py`` (or deploy the repo as a Hugging Face Space).
All image math lives in the :mod:`isp` package; this file only wires up the UI.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
from PIL import Image

from isp.bayer import BAYER_PATTERNS, DEMOSAIC_METHODS
from isp.color import DEFAULT_CCM
from isp.metrics import abs_diff_heatmap, psnr, ssim
from isp.pipeline import STAGE_LABELS, WB_MODES, ISPParams, run_pipeline, stage_preview
from isp.raw_io import load_raw
from isp.tone import GAMMA_MODES, HISTOGRAM_COLUMNS, histogram_stats
from isp.viz import render_histogram

ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = ROOT / "samples"
UPLOAD_CHOICE = "(use uploaded file)"
MAX_RGB_SIDE = 1600  # downscale large RGB uploads so sliders stay responsive

STAGE_KEYS: list[str] = list(STAGE_LABELS)


def list_samples(samples_dir: Path = SAMPLES_DIR) -> list[str]:
    """Names of bundled samples (``<name>_bayer.npy`` files)."""
    return sorted(p.name[: -len("_bayer.npy")] for p in samples_dir.glob("*_bayer.npy"))


def _ensure_samples() -> None:
    """Generate the bundled samples on first start if they are missing (e.g. fresh clone)."""
    if not list_samples():
        from scripts.generate_sample_bayer import main as generate

        generate([])


def _downscale_rgb_upload(path: str) -> str:
    """Shrink very large RGB uploads (keeps aspect ratio); returns a path to load."""
    try:
        with Image.open(path) as im:
            if im.mode in ("RGB", "RGBA", "P") and max(im.size) > MAX_RGB_SIDE:
                im = im.convert("RGB")
                im.thumbnail((MAX_RGB_SIDE, MAX_RGB_SIDE))
                small = Path(path).with_name(Path(path).stem + "_small.png")
                im.save(small)
                return str(small)
    except OSError:
        pass
    return path


def load_input(sample: str | None, upload: str | None) -> tuple[Any, ...]:
    """Load a bundled sample or an uploaded file and reset controls from its metadata.

    Returns:
        ``(state, black, white, pattern, wb_mode, r_gain, b_gain, ccm_enabled, reference, info_md)``
    """
    if upload and (sample == UPLOAD_CHOICE or not sample):
        path = _downscale_rgb_upload(upload)
        raw, meta = load_raw(path)
        reference = None
        source = f"uploaded file `{Path(upload).name}`"
    else:
        name = sample or list_samples()[0]
        raw, meta = load_raw(SAMPLES_DIR / f"{name}_bayer.npy")
        ref_path = SAMPLES_DIR / f"{name}_reference.jpg"
        reference = np.asarray(Image.open(ref_path).convert("RGB")) if ref_path.exists() else None
        source = f"bundled sample `{name}`"
    if raw.shape[0] % 2 or raw.shape[1] % 2:
        raw = raw[: raw.shape[0] // 2 * 2, : raw.shape[1] // 2 * 2]
    gains = [float(g) for g in meta.get("wb_gains", [1.0, 1.0, 1.0])]
    ccm = np.asarray(meta.get("ccm", DEFAULT_CCM), dtype=np.float32)
    state = {"raw": raw, "meta": meta, "ccm": ccm}
    note = (
        "  \nThis is an ordinary RGB photo converted to a **simulated Bayer** frame "
        "(linearised, CFA-sampled, 12-bit). It has no colour cast, so WB gains are 1 and the CCM is off."
        if meta.get("simulated_from_rgb")
        else ""
    )
    info = (
        f"Loaded {source}: **{raw.shape[1]}x{raw.shape[0]}**, dtype `{raw.dtype}`, "
        f"range {int(raw.min())}-{int(raw.max())}, pattern **{meta['pattern']}**, "
        f"black/white level {meta['black_level']}/{meta['white_level']}, "
        f"metadata WB gains R={gains[0]:.3f} B={gains[2]:.3f}.{note}"
    )
    return (
        state,
        float(meta["black_level"]),
        float(meta["white_level"]),
        str(meta["pattern"]),
        "metadata",
        gains[0],
        gains[2],
        bool(meta.get("ccm_enabled", True)),
        reference,
        info,
    )


def process(
    state: dict[str, Any] | None,
    black_level: float,
    white_level: float,
    pattern: str,
    demosaic_method: str,
    wb_mode: str,
    r_gain: float,
    b_gain: float,
    wb_in_cfa: bool,
    ccm_enabled: bool,
    ccm_strength: float,
    exposure_ev: float,
    gamma_mode: str,
    gamma: float,
    preview_gamma: bool,
    raw_view: str,
    hist_stage: str,
    reference: np.ndarray | None,
) -> tuple[Any, ...]:
    """Run the pipeline with the current controls and build every UI output.

    Returns:
        Five stage images, histogram image, stats rows, timing markdown, final output,
        comparison slider value, ISP output, reference, error map and metrics markdown.
    """
    empty = (None,) * 5 + (None, [], "Load a sample or upload a file to start.", None, None, None, None, None, "")
    if not state or "raw" not in state:
        return empty
    meta = state["meta"]
    if white_level <= black_level:
        white_level = black_level + 1
    gains = (r_gain, 1.0, b_gain) if wb_mode == "manual" else tuple(meta.get("wb_gains", (1.0, 1.0, 1.0)))
    params = ISPParams(
        black_level=black_level,
        white_level=white_level,
        pattern=pattern,
        demosaic_method=demosaic_method,
        wb_mode=wb_mode,
        wb_gains=gains,  # type: ignore[arg-type]
        wb_in_cfa=wb_in_cfa,
        ccm_enabled=ccm_enabled,
        ccm=state["ccm"],
        ccm_strength=ccm_strength,
        exposure_ev=exposure_ev,
        gamma_mode=gamma_mode,
        gamma=gamma,
    )
    res = run_pipeline(state["raw"], params)
    stage_imgs = [stage_preview(res, k, pattern, preview_gamma, raw_view) for k in STAGE_KEYS]

    key = next((k for k, v in STAGE_LABELS.items() if v == hist_stage), "gamma")
    hist_src = res.stages[key]
    stats = histogram_stats(hist_src if key != "gamma" else res.output.astype(np.float32) / 255.0)
    hist_img = render_histogram(stats, width=640, height=220)

    g = res.applied_wb_gains
    rows = "\n".join(f"| {k.replace('_', ' ')} | {v:.2f} |" for k, v in res.timings_ms.items())
    timing_md = (
        f"| stage | ms |\n|---|---:|\n{rows}\n| **total** | **{res.total_ms:.2f}** |\n\n"
        f"Applied WB gains: R={g[0]:.3f}, G={g[1]:.3f}, B={g[2]:.3f}"
        + (" (applied on the Bayer mosaic)" if wb_in_cfa else "")
    )

    out = res.output
    cmp_img = ref_img = err_img = slider = None
    metrics_md = "No reference image. Pick a bundled sample or upload a reference JPEG of the same scene."
    if reference is not None:
        ref = np.asarray(reference)[..., :3].astype(np.uint8)
        resized = ""
        if ref.shape[:2] != out.shape[:2]:
            ref = np.asarray(Image.fromarray(ref).resize((out.shape[1], out.shape[0]), Image.Resampling.LANCZOS))
            resized = " (reference was resized to match)"
        p_db, s_val = psnr(out, ref), ssim(out, ref)
        cmp_img, ref_img, err_img = out, ref, abs_diff_heatmap(out, ref, gain=4.0)
        slider = (out, ref)
        metrics_md = (
            f"### PSNR **{p_db:.2f} dB** · SSIM **{s_val:.4f}**{resized}\n"
            "Error map shows |ISP − reference| × 4 (black = identical). "
            "Try switching demosaic method or enabling *WB on mosaic* and watch the numbers."
        )
    return (*stage_imgs, hist_img, stats.as_rows(), timing_md, out, slider, cmp_img, ref_img, err_img, metrics_md)


INTRO = """
# 📷 Build-Your-Own-ISP
Upload a **RAW / simulated-Bayer** frame (`.npy`, 16-bit PNG/TIFF) — or any photo, which gets converted
to a simulated Bayer mosaic — and step through a minimal image signal processor:
**black level → demosaic → white balance → colour matrix → gamma**. Every slider re-runs the pipeline live.
"""

ABOUT = """
### What each stage does
1. **Black-level correction** – sensors report a non-zero value ("pedestal") in darkness. We subtract it and
   divide by `white − black` so values run from 0 to 1.
2. **Demosaic** – each pixel only saw R, G *or* B through its Bayer filter. *Bilinear* averages same-colour
   neighbours; *Malvar-He-Cutler* adds a gradient correction from the other channels (sharper, fewer fringes).
3. **White balance** – per-channel gains cancel the colour of the light. *metadata* uses the gains stored with
   the sample, *gray_world* assumes the scene averages to grey, *manual* uses the sliders.
   *WB on mosaic* applies the gains before demosaicing, as hardware ISPs do.
4. **Colour matrix (CCM)** – a 3×3 matrix converts the camera's colour space to linear sRGB, undoing filter cross-talk.
5. **Gamma / tone** – linear light looks dark on screens; the sRGB curve (or a power-law gamma) encodes it for display.

Intermediate stages are linear by default — that is why they look dark. Tick *Preview intermediates with sRGB
curve* to inspect them more easily.
"""


def build_demo() -> gr.Blocks:
    """Create the Gradio Blocks UI."""
    _ensure_samples()
    samples = list_samples()
    with gr.Blocks(title="Build-Your-Own-ISP") as demo:
        gr.Markdown(INTRO)
        state = gr.State()
        reference = gr.State()

        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                sample = gr.Dropdown(
                    samples + [UPLOAD_CHOICE], value=samples[0] if samples else UPLOAD_CHOICE, label="Input"
                )
                upload = gr.File(
                    label="…or upload RAW / Bayer (.npy, .png, .tif) or a photo",
                    file_types=[".npy", ".png", ".tif", ".tiff", ".jpg", ".jpeg"],
                    type="filepath",
                )
                info = gr.Markdown()
                with gr.Accordion("1 · Black level", open=True):
                    black = gr.Slider(0, 1024, value=64, step=1, label="Black level (DN)")
                    white = gr.Slider(255, 65535, value=4095, step=1, label="White level (DN)")
                    pattern = gr.Dropdown(list(BAYER_PATTERNS), value="RGGB", label="Bayer pattern")
                with gr.Accordion("2 · Demosaic", open=True):
                    method = gr.Radio(list(DEMOSAIC_METHODS), value="malvar", label="Method")
                with gr.Accordion("3 · White balance", open=True):
                    wb_mode = gr.Radio(list(WB_MODES), value="metadata", label="Mode")
                    r_gain = gr.Slider(0.25, 4.0, value=1.0, step=0.01, label="R gain (manual)")
                    b_gain = gr.Slider(0.25, 4.0, value=1.0, step=0.01, label="B gain (manual)")
                    wb_in_cfa = gr.Checkbox(False, label="Apply WB on the Bayer mosaic (before demosaic)")
                with gr.Accordion("4 · Colour matrix", open=False):
                    ccm_on = gr.Checkbox(True, label="Enable CCM")
                    ccm_strength = gr.Slider(0, 1, value=1.0, step=0.05, label="CCM strength (0 = identity)")
                with gr.Accordion("5 · Gamma / tone", open=False):
                    gamma_mode = gr.Radio(list(GAMMA_MODES), value="srgb", label="Curve")
                    gamma = gr.Slider(1.0, 3.0, value=2.2, step=0.05, label="Gamma (power mode)")
                    exposure = gr.Slider(-3, 3, value=0.0, step=0.1, label="Exposure (EV)")
                with gr.Accordion("Display", open=False):
                    preview = gr.Checkbox(False, label="Preview intermediates with sRGB curve")
                    raw_view = gr.Radio(["grayscale", "colorized"], value="grayscale", label="Raw Bayer view")

            with gr.Column(scale=3):
                with gr.Tabs():
                    with gr.Tab("Pipeline stages"):
                        with gr.Row():
                            imgs = [gr.Image(label=STAGE_LABELS[k], type="numpy", height=260) for k in STAGE_KEYS[:3]]
                        with gr.Row():
                            imgs += [gr.Image(label=STAGE_LABELS[k], type="numpy", height=260) for k in STAGE_KEYS[3:]]
                        with gr.Row():
                            with gr.Column(scale=3):
                                hist_stage = gr.Radio(
                                    list(STAGE_LABELS.values()), value=STAGE_LABELS["gamma"], label="Histogram of stage"
                                )
                                hist_img = gr.Image(label="Histogram", type="numpy", height=230)
                                stats_df = gr.Dataframe(
                                    headers=HISTOGRAM_COLUMNS, label="Statistics", interactive=False
                                )
                            with gr.Column(scale=2):
                                timing = gr.Markdown(label="Stage runtime")
                    with gr.Tab("Final output"):
                        final = gr.Image(label="ISP output (sRGB)", type="numpy", format="png")
                    with gr.Tab("Compare with reference"):
                        ref_upload = gr.Image(
                            label="Reference JPEG of the same scene (auto-filled for bundled samples)",
                            type="numpy",
                            height=200,
                        )
                        metrics_md = gr.Markdown()
                        slider = gr.ImageSlider(label="Drag: mini-isp ← → reference", type="numpy")
                        with gr.Row():
                            cmp_out = gr.Image(label="mini-isp output", type="numpy")
                            cmp_ref = gr.Image(label="Reference", type="numpy")
                            cmp_err = gr.Image(label="|error| × 4", type="numpy")
                    with gr.Tab("About"):
                        gr.Markdown(ABOUT)

        controls = [
            black,
            white,
            pattern,
            method,
            wb_mode,
            r_gain,
            b_gain,
            wb_in_cfa,
            ccm_on,
            ccm_strength,
            exposure,
            gamma_mode,
            gamma,
            preview,
            raw_view,
            hist_stage,
        ]
        proc_inputs = [
            state,
            black,
            white,
            pattern,
            method,
            wb_mode,
            r_gain,
            b_gain,
            wb_in_cfa,
            ccm_on,
            ccm_strength,
            exposure,
            gamma_mode,
            gamma,
            preview,
            raw_view,
            hist_stage,
            reference,
        ]
        proc_outputs = [*imgs, hist_img, stats_df, timing, final, slider, cmp_out, cmp_ref, cmp_err, metrics_md]
        load_outputs = [state, black, white, pattern, wb_mode, r_gain, b_gain, ccm_on, reference, ref_upload, info]

        def _expand(loaded: tuple[Any, ...]) -> tuple[Any, ...]:
            # reference goes to both the hidden state and the visible reference image
            return (*loaded[:9], loaded[8], loaded[9])

        def _load_sample(sample_v: str, upload_v: str | None) -> tuple[Any, ...]:
            if sample_v == UPLOAD_CHOICE and not upload_v:
                return (*[gr.update()] * 10, "Upload a file to use this option.")
            return _expand(load_input(sample_v, upload_v))

        def _load_upload(upload_v: str | None) -> tuple[Any, ...]:
            if not upload_v:
                return (gr.update(), *[gr.update()] * 11)
            return (UPLOAD_CHOICE, *_expand(load_input(UPLOAD_CHOICE, upload_v)))

        gr.on([demo.load, sample.input], _load_sample, [sample, upload], load_outputs).then(
            process, proc_inputs, proc_outputs
        )
        upload.upload(_load_upload, upload, [sample, *load_outputs]).then(process, proc_inputs, proc_outputs)
        ref_upload.upload(lambda im: im, ref_upload, reference).then(process, proc_inputs, proc_outputs)
        ref_upload.clear(lambda: None, None, reference).then(process, proc_inputs, proc_outputs)
        gr.on([c.change for c in controls], process, proc_inputs, proc_outputs, trigger_mode="always_last")
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"))
