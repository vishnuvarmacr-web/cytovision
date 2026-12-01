"""CYTOVISION — Streamlit application (UI only).

Run from the project root:
    .venv\\Scripts\\python.exe -m streamlit run app.py

Layout:
    left sidebar      brand, section navigation, image library / upload, analysis history
    main workspace    image metadata, processing status, the selected section (ui/sections.py)
    right inspector   analysis parameters, selected cell, diagnostics

All image processing lives in src/. This file collects settings, calls
src.pipeline.analyze() (cached), and hands the result to the section views.
"""

import hashlib
import json
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.ai_segmentation import ENGINES, cellpose_installed
from src.detection import DetectionConfig
from src.evaluation import REFERENCE_FORMATS, load_bbbc039_reference_mask, reference_labels_from_bytes
from src.image_io import ImageLoadError, load_image, load_image_from_bytes, to_display_rgb
from src.pipeline import AnalysisConfig, analyze
from src.preprocessing import COLOR_MODES, DENOISE_METHODS, POLARITY_OPTIONS, PreprocessingConfig
from src.segmentation import SPLIT_METHODS, THRESHOLD_METHODS, SegmentationConfig
from ui import components as ui
from ui import sections
from ui import theme

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = PROJECT_ROOT / "dataset" / "sample_images"
REFERENCE_DIR = PROJECT_ROOT / "dataset" / "reference_data"
BENCHMARK_FILES = (PROJECT_ROOT / "docs" / "benchmark_bbbc039.json", PROJECT_ROOT / "docs" / "benchmark_bbbc041.json")
SOURCES = ("Sample library", "Upload")
HISTORY_LIMIT = 8          # analyses remembered in the sidebar
UPLOAD_CACHE_LIMIT = 6     # uploaded files kept in memory so history entries can be reopened
UPLOAD_CACHE_MAX_BYTES = 40 * 1024 * 1024

st.set_page_config(page_title="CYTOVISION", page_icon=":material/biotech:", layout="wide",
                   initial_sidebar_state="auto")  # open on desktop, collapsed on phones
theme.inject_css()


# ---------------------------------------------------------------------------
# Cached computation (Streamlit re-runs this script on every interaction;
# caching means an image is only analysed again when the image or a setting changes)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=8)
def cached_load_bytes(data, filename):
    return load_image_from_bytes(data, filename)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_load_path(path_string):
    return load_image(path_string)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_analyze(pixels, settings):
    config = AnalysisConfig(
        preprocessing=PreprocessingConfig(**settings["preprocessing"]),
        segmentation=SegmentationConfig(**settings["segmentation"]),
        detection=DetectionConfig(**settings["detection"]),
        force_low_contrast=settings["force_low_contrast"],
        um_per_px=settings["um_per_px"],
        engine=settings["engine"],
    )
    return analyze(pixels, config)


@st.cache_data(show_spinner=False)
def sample_catalog():
    counts_file = REFERENCE_DIR / "reference_counts.csv"
    if not counts_file.exists():
        return pd.DataFrame(columns=["image_file", "reference_mask_file", "reference_count"])
    return pd.read_csv(counts_file)


@st.cache_data(show_spinner=False)
def benchmark_records():
    return tuple(json.loads(p.read_text(encoding="utf-8")) if p.exists() else None for p in BENCHMARK_FILES)


# ---------------------------------------------------------------------------
# Settings keys (unchanged names, so saved widget state and tests keep working)
# ---------------------------------------------------------------------------
def defaults(config_class):
    return {f.name: f.default for f in fields(config_class)}


PRE_DEFAULTS = defaults(PreprocessingConfig)
SEG_DEFAULTS = defaults(SegmentationConfig)
DET_DEFAULTS = defaults(DetectionConfig)
SETTING_KEYS = [f"pre_{k}" for k in PRE_DEFAULTS] + [f"seg_{k}" for k in SEG_DEFAULTS] + \
               [f"det_{k}" for k in DET_DEFAULTS] + ["force_low_contrast", "use_calibration", "um_per_px", "engine"]


def reset_settings():
    for key in SETTING_KEYS:
        st.session_state.pop(key, None)


# ---------------------------------------------------------------------------
# Left sidebar: navigation, image library / upload, history
# ---------------------------------------------------------------------------
def sidebar_navigation():
    ui.label("Sections")
    with st.container(key="cv_nav"):
        return st.radio("Section", sections.SECTIONS, key="nav", label_visibility="collapsed")


def sidebar_image_source():
    """Returns (LoadedImage | None, reference dict, error | None, origin dict | None)."""
    ui.label("Image")
    with st.container(key="cv_source"):
        source = st.radio("Image source", SOURCES, key="source", horizontal=True, label_visibility="collapsed")
    reference = {"labels": None, "count": None, "source": None}

    if source == "Sample library":
        catalog = sample_catalog()
        if catalog.empty:
            return None, reference, "No sample images found in dataset/sample_images.", None
        by_file = catalog.set_index("image_file")
        choice = st.selectbox(
            "Sample image", list(catalog["image_file"]), key="sample",
            format_func=lambda f: f"{f.removesuffix('.tif')} · {int(by_file.loc[f, 'reference_count'])} ref. nuclei",
        )
        ui.note("BBBC039 fluorescence nuclei (U2OS), held-out test images with hand-drawn reference masks.")
        loaded = cached_load_path(str(SAMPLE_DIR / choice))
        mask_path = REFERENCE_DIR / by_file.loc[choice, "reference_mask_file"]
        if mask_path.exists():
            reference = {"labels": load_bbbc039_reference_mask(mask_path), "count": None,
                         "source": "BBBC039 hand-drawn annotation"}
        return loaded, reference, None, {"kind": "sample", "name": choice}

    upload = st.file_uploader("Drag and drop a microscopy image", type=["png", "jpg", "jpeg", "tif", "tiff"],
                              key="upload", help="PNG, JPG or TIFF (8/16-bit, grayscale or colour), up to 200 MB.")
    with st.expander("Reference annotation (optional)"):
        ui.note("Only provide this if you have a real annotation. CYTOVISION never invents reference data.")
        mask_upload = st.file_uploader("Reference mask", type=["png", "tif", "tiff"], key="ref_mask")
        mask_format = st.selectbox("Mask format", list(REFERENCE_FORMATS), format_func=REFERENCE_FORMATS.get,
                                   key="ref_format")
        manual_count = st.number_input("…or a manually counted reference total", min_value=0, value=0, step=1,
                                       key="ref_count", help="Leave at 0 if you do not have a manual count.")

    if upload is not None:
        data, name = upload.getvalue(), upload.name
        st.session_state.pop("reopen", None)
    elif st.session_state.get("reopen") in st.session_state.get("upload_cache", {}):
        name, data = st.session_state["upload_cache"][st.session_state["reopen"]]
        ui.note(f"Reopened from history: {name}. Drop a new file above to replace it.")
    else:
        return None, reference, None, None
    try:
        loaded = cached_load_bytes(data, name)
    except ImageLoadError as error:
        return None, reference, str(error), None

    if mask_upload is not None:
        try:
            labels = reference_labels_from_bytes(mask_upload.getvalue(), mask_format)
            if labels.shape != loaded.pixels.shape[:2]:
                st.error(f"Reference mask size {labels.shape[::-1]} does not match the image "
                         f"{loaded.pixels.shape[1::-1]}; it was ignored.")
            else:
                reference = {"labels": labels, "count": None, "source": f"uploaded mask ({mask_upload.name})"}
        except ValueError as error:
            st.error(f"Reference mask ignored: {error}")
    elif manual_count > 0:
        reference = {"labels": None, "count": int(manual_count), "source": "manual count entered by user"}
    return loaded, reference, None, {"kind": "upload", "name": name, "data": data}


def record_history(origin, result, settings):
    """Remember this analysis (most recent first). Uploaded files are cached so they can be reopened."""
    history = st.session_state.setdefault("history", [])
    file_id = origin["name"] if origin["kind"] == "sample" else hashlib.sha1(origin["data"]).hexdigest()[:12]
    entry_id = hashlib.sha1((file_id + json.dumps(settings, sort_keys=True, default=str)).encode()).hexdigest()[:12]
    if history and history[0]["id"] == entry_id:
        return
    if origin["kind"] == "upload" and len(origin["data"]) <= UPLOAD_CACHE_MAX_BYTES:
        cache = st.session_state.setdefault("upload_cache", {})
        cache[file_id] = (origin["name"], origin["data"])
        while len(cache) > UPLOAD_CACHE_LIMIT:
            cache.pop(next(iter(cache)))
    history[:] = [h for h in history if h["id"] != entry_id]
    history.insert(0, {"id": entry_id, "kind": origin["kind"], "name": origin["name"], "file_id": file_id,
                       "cells": result.cell_count, "seconds": result.seconds, "time": time.strftime("%H:%M")})
    del history[HISTORY_LIMIT:]


def _reopen(entry):
    if entry["kind"] == "sample":
        st.session_state["source"] = "Sample library"
        st.session_state["sample"] = entry["name"]
    else:
        st.session_state["source"] = "Upload"
        st.session_state["reopen"] = entry["file_id"]
    st.session_state["cell_pick"] = 0


def sidebar_history(current_id):
    ui.label("Analysis history")
    history = st.session_state.get("history", [])
    if not history:
        ui.note("Analyses you run in this session appear here.")
        return
    reopenable = st.session_state.get("upload_cache", {})
    # The list scrolls on its own only when it is taller than its space (see .st-key-cv_history).
    with st.container(key="cv_history"):
        for i, entry in enumerate(history):
            current = entry["id"] == current_id
            can_open = entry["kind"] == "sample" or entry["file_id"] in reopenable
            note = None if current or can_open else "upload again to reopen"
            # One row per entry: the text takes the width, the action keeps its own size.
            with st.container(key=f"cv_histrow_{i}", horizontal=True, vertical_alignment="center", gap="small"):
                ui.history_entry(entry["name"], entry["cells"], entry["seconds"], entry["time"], current, note)
                if not current and can_open:
                    st.button("Open", key=f"hist_{i}", on_click=_reopen, args=(entry,), type="tertiary",
                              icon=":material/history:", width="content",
                              help=f"Reopen {entry['name']}")


# ---------------------------------------------------------------------------
# Right inspector: parameters, selected cell, diagnostics
# ---------------------------------------------------------------------------
def inspector_parameters():
    """Collect all analysis settings into a plain dict (cache-friendly)."""
    ui.label("Parameters")
    group = st.container(key="cv_params")
    with group, st.expander("Preprocessing", icon=":material/tune:"):
        pre = {
            "color_mode": st.selectbox(
                "Colour handling", COLOR_MODES, key="pre_color_mode",
                format_func={"auto": "auto (stained slides → stain contrast)", "stain": "stain contrast",
                             "luminance": "grayscale brightness"}.get,
                help="Colour images only. Stain contrast = how much each pixel's colour differs from the "
                     "empty slide, so purple nuclei and pale cells both stand out. Grayscale images "
                     "always use brightness."),
            "mask_outside_field": st.toggle(
                "Ignore black area outside the eyepiece circle", value=PRE_DEFAULTS["mask_outside_field"],
                key="pre_mask_outside_field",
                help="Stained colour photos only. Cells cut by the circle edge are flagged like edge cells."),
            "polarity": st.selectbox("Cell polarity", POLARITY_OPTIONS, key="pre_polarity",
                                     help="auto = detect; bright = fluorescence; dark = brightfield. "
                                          "Not used with stain contrast (cells are bright by construction)."),
            "denoise_method": st.selectbox("Noise filter", DENOISE_METHODS, index=DENOISE_METHODS.index("gaussian"),
                                           key="pre_denoise_method"),
            "denoise_kernel": st.select_slider("Filter size (px)", [1, 3, 5, 7, 9], value=PRE_DEFAULTS["denoise_kernel"],
                                               key="pre_denoise_kernel"),
            "use_clahe": st.toggle("CLAHE contrast enhancement", value=PRE_DEFAULTS["use_clahe"], key="pre_use_clahe",
                                   help="Grayscale images only. On stained colour slides it would amplify "
                                        "background noise into false cells, so it is not applied there."),
            "clahe_clip_limit": st.slider("CLAHE clip limit", 0.5, 6.0, PRE_DEFAULTS["clahe_clip_limit"], 0.5,
                                          key="pre_clahe_clip_limit"),
            "clahe_tile_size": st.slider("CLAHE tiles per side", 2, 16, PRE_DEFAULTS["clahe_tile_size"],
                                         key="pre_clahe_tile_size"),
            "low_percentile": PRE_DEFAULTS["low_percentile"],
            "high_percentile": PRE_DEFAULTS["high_percentile"],
        }

    with group, st.expander("Segmentation", icon=":material/grain:"):
        installed = cellpose_installed()
        engine = st.selectbox(
            "Segmentation engine", ENGINES, key="engine",
            format_func=lambda e: "Classical (OpenCV)" if e == "classical"
            else "Cellpose (AI)" + ("" if installed else " — not installed, falls back"),
            help="The AI engine is optional. Without it, CYTOVISION uses the classical pipeline.",
        )
        method = st.selectbox("Threshold method", THRESHOLD_METHODS, key="seg_threshold_method")
        seg = {
            "threshold_method": method,
            "manual_threshold": st.slider("Manual threshold", 0, 255, SEG_DEFAULTS["manual_threshold"],
                                          key="seg_manual_threshold", disabled=method != "manual"),
            "adaptive_block_size": st.select_slider("Adaptive block size (px)", list(range(11, 202, 10)),
                                                    value=SEG_DEFAULTS["adaptive_block_size"],
                                                    key="seg_adaptive_block_size", disabled=method != "adaptive"),
            "adaptive_offset": st.slider("Adaptive offset", 0, 30, SEG_DEFAULTS["adaptive_offset"],
                                         key="seg_adaptive_offset", disabled=method != "adaptive"),
            "opening_radius": st.slider("Opening radius (px)", 0, 5, SEG_DEFAULTS["opening_radius"],
                                        key="seg_opening_radius"),
            "fill_holes": st.toggle("Fill holes", value=SEG_DEFAULTS["fill_holes"], key="seg_fill_holes"),
            "min_speck_area": st.slider("Remove specks below (px)", 0, 100, SEG_DEFAULTS["min_speck_area"],
                                        key="seg_min_speck_area"),
            "split_touching": st.toggle("Split touching cells (watershed)", value=SEG_DEFAULTS["split_touching"],
                                        key="seg_split_touching"),
            "split_method": st.selectbox(
                "Split method", SPLIT_METHODS, key="seg_split_method",
                format_func={"auto": "auto (intensity for stained, distance otherwise)",
                             "distance": "distance (cell shape)", "intensity": "intensity (stain seams)"}.get,
                help="distance: cell centres = widest points of the mask (tuned on BBBC039 nuclei). "
                     "intensity: centres = most strongly stained points; splits dense clumps along "
                     "lighter seams."),
            "min_seed_distance": st.slider("Min. distance between cell centres (px)", 2, 30,
                                           SEG_DEFAULTS["min_seed_distance"], key="seg_min_seed_distance",
                                           help="Used by the distance split method."),
            "distance_smoothing": st.slider("Distance-map smoothing", 0.0, 4.0, SEG_DEFAULTS["distance_smoothing"],
                                            0.5, key="seg_distance_smoothing"),
            "seed_contrast": st.slider("Seed contrast (intensity split)", 1, 40, SEG_DEFAULTS["seed_contrast"],
                                       key="seg_seed_contrast",
                                       help="A cell centre must be at least this many grey levels brighter than "
                                            "the seam to its neighbour. Higher = fewer splits."),
        }

    with group, st.expander("Detection", icon=":material/filter_alt:"):
        det = {
            "min_cell_area": st.slider("Minimum cell area (px²)", 0, 500, DET_DEFAULTS["min_cell_area"],
                                       key="det_min_cell_area"),
            "max_cell_area": st.number_input("Maximum cell area (px², 0 = none)", 0, 1_000_000,
                                             DET_DEFAULTS["max_cell_area"], step=100, key="det_max_cell_area"),
            "exclude_border_cells": st.toggle("Exclude cells touching the edge",
                                              value=DET_DEFAULTS["exclude_border_cells"],
                                              key="det_exclude_border_cells"),
        }
        force = st.toggle("Force analysis of low-contrast images", value=False, key="force_low_contrast",
                          help="By default, images where nothing stands out from the noise report 0 cells.")

    with group, st.expander("Calibration", icon=":material/straighten:"):
        use_cal = st.toggle("I know the pixel size", value=False, key="use_calibration")
        um = st.number_input("Micrometres per pixel", min_value=0.001, max_value=100.0, value=0.65, step=0.01,
                             format="%.3f", key="um_per_px", disabled=not use_cal)
        ui.note("Without a calibration, all measurements are in pixels. Use the value from your "
                "microscope or camera metadata.")
    with st.container(key="cv_reset"):
        st.button("Reset parameters to defaults", on_click=reset_settings, key="reset_params", type="tertiary",
                  icon=":material/restart_alt:")

    return {"preprocessing": pre, "segmentation": seg, "detection": det, "engine": engine,
            "force_low_contrast": force, "um_per_px": float(um) if use_cal else None}


def inspector_cell(result):
    ui.label("Selected cell")
    count = result.cell_count
    if count == 0:
        ui.note("No cells detected.")
        return
    if st.session_state.get("cell_pick", 0) > count:   # previous image had more cells
        st.session_state["cell_pick"] = 0
    st.number_input(f"Cell ID (1–{count}, 0 = none)", min_value=0, max_value=count, step=1, key="cell_pick",
                    help="Or click a row in the Detection / Morphology tables. The viewers zoom to the cell.")
    cell_id = st.session_state.get("cell_pick", 0)
    if not cell_id:
        ui.note("Choose a cell to see its measurements and highlight it in the image views.")
        return
    row = result.measurements.set_index("cell_id").loc[cell_id]
    calibrated = result.um_per_px is not None
    rows = [("Centre (x, y)", f"{row.centroid_x_px:.1f}, {row.centroid_y_px:.1f} px"),
            ("Area", f"{row.area_px2:.0f} px²"),
            ("Perimeter", f"{row.perimeter_px:.1f} px"),
            ("Equivalent diameter", f"{row.equivalent_diameter_px:.1f} px"),
            ("Circularity", f"{row.circularity:.3f}"),
            ("Bounding box", f"{row.bbox_width_px} × {row.bbox_height_px} px")]
    if calibrated:
        rows += [("Area (calibrated)", f"{row.area_um2:.2f} µm²"),
                 ("Eq. diameter (calibrated)", f"{row.equivalent_diameter_um:.2f} µm")]
    rows.append(("Touches image / field edge", "yes — size cut off" if row.touches_border else "no",
                 bool(row.touches_border)))
    ui.kv(rows)


def inspector_diagnostics(result):
    ui.label("Diagnostics")
    prep, seg, det = result.preprocessing, result.segmentation, result.detection
    threshold = "adaptive" if np.isnan(seg.threshold_value) else f"{seg.threshold_value:.0f} / 255"
    rows = [("Signal", "stain contrast" if prep.signal == "stain" else "grayscale"),
            ("Polarity", "n/a (stain)" if prep.signal == "stain" else ("dark → inverted" if prep.cells_were_dark
                                                                       else "bright")),
            ("Foreground contrast", f"{prep.contrast_sigma:.1f} σ", prep.low_contrast),
            ("Eyepiece field masked", "yes" if prep.field_mask is not None else "no"),
            ("Threshold", threshold),
            ("Split method", seg.split_method_used),
            ("Watershed seeds", int(seg.seeds.max())),
            ("Regions → cells", f"{seg.object_count} → {det.cell_count}")]
    rows += [(f"Rejected: {reason}", n) for reason, n in det.rejected.items() if n]
    rows += [("Engine", result.engine_used), ("Processing time", f"{result.seconds:.2f} s")]
    ui.kv(rows)


# ---------------------------------------------------------------------------
# Workspace header: metadata + processing status
# ---------------------------------------------------------------------------
def workspace_header(loaded, result):
    items = [("Size", f"{loaded.width} × {loaded.height} px"),
             ("Type", "RGB colour" if loaded.is_color else "grayscale"), ("Depth", loaded.bit_depth_note)]
    if result is not None:
        items += [("Scale", f"{result.um_per_px} µm/px" if result.um_per_px else "uncalibrated")]
    if result is None:
        ui.context_bar(loaded.filename, items)
        return
    skipped = any(w.startswith("Segmentation skipped") for w in result.warnings)
    stages = [("Loaded", "done"),
              ("Preprocessed", "warn" if result.preprocessing.low_contrast else "done"),
              ("Segmented", "skip" if skipped else "done"),
              (f"Detected · {result.cell_count} cells", "warn" if result.warnings else "done"),
              ("Measured", "skip" if result.cell_count == 0 else "done")]
    ui.context_bar(loaded.filename, items, stages, result.seconds)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    with st.sidebar:
        ui.brand()
        section = sidebar_navigation()
        loaded, reference, error, origin = sidebar_image_source()

    with st.container(key="cv_shell"):
        work_column, inspector_column = st.columns([3.4, 1.15], gap="small")
    work = work_column.container(key="cv_work")
    inspector = inspector_column.container(key="cv_inspector")
    with inspector:
        settings = inspector_parameters()

    result = display = None
    with work:
        if error:
            st.error(f"Image could not be used: {error}", icon=":material/error:")
        if loaded is not None:
            display = to_display_rgb(loaded.pixels)
            try:
                with st.spinner("Analysing image…"):
                    result = cached_analyze(loaded.pixels, settings)
            except ValueError as problem:
                st.error(f"Analysis failed: {problem}", icon=":material/error:")
            workspace_header(loaded, result)
        render_section(section, loaded, result, display, reference, settings)

    current_id = None
    if result is not None and origin is not None:
        record_history(origin, result, settings)
        current_id = st.session_state["history"][0]["id"]
        with inspector:
            inspector_cell(result)
            inspector_diagnostics(result)
    with st.sidebar:
        sidebar_history(current_id)


def render_section(section, loaded, result, display, reference, settings):
    if section == "Workspace":
        sections.workspace(loaded, result, display, benchmark_records())
        return
    if result is None:
        ui.page_head(section)
        ui.empty_state("No analysis yet", "Choose a sample image or upload your own in the left panel. "
                       "This section fills in automatically once the image is analysed.")
        return
    if section == "Preprocessing":
        sections.preprocessing(display, result)
    elif section == "Segmentation":
        sections.segmentation(display, result)
    elif section == "Detection":
        sections.detection(display, result, loaded.filename)
    elif section == "Morphology":
        sections.morphology(result)
    elif section == "Validation":
        sections.validation(display, result, reference)
    elif section == "Reports":
        sections.reports(loaded, display, result, reference)
    elif section == "AI Assistant":
        sections.assistant(loaded, result, reference, settings)


main()
