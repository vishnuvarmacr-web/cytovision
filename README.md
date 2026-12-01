# CYTOVISION

**AI-powered microscopy image analysis and cellular intelligence platform**

TEAM 404 · VITAL X8 · Problem statement HTH-SW-03 (*CellScope AI*)

CYTOVISION detects, counts, segments and measures cells in microscopy images. It runs a
classical computer-vision pipeline (OpenCV, NumPy, SciPy) behind an interactive Streamlit
dashboard, and checks its estimates against hand-annotated reference data.

> **Not a diagnostic tool.** Counts and measurements are *estimates* from an automated
> algorithm. They are not medical results and not reference measurements.

---

## Contents

1. [Quick start](#1-quick-start)
2. [What it does](#2-what-it-does)
3. [How it works: the algorithms](#3-how-it-works-the-algorithms)
4. [Measured results](#4-measured-results)
5. [Engineering findings](#5-engineering-findings)
6. [Optional AI features](#6-optional-ai-features)
7. [Project structure](#7-project-structure)
8. [Common errors and fixes](#8-common-errors-and-fixes)
9. [Limitations](#9-limitations)
10. [Data and credits](#10-data-and-credits)

---

## 1. Quick start

Requirements: Windows 11, Python 3.13. Run all commands from the `CYTOVISION` folder.

**Set up once:**

```bash
py -3.13 -m venv .venv
```

```bash
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Start the dashboard** (it opens at http://localhost:8501):

```bash
.venv\Scripts\python.exe -m streamlit run app.py
```

**Analyse images from the command line** (results go to `outputs/`):

```bash
.venv\Scripts\python.exe cytovision.py "dataset\sample_images\*.tif"
```

**Run the tests:**

```bash
.venv\Scripts\python.exe -m pytest
```

**Reproduce the benchmark.** This needs the full BBBC039 dataset in `dataset/bbbc039/`;
see `dataset/SOURCE.md` for how to download it.

```bash
.venv\Scripts\python.exe scripts\evaluate_bbbc039.py --split all
```

---

## 2. What it does

| Requirement (HTH-SW-03) | Where it is done |
|---|---|
| Accept microscopy uploads (PNG, JPG, TIFF, including 16-bit) | `src/image_io.py`, sidebar |
| Image preprocessing | `src/preprocessing.py`, *Preprocessing* tab |
| Detect visible cells | `src/detection.py`, *Detection* tab |
| Estimate cell counts | *Overview* and *Detection* tabs |
| Cell segmentation (including touching cells) | `src/segmentation.py`, *Segmentation* tab |
| Morphological measurements | `src/measurements.py`, *Morphology* tab |
| Annotated images | `src/visualization.py`, *Detection* tab |
| Interactive dashboard | `app.py` (8 sections plus an optional AI assistant) |
| Validation against reference counts | `src/evaluation.py`, *Validation* tab |
| Export | *Reports* tab: annotated PNG, measurements CSV, summary CSV, label mask, text report |

**Units.** All measurements are in **pixels**. Micrometre values appear only after the user
enters a calibration (µm per pixel) from their microscope metadata.

**Validation.** Metrics appear only when a reference annotation exists: a BBBC039 sample, an
uploaded reference mask, or a manually entered count. Otherwise the app says
**"Not available"**.

---

## 3. How it works: the algorithms

```
image ─► load & validate ─► preprocess ─► segment ─► detect ─► measure ─► display / export / validate
          (Module A)         (Module B)    (Module C)  (Module D) (Module E)   (Modules G, H)
```

### Module A: image input (`src/image_io.py`)
- **Checks:** file type, empty or corrupted files, and size limits. Every problem gets a
  readable error message instead of a crash.
- **Bit depth:** 16-bit data is kept as 16-bit. The loader also reports when a 16-bit file
  really holds 12-bit camera data (as BBBC039 does).
- **Colour:** OpenCV loads colour as BGR, which is converted to RGB once. Unusual TIFFs fall
  back to the Pillow reader.

### Module B: preprocessing (`src/preprocessing.py`)
1. **Grayscale conversion.** Segmentation works on brightness, not colour.
2. **Percentile normalisation.** The 0.5–99.5th percentile range is stretched to 0–255, so a
   single hot pixel cannot set the scale. Without this, 12-bit data looks almost black.
3. **Polarity detection (our own method).** The median of the image is a background value.
   Cells form a "tail" of the histogram on one side of it. We measure how far the bright and
   dark tails reach in units of the image's own noise (σ, estimated robustly from differences
   between neighbouring pixels). The longer tail gives the polarity. If neither tail reaches
   8σ, nothing stands out from the noise and the image is treated as empty.
4. **Noise reduction.** Gaussian blur, or median blur for speckle noise.
5. **CLAHE.** Contrast enhancement applied tile by tile, so dim cells are not lost. A clip
   limit stops it from amplifying noise.

**Stained colour slides** (for example Giemsa- or Wright-stained blood smears) are detected
automatically: the brightest pixels are a light, near-neutral slide. These replace steps 1–3
with the following. Grayscale images never take this route.
- **Field of view.** A photo taken through an eyepiece has a black ring around the circular
  field. Dark pixels connected to the image edge are masked out, along with any separate bright
  strip such as a caption. Without this, the ring was over half the image, the polarity rule
  treated it as background, and the white gaps *between* cells were counted as cells.
- **Stain contrast.** Each pixel's colour difference from the empty slide (CIE Lab ΔE), so
  cells are bright by construction and no polarity decision is needed. All statistics
  (noise, contrast, Otsu threshold) are computed inside the field only.
- **Flat-field correction.** The slide colour is estimated *locally*, because brightfield
  lighting is rarely even.
  - **How:** a greyscale closing removes the darker cells, and nearby background pixels are
    averaged. This is done on a downsampled copy, so it is fast.
  - **Why:** with one global slide colour, the darker corners of the empty slide became
    hundreds of false specks.
- **No CLAHE.** CLAHE is applied to grayscale images only. On the stain-contrast channel it
  stretched JPEG noise in empty tiles to full brightness: one sparse BBBC041 field gave 8,063
  regions for 13 cells.

### Module C: segmentation (`src/segmentation.py`)
1. **Threshold.** Otsu's method (default) picks the brightness cut-off that best separates
   two pixel groups. Adaptive and manual thresholds are also available.
2. **Morphology.** An *opening* removes specks and thin bridges, holes left by nucleoli are
   filled, and blobs smaller than 15 px are removed.
3. **Distance transform.** Each cell pixel gets its distance to the background, so the
   centres of nuclei become peaks. The map is smoothed slightly to remove false peaks along
   ragged edges.
4. **Seeds.** Local maxima of the distance map, at least 7 px apart, give one seed per cell.
   A safety net gives a seed to any blob left without one, so no cell is lost.
5. **Watershed.** Starting from every seed, regions grow outwards in order of height, like
   water filling a landscape. Two regions meet at the neck between touching nuclei, and that
   is where the boundary is drawn.

**Intensity split (stained colour slides).** In a packed clump the mask has no background gaps,
so the distance map is a single hill and steps 3–4 cannot separate the cells. Stained cells,
however, are darkest in the centre and lighter along the seams between them.
- **Pale centres filled:** red blood cells are biconcave, so their stain forms a ring around a
  pale centre. A greyscale *hole filling* raises every pale area completely enclosed by stain
  to its rim, which gives one top per cell. A seam between two cells is not enclosed, so it
  stays.
- **Seeds:** *h-maxima* of the smoothed stain image. A peak becomes a seed only if it rises at
  least *Seed contrast* (default 8 grey levels) above the seam to a brighter neighbour.
- **Blur chosen from the image:** start with minimal blur. *n* seeds on a foreground of area
  *A* imply a cell radius of about √(A/πn), so re-blur at 0.3 × that radius and repeat until
  stable.
  - **Why it's safe:** texture can only add seeds, so the blur grows from the over-splitting
    side toward the cell scale.
  - **Why it's needed:** a fixed 1.5 px blur cut large textured cells into many pieces, and a
    shape-based size estimate failed on images containing only one clump.
- **Large cells:** seeds are found on a downsampled copy, which is much faster and finds the
  same seeds at that blur. The flood still runs on the full-resolution mask.
- **Flooding:** the watershed follows the inverted intensity. Slivers smaller than a quarter of
  a typical cell are merged into the neighbour they share the longest border with.

This depends on contrast rather than a pixel distance, so the same setting works for small
and large cells. *Split method* in the sidebar can force either method.

### Module D: detection (`src/detection.py`)
- **Filtering:** regions under 20 px are treated as debris. An optional maximum size and an
  option to exclude cells touching the image edge are also available.
- **Size-relative debris rule (stained colour slides):** regions smaller than 20 % of the
  *typical* cell area are also debris.
  - **Typical area:** the area-weighted median, i.e. the size of the region that holds the
    median foreground pixel. A thousand tiny specks hold almost no pixels, so they cannot drag
    it down.
  - **Why:** a fixed 20 px means nothing on a 2.7-megapixel image with 6,000 px cells.
  - **Grayscale:** keeps the validated 20 px rule.
- **One cell = one connected piece:** a label made of separate pieces would be drawn as two
  outlines with one ID, with a perimeter that doesn't match its area. Each piece therefore
  becomes its own region before filtering. Classical labels are always connected; this guards
  other engines, such as a Cellpose mask clipped to the field of view.
- **Rejected regions are kept and explained:** each has its outline, area, position and reason
  ("too small", "too large", "touching border"). The Detection tab can show them coloured by
  reason, with a table.
- **Readable IDs:**
  - Text size follows the cell size.
  - Each label tries the cell centre, then nearby positions. A label that would overlap
    another is hidden rather than drawn on top, and the number hidden is shown.
  - Small images are enlarged before drawing, so outlines and text stay sharp.
- **IDs:** cells are numbered 1…N in reading order, so the same image always gets the same IDs.
- **Cells at the edge:** they are kept but outlined in amber, because their size is cut off.
  Cells cut by the edge of an eyepiece field of view count as edge cells too.

### Module E: measurements (`src/measurements.py`)

| Measurement | Formula |
|---|---|
| Area | number of pixels |
| Perimeter | corrected chain code (Vossepoel & Smeulders, 1982) |
| Equivalent diameter | √(4·Area/π) |
| Circularity | 4·π·Area / Perimeter², capped at 1.0 |
| Bounding box | width × height of the smallest upright box |

### Module G: validation (`src/evaluation.py`)
- **Pixel level:**
  - IoU = overlap ÷ union of all cell pixels.
  - Dice = 2 × overlap ÷ (total predicted + total reference cell pixels).
- **Object level:** a detected cell *matches* a reference cell if their IoU is above 0.5.
  - Precision = matched ÷ detected.
  - Recall = matched ÷ reference.
  - F1 = the harmonic mean of precision and recall.
- **Count error:** estimated count − reference count. Count alone can hide errors (one
  missed cell plus one false cell gives a count error of 0), which is why F1 is reported too.

---

## 4. Measured results

**Dataset.** BBBC039: real fluorescence images of U2OS nuclei with hand-drawn reference
masks. It comes with fixed training, validation and test splits.

**Method.**
- Settings were chosen using the training and validation splits only.
- The test split was held out and used only to report results.
- Exact numbers and settings: `docs/benchmark_bbbc039.json`, generated with
  `scripts/evaluate_bbbc039.py`.

| Split | Images | F1 (IoU > 0.5) | Precision | Recall | Pixel IoU | Pixel Dice | Mean count error | Total estimated / reference |
|---|---|---|---|---|---|---|---|---|
| Training | 100 | 0.908 | 0.934 | 0.887 | 0.926 | 0.961 | 5.7 % | 11,357 / 12,001 |
| Validation | 50 | 0.913 | 0.935 | 0.893 | 0.927 | 0.962 | 4.9 % | 5,621 / 5,896 |
| **Test** | **50** | **0.909** | **0.940** | **0.885** | **0.929** | **0.963** | **6.8 %** | **5,390 / 5,720** |

**Measurement agreement on the test split.** We compared 4,258 matched cells that don't
touch the image edge. Each was measured twice with the same code: once on our outline and
once on the hand-drawn outline.

| Measurement | Average bias | Typical difference |
|---|---|---|
| Area | −0.3 % | 4.6 % |
| Perimeter | −0.4 % | 2.2 % |
| Circularity | +0.000 | 0.008 |

**Speed.** About 0.15–0.35 s per 520 × 696 image on a laptop CPU (i5-12450H).

**How to read these numbers.**
- They describe **this dataset only**: one cell line, one stain, one microscope. Performance
  on other images has not been measured.
- Overall, the pipeline **under-counts by about 5.8 %** on the test split, mostly because
  tight clusters of nuclei stay merged.

### Stained blood smears (BBBC041)

**Dataset.** BBBC041: Giemsa-stained malaria blood smears, with a hand-drawn **bounding box**
around every cell. About 97 % of the cells are red blood cells. There are no outlines, so this
measures **detection and counting**, not outline accuracy.
- **Matching rule:** a detected cell matches an annotated cell if their boxes have IoU > 0.5.
- **Script and results:** `scripts/evaluate_bbbc041.py`, with results in
  `docs/benchmark_bbbc041.json`.

| Images | F1 (box IoU > 0.5) | Precision | Recall | Median count error | Mean count error | Total counted / annotated |
|---|---|---|---|---|---|---|
| Training sample (40, fixed random) | 0.66 | 0.68 | 0.64 | 20.7 % | 21.3 % | 2,361 / 2,542 |
| **Test (120)** | **0.66** | **0.61** | **0.72** | **26.1 %** | **37.3 %** | **7,014 / 5,917** |

**How to read these numbers.**
- **Much weaker than BBBC039.** Overall the pipeline **over-counts by about 19 %** on the test
  images, and the per-image error is often 20–40 %. Treat colour-slide counts as rough
  estimates.
- **Not strictly held-out.** The fixes were chosen on the training sample. Then the first test
  run scored F1 0.21 with a mean count error of 1,001 %. Inspecting its worst test images showed
  that CLAHE was amplifying background noise, so CLAHE was then turned off for colour slides.
  That change also helped on the training sample (24 % → 21 % error), but because test images
  were looked at, the test numbers above are not a clean held-out measurement.
- **Different sources:** the test images come from a different source and camera than the
  training images.

---

## 5. Engineering findings

Each of these problems was found by testing on real data, then fixed and covered by a
regression test.

1. **Library watershed functions did not cut at the neck.**
   - `cv2.watershed` and `scipy.ndimage.watershed_ift` grow regions by the *difference*
     between neighbouring pixels, not by height.
   - On a distance map that difference is almost constant, so one seed flooded nearly
     everything. We confirmed this on a hand-checkable example.
   - **Fix:** we implemented Meyer's priority-flood watershed (about 30 lines, using Python's
     `heapq`).
2. **Empty fields produced phantom cells.**
   - Three BBBC039 images contain no nuclei, but percentile normalisation stretched their
     noise to full contrast, and the pipeline reported **265–369 "cells"**.
   - **Fix:** the noise-relative contrast check now reports 0 cells for such fields, with an
     explanation. A uniform image no longer becomes one giant "cell" either.
3. **Polarity.** The usual "the larger Otsu class is background" rule inverted those empty
   fields. **Fix:** the noise-relative tail rule made 0 polarity errors on 197 non-empty
   images and correctly flagged the 3 empty ones.
4. **Perimeter.** OpenCV's `arcLength` gives a perfect digital circle a circularity of only
   **0.91**. **Fix:** the Vossepoel–Smeulders estimator is within 1–3 % of 2πr for circles of
   radius 8 px or more.
5. **A stained blood-smear photo gave 13 "cells"** although far more were visible.
   - **Cause 1:** the black eyepiece ring covered 51 % of the image, so the median was in
     the ring. The polarity rule decided the cells were bright and segmented the white gaps
     between them.
   - **Cause 2:** a threshold over the whole image, and noise measured over the flat ring,
     were both distorted by it. A blank slide with a ring gave 121 phantom cells.
   - **Cause 3:** packed leukocytes could not be split by the distance map.
   - **Fix:** field-of-view mask, stain-contrast channel, field-only statistics and an
     intensity-seeded watershed. That photo has **no reference annotation**, so its count is
     only a visual check, not an accuracy figure. After all the fixes below it gives 67 cells.
   - **Grayscale unchanged:** the BBBC039 test split gives identical results (5,390 / 5,720
     cells, F1 0.909), and the label images of all 5 samples are identical.
6. **Real stained smears produced "hundreds of artificial regions".** BBBC041 showed what the
   synthetic tests and the single photo could not: the first version counted about 10× too
   many cells.
   - **Noise as cells:** uneven lighting, plus CLAHE stretching noise in empty tiles, turned
     background into specks. **Fix:** flat-field correction, and no CLAHE on stain contrast.
   - **Red cells cut into pieces:** their pale centres give a ring of intensity peaks.
     **Fix:** greyscale hole filling before seed finding.
   - **Large textured cells over-split:** a fixed 1.5 px blur kept every chromatin granule as
     a peak. **Fix:** a blur chosen from the image's own seed density, and merging slivers into
     their neighbour.
   - **Fixed 20 px debris limit:** meaningless at 2.7 megapixels. **Fix:** a size-relative
     debris rule for colour slides.
   - **Too slow:** greyscale reconstruction took up to a minute per image. **Fix:** seeds are
     found on a downsampled copy when cells are large (2–4 s per image).
   - **Result:** test mean count error went from 1,001 % to 37 % (median 26 %).

---

## 6. Optional AI features

The core app needs neither of these.

**Claude explanation assistant** (*AI Assistant* tab, `src/claude_client.py`).
- **What it does:** explains the results in plain language using the Claude API
  (`claude-opus-5-5`).
- **What it sees:** only the numbers CYTOVISION computed. It never sees the image.
- **Its rules:** it is instructed never to invent values, to say "not available" when data
  is missing, and to give no medical interpretation.
- **To enable it:** create a file `.env` containing `ANTHROPIC_API_KEY=...`. The file is
  git-ignored, so the key is never committed. Without a key, the tab explains how to set it up.

**Cellpose AI segmentation** (`src/ai_segmentation.py`).
- **Status:** supported as an optional engine with automatic fallback to the classical
  pipeline, but **not installed**.
- **Why:** it would need about 1.44 GB of downloads, would run on the CPU only, and would add
  a conflicting second copy of OpenCV. The older Cellpose 3 would require downgrading NumPy.
- **Details:** `docs/AI_SEGMENTATION.md`.

---

## 7. Project structure

```
CYTOVISION/
├── app.py                     Streamlit app: sidebar, inspector, data flow (UI only)
├── ui/                        sections, zoom/pan viewer, components, theme + styles.css
├── cytovision.py              command-line runner
├── requirements.txt           exact versions, tested in a fresh environment
├── .streamlit/config.toml     dark charcoal + teal theme
├── src/
│   ├── image_io.py            Module A: loading and validation
│   ├── preprocessing.py       Module B
│   ├── segmentation.py        Module C (including our watershed)
│   ├── detection.py           Module D
│   ├── measurements.py        Module E
│   ├── ai_segmentation.py     Module F (optional, with fallback)
│   ├── evaluation.py          Module G: metrics and reference-mask loading
│   ├── visualization.py       outlines, IDs, overlays
│   ├── reporting.py           PNG / CSV / text exports
│   ├── claude_client.py       Module I (optional)
│   └── pipeline.py            analyze(): the one function every entry point calls
├── scripts/evaluate_bbbc039.py   benchmark on the BBBC039 splits
├── tests/                     pytest suite (synthetic images with known answers, plus real samples)
├── dataset/
│   ├── sample_images/         5 BBBC039 test-split images
│   ├── reference_data/        their reference masks and counts
│   └── SOURCE.md              licence, citation, download instructions
└── docs/                      benchmark JSON, AI investigation, demo script
```

---

## 8. Common errors and fixes

| Error | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'cv2'` | the wrong Python is running | In VS Code: Ctrl+Shift+P → *Python: Select Interpreter* → `.venv\Scripts\python.exe` |
| `ModuleNotFoundError: No module named 'src'` | run from the wrong folder | `cd` into the `CYTOVISION` folder first |
| `streamlit` is not recognised | the venv is not activated | use `.venv\Scripts\python.exe -m streamlit run app.py` |
| "The file could not be decoded" | the file is corrupted or not a real image | re-export it as PNG or TIFF |
| "Low contrast … reporting 0 cells" | nothing in the image stands out from the noise | check that it is the right channel; or turn on *Force analysis of low-contrast images* |
| Far too many or too few cells | settings don't suit this image | try a different polarity, threshold method, *Min. distance between cell centres*, or *Minimum cell area* |
| Touching cells counted as one | seeds are too far apart | lower *Min. distance between cell centres* (distance split) or *Seed contrast* (intensity split) |
| One cell split into pieces | too many seeds | raise *Min. distance between cell centres* or *Distance-map smoothing* (distance split), or *Seed contrast* (intensity split) |
| Stained colour image: white background counted as cells | colour photo analysed as plain brightness | set *Colour handling* to *stain contrast* |
| `[ERROR] IHDR chunk…` printed by OpenCV | a corrupted PNG was uploaded | harmless: CYTOVISION reports it as a friendly error |
| `TypeError … unexpected keyword argument` right after editing code | Streamlit reloads `app.py` on save but keeps the old `src/` modules in memory | stop the app (Ctrl+C) and start it again |

---

## 9. Limitations

- **Tuning data:** the settings were tuned on one dataset of fluorescence nuclei.
  Brightfield, phase-contrast or tissue images may need manual adjustment, and accuracy on
  them has not been measured.
- **Tight clusters:** groups of three or more overlapping nuclei often stay merged.
- **Stained colour slides: rough estimates only.** On BBBC041 the test count error is a
  median of 26 % per image, with about 19 % over-counting overall (section 4). Those numbers
  are not strictly held-out, and they come from one stain and parasite study.
  - **What counts as a cell depends on the image.** Otsu separates the empty slide from
    "stained" pixels.
    - On smears of mostly red cells (BBBC041), the red cells are counted.
    - When strongly stained leukocytes dominate (for example the eyepiece photo), pale red
      cells can fall below the threshold and are **not counted**. At low resolution they merge
      into one sheet anyway.
    - The app does not decide which cell types *should* be counted.
  - **Overlapping red cells** are often merged or split wrongly. Box precision is about 0.6–0.7.
  - **Multi-lobed nuclei** (for example neutrophils) may be split into lobes by the intensity
    split. Raise *Seed contrast* if that happens.
  - **Size-dependent defaults:** the 0.3 blur factor and the 20 % debris rule were chosen on
    synthetic smears and the BBBC041 training sample. They are not validated on other stains,
    such as H&E tissue.
  - **No cell-type classification:** CYTOVISION does not tell leukocyte types apart.
  - **Grayscale photos with an eyepiece ring** are not masked (the ring test is only used
    for colour brightfield images).
- **Crowded fields:** polarity detection can fail if cells cover more than about half the
  image. Use the manual polarity override.
- **Single images only:** each image is analysed as one 2-D frame. Multi-page TIFF stacks use
  the first page only, and there is no 3-D or time-lapse analysis.
- **No diagnosis:** CYTOVISION makes no clinical or diagnostic claims.

---

## 10. Data and credits

**Data.** BBBC039v1 by Caicedo et al. (2018), from the Broad Bioimage Benchmark Collection
(Ljosa et al., *Nature Methods*, 2012). It is released under the CC0 licence; see
`dataset/SOURCE.md`.

**Libraries.**
- **Core:** OpenCV, NumPy, SciPy, pandas, Pillow.
- **Dashboard and charts:** Streamlit, Altair.
- **Optional assistant:** the Anthropic Python SDK.

Built by **TEAM 404** for **VITAL X8**.
