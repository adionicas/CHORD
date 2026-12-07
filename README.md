# 🎵 CHORD
### Comprehensive Harmonization Open-platform with Reporting and Diagnostics

```
  ♩  ♪  ♫  ♬  ♩  ♪  ♫
   C  H  O  R  D
  ────────────────────
  Multisite · ComBat · Neuroimaging
```

**CHORD is a browser interface that runs ComBat harmonization on multisite neuroimaging data and delivers the
harmonized dataset with a comprehensive evaluation report.**

Upload a table of imaging features with site, age, and sex columns — CHORD applies
ComBat batch effect correction, outputs the harmonized data as a downloadable CSV,
and generates a full supplementary report documenting harmonization process.

---

## What CHORD does

### 1. Runs ComBat harmonization and outputs harmonized data

CHORD applies [ComBat](https://github.com/Jfortin1/neuroCombat) (Johnson et al., 2007;
Fortin et al., 2017) to remove scanner- and site-related batch effects from your imaging
features while preserving biological variability associated with age and sex.

Two configurations are available and can be compared side by side:

| Configuration | Description |
|---|---|
| **EB=TRUE** (default) | Empirical Bayes estimation — pools information across features to stabilize batch effect parameter estimates. Recommended when sites have small or unequal sample sizes. |
| **EB=FALSE** | Feature-wise estimation — applies location and scale adjustments independently per feature, without pooling. |

**The harmonized dataset is available for direct download as a CSV file after processing.**

### 2. Evaluates harmonization effectiveness

Users choose which metrics to compute and include in the report. Two are recommended defaults; the rest are optional:

| Metric | Default | What it measures |
|---|---|---|
| Site mean z-score deviation | Always | Residual site-related variability before and after harmonization |
| **ICC3 by site** | **ON (recommended)** | Within-site consistency: whether the rank ordering of participants is preserved after harmonization, evaluated separately per site. This is the primary metric because it directly assesses whether harmonization preserved within-site biological variability without distorting individual differences. Minimum 3 participants per site (pingouin constraint). |
| **ANCOVA Cohen's f** | **ON (recommended)** | Site effect size controlling for age and sex (Type II sums of squares) |
| Age associations | OFF (optional) | Whether age–feature correlations are preserved. Optional because age correlations may be confounded by head motion in pediatric fMRI, may not be meaningful for all modalities, and can be unstable in restricted developmental age ranges. |
| Additional variable associations | OFF (optional) | Associations between user-specified variables (e.g., injury severity, time since injury) and imaging features before and after harmonization. Continuous variables: OLS regression (Pearson r). Categorical variables: OLS ANOVA (Cohen's f, partial eta-squared). All models control for the same covariates used in ComBat. |

### 3. Generates a publication-ready report

The downloadable HTML report is formatted as a supplementary material section and includes
all figures, metric tables, a pre-written methods paragraph for direct insertion into a
manuscript, and a full reference list.

---

## Requirements

| Option | What you need |
|---|---|
| **Docker (recommended)** | [Docker Desktop](https://www.docker.com/products/docker-desktop/) — free, works on Mac/Windows/Linux |
| **Local Python** | Python 3.11+, pip |

---

## Quick start — Docker (recommended)

Docker keeps everything contained. No Python installation needed.

**Step 1 — Install Docker Desktop** (one time only)

Download from https://www.docker.com/products/docker-desktop/ and install it.

**Step 2 — Download CHORD**

```bash
git clone https://github.com/adionicas/CHORD.git
cd chord
```

Or download the ZIP from GitHub and unzip it.

**Step 3 — Launch CHORD**

```bash
docker compose up --build
```

The first launch downloads dependencies (~2 min). Subsequent launches take ~10 seconds.

**Step 4 — Open in your browser**

```
http://localhost:8501
```

That is it. CHORD runs entirely on your machine — no data is uploaded anywhere.

**To stop CHORD:**

```bash
docker compose down
```

---

## Quick start — Local Python (no Docker)

If you have Python 3.11+ installed:

```bash
git clone https://github.com/adionicas/CHORD.git
cd chord
pip install -r requirements.txt
python3 -m streamlit run app.py
```

Then open http://localhost:8501 in your browser.

---

## How to use CHORD

### Step 1 — Prepare your data

Your input file must be a CSV or Excel file (.csv, .xlsx) with:

- One row per participant
- A **site/batch column** (e.g. `Site`, `Scanner`, `Batch`)
- An **age column** (numeric, continuous)
- A **sex column** (numeric or text: Male/Female, 0/1, M/F)
- Any number of **numeric imaging feature columns**

Example layout:

| Site | Age | Sex | FA_CC | FA_CST | MD_CC | ... |
|------|-----|-----|-------|--------|-------|-----|
| Site_A | 14.2 | Female | 0.512 | 0.634 | 0.0009 | ... |
| Site_B | 16.7 | Male | 0.489 | 0.601 | 0.0011 | ... |

No other preprocessing is required. Missing values are handled automatically
(participants with missing site, age, or sex are excluded from harmonization for that modality).

### Step 2 — Upload and configure

1. Drag your file onto the upload area, or click to browse
2. Select which column is the **site/batch** variable
3. Select the **age** column
4. Select the **sex** column
5. CHORD auto-detects all remaining numeric columns as features
   - Use the **Select all** / **Clear all** buttons for bulk selection
   - Use the modality prefix buttons (e.g. **FA**, **MD**) to toggle entire groups
   - Or edit the multiselect directly for fine-grained control

### Step 3 — Choose ComBat configuration and run

Select one of three options:

| Option | When to use |
|---|---|
| **EB=TRUE** (default) | Standard ComBat; recommended when number of features > sample size, or when sites have small and variable sample sizes |
| **EB=FALSE** | Feature-wise estimation; no pooling across features |
| **Compare EB=TRUE vs EB=FALSE** | Side-by-side evaluation of both; useful when choosing between configurations |

Click **Run Harmonization**.

### Step 4 — Review results

Results appear in five tabs:

1. **Site Deviation** — Site mean z-scores before and after; should approach zero after harmonization
2. **Site Effect Size (Cohen's f)** — Scatter of effect size before vs after; points below the diagonal = reduced site effect
3. **Within-Site Consistency (Overall)** — ICC3 and Spearman r across all features; colored bands show Poor/Moderate/Good/Excellent zones
4. **Within-Site Consistency (By Site)** — Same metrics broken down per site; reveals which sites show lower consistency
5. **Age Associations** — Scatter of Pearson r before vs after; assesses whether biological age-related signal is preserved

### Step 5 — Download the report

Click **Download Full Report (HTML)** at the bottom.

The report is a self-contained HTML file that:
- Opens in any browser, no internet required
- Contains all figures (interactive), all metric tables, and a full methods section
- Includes a pre-written **methods paragraph** formatted for direct inclusion in a manuscript
- Is suitable for submission as supplementary material

---

## Input format details

| Column type | Required | Format |
|---|---|---|
| Site / Batch | Yes | Any string or integer (e.g. `Site_A`, `ROCH1`, `1`) |
| Age | Yes | Numeric (years) |
| Sex | Yes | `Male`/`Female`, `M`/`F`, `0`/`1`, or `1`/`2` — CHORD auto-encodes |
| Features | Yes (at least 1) | Numeric. No prefix convention required |
| Participant ID | No | If present, ignored unless named `output_id` |

---

## Minimum sample size

CHORD requires at least:
- **2 sites** in the batch variable
- **3 participants per site** for by-site ICC and Spearman calculations (the underlying `pingouin.intraclass_corr` function requires at least 6 values in long format, which corresponds to 3 subjects x 2 conditions; sites with fewer than 3 participants are excluded from by-site metrics)
- **10 participants** for the overall Spearman r calculation across all subjects

---

## References

> Johnson WE, Li C, Rabinovic A. Adjusting batch effects in microarray expression data
> using empirical Bayes methods. *Biostatistics*. 2007;8(1):118–127.

> Fortin JP, Parker D, Tunç B, et al. Harmonization of multi-site diffusion tensor imaging data.
> *NeuroImage*. 2017;161:149–170.

> Onicas AI, Ware AL, Harris AD, et al. Multisite harmonization of structural DTI networks in children: an A-CAP study.
> *Frontiers in Neurology*. 2022. doi:10.3389/fneur.2022.850642

> Onicas AI, Keleher F, Bickart KC, MacDonald CL, Brown A, Cook L, Rivara FP, Gioia GA, Giza CC, Dennis EL.
> ComBat harmonization with and without empirical Bayes estimation for resting-state functional connectivity
> in pediatric mild traumatic brain injury: a CARE4Kids study.
> *ResearchSquare* [Preprint]. 2026. doi:10.21203/rs.3.rs-9418750

> Onicas AI, Keleher F, Dennis EL. CHORD: A browser-based tool for transparent and standardized assessment
> of multisite harmonization in neuroimaging [Poster]. Poster presented at OHBM 2026, the 32nd Annual Meeting
> of the Organization for Human Brain Mapping, Bordeaux, France.
> *F1000Research*. 2026. doi:10.7490/f1000research.1120690.1 (https://f1000research.com/posters/15-1641)

---

## License

MIT License. See `LICENSE` for details.

---

## Contact

For questions, bug reports, or feature requests, open an issue on GitHub.
