# cfmm2bids

A Snakemake workflow for converting CFMM DICOM data to BIDS format using heudiconv.

## Features

- Query DICOM studies from CFMM with flexible search specifications
- Filter studies with include/exclude rules
- Download DICOM studies from CFMM
- Convert DICOM to BIDS format using heudiconv
- Apply post-conversion fixes (remove files, update JSON metadata, fix NIfTI orientation)
- Validate BIDS datasets
- Generate quality control (QC) reports for each subject/session

## Workflow Stages

The workflow is organized into 5 main processing stages (query, filter, download, convert, fix), the optional prepdicom, metadata, recon and gradcorrect stages, and a final copy stage. Stages are numbered like their folders in `results/` (e.g. `4b_recon`); a `b` stage is optional and runs after the stage with the same number:

**Note on BIDS staging:** The convert and fix stages use a two-step assembly process:
1. Individual subject/session data is first written to `bids-staging/sub-*/ses-*/` directories
2. All requested subjects are then assembled into a single `bids/` directory
This ensures the BIDS dataset is always clean and matches the requested subjects, making it easier to add/remove subjects without leftover files.

### 0. Query Stage (`results/0_query`)
Queries DICOM studies from CFMM using search specifications defined in `config/config.yaml`. Features include:
- Multiple search specifications with different query parameters
- Flexible metadata mapping (e.g., extract subject/session from PatientID, StudyDate)
- Pattern matching with regex extraction
- Automatic sanitization of subject/session IDs
- Validation of subject/session ID format (alphanumeric only)
- **Query caching**: Queries are cached based on a hash of the query parameters. If the `studies.tsv` file already exists and query parameters haven't changed, the query is skipped. This is especially useful when using remote executors like SLURM, where multiple jobs querying simultaneously can cause issues.
- Use `--config force_requery=true` to force a fresh query when new scans may have been acquired

Output: `studies.tsv` - Complete list of matched studies

### 1. Filter Stage (`results/1_filter`)
Post-filters the queried studies based on include/exclude rules. Features include:
- Include/exclude filters using pandas query syntax
- Optional `--config head=N` to process only first N subjects for testing

Output: `studies_filtered.tsv` - Filtered list of studies to process

### 2. Download Stage (`results/2_download`)
Downloads DICOM studies from CFMM using `cfmm2tar`. The workflow uses a centralized download cache to avoid re-downloading the same data:

- **Download Cache** (`results/download_cache` by default): Downloaded tar files are stored here, indexed by `StudyInstanceUID`
- **Subject/Session Directories** (`dicoms/sub-*/ses-*/`): These contain symlinks to the cached tar files

This two-tier structure ensures that:
- If the same study (UID) is needed for multiple subject/session combinations, it's only downloaded once
- When `merge_duplicate_studies: true` is enabled, multiple studies for the same subject/session are linked as separate tar files in the subject/session directory

Output:
- `download_cache/{StudyInstanceUID}/` - Cached tar archives indexed by UID
- `dicoms/sub-*/ses-*/` - Subject/session directories with symlinks to cached tar files

### 2b. Prepdicom Stage (`results/2b_prepdicom`) (optional)
Splits complex series in the DICOM tar files before conversion. This is controlled by `prep_dicom` in the config (default: `false`):

- `prep_dicom: true`: every series in the downloaded tar is checked (header only), and every complex (real/imaginary) Bruker series is split. This gives all complex data (DWI, MEGRE, ...) the same layout, and fixes series that dcm2niix (called by heudiconv) cannot convert:
  - series with double samples (dcm2niix fails with "No valid DICOM images were found")
  - series with more than 65535 frames in total, i.e. slices × all higher dimensions, across all files of the series (dcm2niix fails with "Too many slices to track dimensions")
  - series with a CYCLE dimension (Bruker stores the cycle number in `TemporalPositionIndex`, which dcm2niix takes as the number of volumes, so coils and diffusion directions end up stacked in the slice dimension)

  Each complex series is split into one series per complex component and double sample, keeping coils together. If a file would still have more than 65535 frames, it is also split by cycle; if that is still not enough, the stage fails with an error. In each split file the volumes are ordered with coil as the outer loop, then cycle, then echo (or any other dimension), then diffusion as the inner loop, and `TemporalPositionIndex` is set to the volume number so dcm2niix gets the volume count right. A new tar of the same name is written to `dicoms/sub-*/ses-*/` with the split files in place of the originals. Tar files with nothing to split are not written: the convert and metadata stages use the prepdicom-stage tar file when there is one, and the downloaded one otherwise. Each split file records its original series number and its double sample (and cycle) index in a private DICOM block (group 0011, creator `cfmm2bids split_dicom`), which the metadata stage writes to the sidecars. The splitting code is in `workflow/lib/split_dicom.py`, which can also be run on its own: `python workflow/lib/split_dicom.py <input_dir> <output_dir>`.
- `prep_dicom: false`: the prepdicom stage is not run, and later stages read the download-stage tar files directly

Outputs:
- `dicoms/sub-*/ses-*/` - Tar files with complex series split, with the same names as the downloaded ones. Only tar files that had something to split are written; for the others, the later stages read the downloaded tar file. This is a temporary output: it is deleted once the convert and metadata stages have read it, and made again only when one of them has to rerun. Rerunning the metadata stage alone therefore also reruns this stage and the convert stage. To keep the files, run with `--notemp`.

### 3. Convert Stage (`results/3_convert`)
Converts DICOMs to BIDS format using heudiconv and generates QC reports. Features include:
- BIDS conversion with heudiconv and custom heuristic
- Automatic handling of duplicate studies (when `merge_duplicate_studies: true`):
  - Each tar file (study) is processed separately with heudiconv
  - Outputs are automatically merged into a single session
  - A `study_uid` column is added to dicominfo.tsv to track series origin
- QC report generation (series list and unmapped summary)
- BIDS validation with `bids-validator-deno`
- Metadata preservation (auto.txt, dicominfo.tsv)

Outputs:
- `bids-staging/sub-*/ses-*/` - Intermediate BIDS-formatted data per subject/session
- `bids/` - Assembled BIDS dataset (all subjects combined)
- `qc/sub-*/ses-*/` - Heudiconv metadata and QC reports (auto.txt, dicominfo.tsv, series.svg, unmapped.svg)
- `qc/bids_validator.json` - BIDS validation results
- `qc/aggregate_report.html` - Aggregate QC report for all sessions

### 3b. Metadata Stage (`results/3b_metadata`) (optional)
Adds DICOM header information that dcm2niix does not write. This is controlled by `extract_metadata` in the config (default: `false`; when false, the fix stage reads the convert output directly). Each sidecar is matched to its DICOM series by the `SeriesNumber` dcm2niix writes in it, so this does not depend on the heuristic's file names, and works with or without the prepdicom stage (it reads the same tar files heudiconv converted). Currently only Bruker enhanced DICOMs are handled; sidecars from other DICOMs are left unchanged:
- all series: `VolumeLoopOrder` and `VolumeLoopSizes` (the loops that make up the 4th dimension, outer to inner), `NumberOfCoils` when the coils are stored as separate volumes (it is left out when the file holds no separate coil images, e.g. coils already combined by the scanner), plus `SourceSeriesNumber`, and `DoubleSampleIndex` / `CycleIndex` for series split by the prepdicom stage
- `*_dwi`: `.bval`/`.bvec` (from the b-matrices, with b0 volumes added), `.bmat`, and for dtiEpiFreeShapes `.shapeperdir`, `.shp*` and `.freqs`; repeated to one entry per volume when the volumes hold more than the diffusion directions (e.g. coils)
- data with echoes stacked in the volumes (e.g. MEGRE): `EchoTimes`, `NumberOfEchoes`
- `*_inv-<n>_*_MP2RAGE`: the BIDS MP2RAGE fields of inversion n; `*_MP2RAGE` without `inv` (both inversions in one 4D file): the same fields, with `InversionTime` and `FlipAngle` listing one value per inversion, for the `split_volumes` fix to split
- `*_TB1DREAM`: `StimulatedEchoFlipAngle`, the flip angle of the DREAM STEAM preparation pulses (Bruker `SteamPulse`); `FlipAngle`, from dcm2niix, is the readout flip angle

The non-BIDS side files are added to `.bidsignore` automatically. The stage fails when only some of the double samples of a series were converted: the prepdicom stage splits each double sample into its own series, and when the heuristic gives them the same file name, each one overwrites the previous one. Include `{item}` in the template of such keys so each double sample gets its own file, as the run entity (e.g. `_dir-PA_run-{item:01d}_part-real_dwi`) or at the end of the acq label (e.g. `acq-dtiDS{item:01d}`); the recon stage removes it again when combining the double samples. The code is in `workflow/lib/dicom_metadata.py`. Files that need splitting (e.g. MT off/on or MP2RAGE inversions in one 4D file) are split in the fix stage with `split_volumes`, after this stage has described the whole series. Complex Bruker data needs `prep_dicom: true`, so that the real and imaginary parts are separate series the heuristic can name (`part-real` / `part-imag`).

Outputs:
- `bids-staging/sub-*/ses-*/` - Converted data with the added metadata (NIfTI files are hard-linked to the convert stage when possible)
- `qc/sub-*/ses-*/sub-*_ses-*_metadata.json` - What was added to each sidecar, with warnings
- `qc/aggregate_report.html` - QC report, with a warning box listing every sidecar that needs attention

### 4. Fix Stage (`results/4_fix`)
Applies post-conversion fixes to the BIDS dataset. Available fix actions:
- **remove**: Remove files matching a pattern (e.g., unwanted fieldmaps)
- **update_json**: Update JSON sidecar metadata (e.g., add PhaseEncodingDirection)
- **fix_orientation**: Reorient NIfTI files to canonical RAS+ orientation
- **gen_mp2rage_uni_den**: Generate a noise-robust MP2RAGE UNI-DEN T1w image from UNI, INV1, and INV2
- **split_volumes**: Split a 4D NIfTI into one file per volume, each with its own name and sidecar fields (e.g. MT off/on, MP2RAGE inversions). With `loop`, split along one volume loop of the sidecar's `VolumeLoopOrder` (from the metadata stage) and keep the other loops, e.g. complex MT data before coil combination, where each output keeps all coils for the recon stage to combine. The stored values and their scaling are kept exactly

Outputs:
- `bids-staging/sub-*/ses-*/` - Intermediate fixed BIDS data per subject/session
- `bids/` - Assembled fixed BIDS dataset (all subjects combined)
- `qc/sub-*/ses-*/sub-*_ses-*_provenance.json` - Fix provenance tracking
- `qc/bids_validator.json` - Post-fix BIDS validation results
- `qc/aggregate_report.html` - Aggregate QC report including fix provenance

### 4b. Recon Stage (`results/4b_recon`) (optional)
Combines coils and/or double samples with custom recon code. Enabled in the config with:

```yaml
recon:
  coil_combine: true    # default: false
  dsamp_combine: true   # default: false
```

The recon stage requires `prep_dicom: true` and `extract_metadata: true` (the workflow stops with an error otherwise), so that all complex data have coils as the outer volume loop, and the sidecars describe the volume loops. It runs per subject/session on the uncorrected fix-stage data. When gradcorrect is enabled, it is then applied to the recon results (written to `results/5_gradcorr/recon/bids-staging/`), and those are what go to the derivatives dataset. Coil combination always runs before double-sample combination; when both are enabled, only the final result (after both) is kept. The recon code is in `workflow/scripts/recon_combine.py`.

Only reconned series are written: anything in the derivatives dataset has been reconned, and sessions with nothing to recon are left out. For other data, use the main BIDS dataset.

Defaults for the recon options are in `config/recon.yml`; any option under `recon:` in your config overrides them.

**Coil combination** (`coil_combine`) uses `workflow/lib/rcvr_coil_combine.py`. A series is combined when its JSON sidecar shows separate coils, with coil as the outer volume loop (`NumberOfCoils`, `VolumeLoopOrder` and `VolumeLoopSizes`, written by the metadata stage), and both its `part-real` and `part-imag` files exist. Coils named in `birdcage_coils` in `config/recon.yml` (matched against `CoilString` in the sidecar) are combined as birdcage coils, whose two channels are in quadrature (combinetype 1); any other coil has its receiver sensitivities estimated from the data (combinetype 2), smoothed with a Kaiser window in k-space whose `beta_val` (default 30) is also set in `config/recon.yml`. 2D or 3D processing comes from `MRAcquisitionType`. The combined data are written as float32 `part-real`/`part-imag` files, normalized to the noise standard deviation by prewhitening. The sidecar records the combination (`CoilCombination`, with `NumberOfCoilsCombined`) and loses `NumberOfCoils`, and per-volume DWI files (`.bval`, `.bvec`, `.bmat`, `.shapeperdir`, `.freqs`) are trimmed to one coil's worth of volumes.

**Double-sample combination** (`dsamp_combine`) combines the double samples of a series, using `combine_coils` in `workflow/lib/rcvr_coil_combine.py` with combinetype 3 (the double samples are treated like coils: their sensitivities are estimated from the data, without prewhitening). The double samples of a series are the `part-real`/`part-imag` files in the same folder with the same `SourceSeriesNumber`, ordered by `DoubleSampleIndex`; both fields are written by the metadata stage from the prepdicom stage's private DICOM block, so file names do not matter. The coils must already be combined (no `NumberOfCoils` above 1 in the sidecar), so a series with separate coils needs `coil_combine: true` as well. The result keeps the first double sample's sidecar and per-volume DWI files, and its name, without what tells the double samples apart: the `run` entity (`dir-PA_run-1` / `dir-PA_run-2` become `dir-PA`) and/or a trailing `DS<n>` in the `acq` label (`acq-dtiDS1` becomes `acq-dti`; `acq-DS1` is dropped entirely). True runs (separate DICOM series, told apart by `SourceSeriesNumber`) that would then get the same name are numbered `run-1`, `run-2`, ... in order of `AcquisitionTime`, in their BIDS position. So with `run-{item:01d}` in the heuristic, two true runs of two double samples (`run-1` to `run-4`) give `run-1` and `run-2`. If the names differ in any other way, the first double sample's name is kept, with a warning in the QC report; a warning is also given when the double samples of a series have different `AcquisitionTime`. The sidecar loses `DoubleSampleIndex` and records the combination in `DoubleSampleCombination` (`CombineType`, `NumberOfSamplesCombined`, and the `SeriesNumbers` of the double samples). Series with separate coils, or double samples with different volume loops, are skipped and reported in the QC; when coil combination also ran, those series are kept coil-combined only. A series with only one double sample makes the job fail (see the metadata stage).

Outputs:
- `bids-staging/sub-*/ses-*/` - Recon results per subject/session (intermediate). This is a temporary output: it is deleted once copied to the derivatives folder (or gradient corrected). To keep it for debugging, run with `--notemp`.
- `qc/sub-*/ses-*/sub-*_ses-*_report.html` - Recon QC report per session, with a table per step (coils, double samples) and the QA figure of each combined series
- `qc/aggregate_report.html` - Links to all session reports, with a warning box listing series that were skipped, and coils not in the birdcage coil list. A series that should combine (e.g. separate coils, coil as the outer loop, both parts present) but then fails makes the job fail. Only add a coil to `birdcage_coils` in `config/recon.yml` if it really is a birdcage coil.
- `<final_bids_dir>/derivatives/recon_combine_v<version>/` - Final recon derivatives dataset (gradient corrected if gradcorrect is enabled), with its own `dataset_description.json`. The version is set by `RECON_VERSION` in `workflow/Snakefile`, and is increased when the recon algorithms change so that results from different versions are kept apart.

The `recon` target rule runs everything up to and including this stage.


### 5. Gradcorrect Stage (`results/5_gradcorr`) (optional)
Applies gradient nonlinearity correction using the [gradcorrect BIDS app](https://github.com/khanlab/gradcorrect).
Enabled via the `gradcorrect.enable: true` config option. Requires Singularity/Apptainer and a
gradient coefficient file (`gradcorrect.grad_coeff_file`).

When enabled, the corrected per-subject/session directories replace the fix-stage directories
as input for the final BIDS assembly.
If the recon stage is also enabled, gradcorrect is applied to the recon results as well
(see above).

Outputs:
- `bids-staging/sub-*/ses-*/` - Gradient-corrected BIDS data per subject/session

#### Uncorrected BIDS dataset (optional)
When gradcorrect is enabled, you can also request that the uncorrected (fix-stage) BIDS dataset
be assembled alongside the gradient-corrected one by setting `gradcorrect.create_bids_uncorr: true`.
This is useful because:
- The gradient-corrected dataset has been resampled, so the raw data may be needed for some analyses.
- Some series are dropped by gradcorrect (e.g. series with online distortion correction applied by
  the scanner), and these will still be present in the uncorrected dataset.

The uncorrected dataset is written to `final_bids_uncorr_dir` (default: `bids_uncorr`).

### 6. Final Stage (`bids/`)
Copies the validated and fixed BIDS dataset to the final output directory.
When gradcorrect is enabled, gradient-corrected data is used. If `gradcorrect.create_bids_uncorr`
is also enabled, the uncorrected data is additionally copied to `bids_uncorr/` (or the path set
by `final_bids_uncorr_dir`).

Note: the workflow will not automatically clean-up subjects/sessions in the final output folder. To do this explicitly, run with the `--forcerun clean`, or `-R clean` option.

## QC Reports

The workflow automatically generates QC reports for each subject/session after heudiconv conversion. The reports include:

1. **Series List** (`*_series.svg`): A detailed table showing each series with:
   - Series ID and description
   - Protocol name
   - Image dimensions
   - TR and TE values
   - Corresponding BIDS filename (or "NOT MAPPED" if unmapped)
   - For merged studies: includes `study_uid` to identify which study each series came from

2. **Unmapped Summary** (`*_unmapped.svg`): A summary of series that were not mapped to BIDS, helping identify potential missing data or heuristic issues

QC reports are saved in: `results/3_convert/qc/sub-{subject}/ses-{session}/`

**Note:** The QC report generation is integrated into the Snakemake workflow as a script directive and cannot be run manually as a standalone CLI tool.

### Aggregate HTML Report

After the fix stage, an aggregate HTML report is automatically generated that consolidates QC information from all subjects and sessions. The report includes:

- **Overview Statistics**: Total subjects, sessions, series, and unmapped series count
- **BIDS Validation Results**: Validation results from both convert and fix stages
- **Aggregated Series Table**: All series data sorted by subject and session
- **Post-Conversion Fix Provenance**: Details of fixes applied to each session
- **Heudiconv Filegroup Metadata**: Detailed metadata from heudiconv conversion (collapsible)

The aggregate report is located at: `results/4_fix/qc/aggregate_report.html`

This report provides a comprehensive overview of the entire dataset conversion process and is useful for quality control and troubleshooting.

## Configuration

The workflow is configured via `config/config.yaml`. Key configuration sections include:

For working examples, see:
- `config/config_trident15T.yml` - Configuration for Trident 15T scanner
- `config/config_cogms.yml` - Configuration for CogMS study

### Query Configuration (`search_specs`)
Define one or more DICOM queries with metadata mappings:
```yaml
search_specs:
  - dicom_query:
      study_description: YourStudy^*
      study_date: 20230101-
    metadata_mappings:
      subject:
        source: PatientID        # Extract from PatientID field
        pattern: '_([^_]+)$'    # Regex to extract subject ID
        sanitize: true          # Remove non-alphanumeric characters
      session:
        source: StudyDate       # Use StudyDate as session ID
```

#### Using Constant Values

You can use the `constant` option to set all subjects or sessions to a fixed value instead of extracting from DICOM fields. This is useful when:
- All data should use the same session label (e.g., all scans from the same scanner like "15T")
- Running a single-subject study where all data belongs to the same subject (e.g., "pilot")

```yaml
metadata_mappings:
  subject:
    source: PatientID
    pattern: '_([^_]+)$'
    sanitize: true
  session:
    constant: '15T'  # All sessions will be labeled as 'ses-15T'
```

When `constant` is specified, it takes precedence over any `source` field, which can be omitted or will be ignored. The constant value is applied to all matching studies.

#### Using Format Strings

You can use the `format` option to reformat the extracted (and sanitized/remapped) value with additional text. Use `{value}` as the placeholder for the current processed value. This is applied after all other processing steps (`premap`, `pattern`, `sanitize`, `map`, `fillna`).

```yaml
metadata_mappings:
  subject:
    source: PatientID
    pattern: '_([^_]+)$'    # Regex to extract subject ID
    sanitize: true          # Remove non-alphanumeric characters
    format: "AA{value}"     # Prepend "AA" to the extracted subject ID
  session:
    source: StudyDate
    sanitize: true
    format: "{value}T"      # Append "T" to the session value
```

This is useful when you need to add a prefix, suffix, or otherwise reformat the extracted value. For example, `format: "AA{value}"` would turn `"001"` into `"AA001"`.

#### Subject Include-List Queries

If you want to include only a known list of subjects (and exclude everything else), you can specify a `subjects` list alongside shared `dicom_query` filters, instead of a `patient_id`/`patient_name` pattern that could also match unwanted subjects:

```yaml
search_specs:
  - dicom_query:
      study_description: YourStudy^*
      study_date: 20230101-
    subjects:
      - SUBJ001
      - SUBJ002
      - SUBJ003
    metadata_mappings:
      subject:
        source: PatientID
      session:
        source: StudyDate
```

Since DICOM servers cannot be queried for a list of subjects in a single request, this is internally expanded into one query per subject, merging the shared `dicom_query` filters with that subject's identifier (e.g. the example above is equivalent to writing three separate `dicom_query` blocks, one per subject, each with `patient_id: SUBJ00N` added). The results of all per-subject queries are concatenated into a single list of studies, exactly as if they had been written out explicitly.

By default the subject identifier is merged into the `patient_id` field of `dicom_query`. Use `subject_query_field` to merge it into a different field instead, e.g. `patient_name`:

```yaml
search_specs:
  - dicom_query:
      study_description: YourStudy^*
    subjects: [SUBJ001, SUBJ002]
    subject_query_field: patient_name
```

`subjects` must be a non-empty list of non-empty subject identifier strings; otherwise the workflow will raise a validation error describing the problem. Search specs without a `subjects` key continue to work exactly as before (backward compatible), and `subjects`-based specs can be freely mixed with regular `dicom_query`-only specs in the same `search_specs` list.

### Filter Configuration (`study_filter_specs`)
Post-filter studies with include/exclude rules:
```yaml
study_filter_specs:
  include:
    - "subject.str.startswith('sub')"  # Include only subjects starting with 'sub'
  exclude:
    - "StudyInstanceUID == '1.2.3.4.5'"  # Exclude specific study
```

### Download Configuration
- `cfmm2tar_download_options`: Options passed to cfmm2tar (e.g., `--skip-derived`)
- `credentials_file`: Path to CFMM credentials file
- `merge_duplicate_studies`: If `true`, automatically merge multiple studies for the same subject/session (default: `false`)
- `download_cache`: Centralized cache directory for downloaded tar files, indexed by StudyInstanceUID (default: `results/download_cache`)

#### Download Cache

The workflow uses a centralized download cache to optimize performance and avoid redundant downloads:

- **Cache Location**: By default `results/download_cache`, configurable via the `download_cache` config option
- **Indexing**: Tar files are stored by their `StudyInstanceUID`, not by subject/session
- **Symlinking**: Subject/session directories (`dicoms/sub-*/ses-*/`) contain symlinks to cached tar files
- **Benefit**: If the same study (UID) appears with different subject/session mappings, it's only downloaded once

Example scenario where caching helps:
- Study UID `1.2.3.4` originally mapped to `sub-01/ses-01`
- Config is updated to map the same UID to `sub-pilot/ses-scanner01`
- The tar file is reused from cache without re-downloading

#### Merging Duplicate Studies

When `merge_duplicate_studies: true` is enabled and multiple studies match the same subject/session:
- All study tar files are downloaded to the same directory
- Each study's DICOM tar file is processed separately with heudiconv
- Outputs from each study are automatically merged into a single session:
  - BIDS NIfTI and JSON files from all studies are combined
  - The `auto.txt` files are merged (all series info concatenated)
  - The `dicominfo.tsv` files are merged with a `study_uid` column added to track which series came from which study
- This is useful when subjects have multiple scan sessions on the same day (e.g., due to console reboot or scanner issues)
- If disabled and duplicates are found, the workflow will fail with an error message

### Convert Configuration
- `heuristic`: Path to heudiconv heuristic file
- `dcmconfig_json`: Path to dcm2niix configuration
- `heudiconv_options`: Additional heudiconv options

#### Available Heuristics

The workflow includes several heuristic files for different scanner configurations:

- **`heuristics/cfmm_base.py`**: Base CFMM heuristic supporting standard sequences including:
  - MP2RAGE, MEMP2RAGE, Sa2RAGE
  - T2 TSE (Turbo Spin Echo)
  - T2 SPACE, T2 FLAIR
  - Multi-echo GRE
  - TOF Angiography
  - Diffusion-weighted imaging
  - BOLD fMRI (multiband, psf-dico)
  - Field mapping (EPI-PA, GRE)
  - **DIS2D/DIS3D distortion-corrected reconstructions** - Improved detection that robustly identifies distortion-corrected images regardless of their position in the DICOM image_type metadata

- **`heuristics/trident_15T.py`**: Trident 15T scanner-specific heuristic
- **`heuristics/Menon_CogMSv2.py`**: CogMS study-specific heuristic

The heuristics automatically detect and label distortion-corrected (DIS2D/DIS3D) reconstructions using the `rec-DIS2D` or `rec-DIS3D` BIDS suffix.

### Fix Configuration (`post_convert_fixes`)
Define fixes to apply after conversion:
```yaml
post_convert_fixes:
  - name: remove_fieldmaps
    pattern: "fmap/*dir-AP*"
    action: remove

  - name: add_phase_encoding
    pattern: "func/*bold.json"
    action: update_json
    updates:
      PhaseEncodingDirection: "j-"

  - name: reorient_nifti
    pattern: "anat/*T1w.nii.gz"
    action: fix_orientation

  - name: gen_mp2rage_uni_den
    pattern: "anat/*_UNIT1.nii.gz"
    action: gen_mp2rage_uni_den
    multiplying_factor: 6   # optional, default 6 (range 1-10)
    output_acq: MP2RAGEpostproc  # optional, controls acq- entity in output filename

  - name: split_mt
    pattern: "anat/*_MTw.nii.gz"
    action: split_volumes
    loop: SATTRANS           # optional: split along this volume loop, keep the others (e.g. COIL)
    volumes:                 # in volume order (or loop order, with loop)
      - suffix: mt-off_MTS   # replaces the input's suffix (entities put in BIDS order)
        json: {MagnetizationTransfer: false}
      - suffix: mt-on_MTS
        json: {MagnetizationTransfer: true}

  - name: split_mp2rage
    pattern: "anat/*_MP2RAGE.nii.gz"
    action: split_volumes
    per_volume_keys: [InversionTime, FlipAngle]  # one value per volume in the sidecar
    volumes:
      - suffix: inv-1_part-mag_MP2RAGE
      - suffix: inv-2_part-mag_MP2RAGE

  - name: import_offline_sp2d
    action: copy_from_path
    src: "/path/to/recons/*_SNSX_{subject}/cb_sp2d_diff.nii.gz"
    dst: "dwi/sub-{subject}_ses-{session}_acq-sp2d_dwi.nii.gz"
    required: true

  - name: import_offline_sp2d_bundle
    action: copy_from_path
    src:
      - "/path/to/recons/*_SNSX_{subject}/cb_sp2d_diff.nii.gz"
      - "/path/to/recons/*_SNSX_{subject}/cb_sp2d_diff.bval"
      - "/path/to/recons/*_SNSX_{subject}/cb_sp2d_diff.bvec"
    dst:
      - "dwi/sub-{subject}_ses-{session}_acq-sp2d_dwi.nii.gz"
      - "dwi/sub-{subject}_ses-{session}_acq-sp2d_dwi.bval"
      - "dwi/sub-{subject}_ses-{session}_acq-sp2d_dwi.bvec"
    required: true
```

For most fixes, `pattern` is required and matching files are searched in the BIDS
session directory. Session-scoped fixes such as `copy_from_path` do not use
`pattern`; they run once per subject/session, format `{subject}`/`{session}` in
`src` and `dst`, then expand glob wildcards in `src`. Globs follow shell-style
rules (`*`, `?`, `[abc]`/`[0-9]`), and recursive matching requires `**`. Curly
braces are reserved for `{subject}` and `{session}` template variables (literal
brace matching is not supported; if needed, point `src` at a directory/symlink
without braces). `src` should be an absolute path. `src` and `dst` can each be
either a string or a list of strings; list mode uses zipped `src[i] -> dst[i]`.

The files matched by `copy_from_path` are declared as Snakemake inputs of
`post_convert_fix` (resolved when the DAG is built). A missing `required` source
therefore fails the run up front, and an updated source file triggers a rerun
of that session's fixes and everything downstream. Use `required: false` when
some sessions legitimately lack the file. Custom fixes can declare their own
external files via `@register_fix(..., inputs=resolver)`, where
`resolver(spec, subject, session)` returns a list of paths.

### Other Options
- `final_bids_dir`: Final output directory (default: `bids`)
- `stages`: Customize intermediate stage directories
- `prep_dicom`: Prepare DICOMs before conversion (default: `false`); see the Prepdicom Stage section
- `extract_metadata`: Add DICOM metadata to the sidecars after conversion (default: `false`); see the Metadata Stage section

## Usage

1. Install [pixi](https://pixi.sh/latest/installation/)
   ```bash
   curl -fsSL https://pixi.sh/install.sh | sh
   ```
2. Clone the [cfmm2bids repository](https://github.com/akhanf/cfmm2bids)
   ```bash
   git clone https://github.com/akhanf/cfmm2bids
   cd cfmm2bids
   ```
3. Install dependencies into pixi virtual environment
   ```bash
   pixi install
   ```
4. Configure your search specifications by editing the `config/config.yaml`

   **Note:** Example configurations are available:
   - `config/config_trident15T.yml` - Trident 15T scanner setup
   - `config/config_cogms.yml` - CogMS study setup

   You can use these as starting points or use the template in `config/config.yaml`.

   To use one of the example configs directly:
   ```bash
   pixi run snakemake --configfile config/config_trident15T.yml --dry-run
   ```

5. Run the workflow as a dry-run to see what will be executed:
   ```bash
   pixi run snakemake --dry-run
   ```

6. Run specific workflow stages or the full workflow:

   **Run all stages (query → filter → download → convert → fix → final)**:
   ```bash
   pixi run snakemake --cores all
   ```

   **Run only download stage**:
   ```bash
   pixi run snakemake download --cores all
   ```

   **Run only convert stage** (includes QC reports):
   ```bash
   pixi run snakemake convert --cores all
   ```

   **Run only fix stage**:
   ```bash
   pixi run snakemake fix --cores all
   ```

   **Process only the first subject** (useful for testing):
   ```bash
   pixi run snakemake --config head=1 --cores all
   ```

   **Process only first N subjects** (e.g., first 3):
   ```bash
   pixi run snakemake -C head=3 --cores all
   ```

7. Run the workflow on a SLURM cluster:
   ```bash
   pixi run snakemake --executor slurm --jobs 10
   ```

## Output Directory Structure

### Final BIDS Output
```
bids/                           # Final BIDS-formatted output
├── dataset_description.json    # BIDS dataset metadata
└── sub-*/
    └── ses-*/                  # Subject/session data (anat/, func/, fmap/, etc.)
```

### Intermediate Stages
```
results/
├── 0_query/
│   └── studies.tsv                              # All queried studies
├── 1_filter/
│   └── studies_filtered.tsv                     # Filtered studies to process
├── 2_download/
│   └── dicoms/
│       └── sub-*/ses-*/                         # Downloaded DICOM tar files
├── 2b_prepdicom/                                # Only with prep_dicom: true (temporary)
│   └── dicoms/
│       └── sub-*/ses-*/                         # Tar files with complex series split
├── 3_convert/
│   ├── bids-staging/
│   │   ├── dataset_description.json            # BIDS dataset metadata
│   │   ├── .bidsignore                         # BIDS ignore file
│   │   └── sub-*/ses-*/                        # Per-subject/session BIDS data (intermediate)
│   ├── bids/                                   # Assembled BIDS dataset (all subjects)
│   └── qc/
│       ├── sub-*/ses-*/                        # Per-subject/session QC and metadata
│       │   ├── sub-*_ses-*_auto.txt           # Heudiconv auto conversion info
│       │   ├── sub-*_ses-*_dicominfo.tsv      # Heudiconv DICOM metadata table
│       │   ├── sub-*_ses-*_series.tsv         # Series info table
│       │   ├── sub-*_ses-*_series.svg         # Series QC visualization
│       │   ├── sub-*_ses-*_unmapped.svg       # Unmapped series visualization
│       │   └── sub-*_ses-*_report.html        # Individual subject/session report
│       ├── bids_validator.json                # BIDS validation results
│       └── aggregate_report.html              # Aggregate QC report
├── 3b_metadata/                                # Only with extract_metadata: true
│   ├── bids-staging/sub-*/ses-*/               # Converted data with added DICOM metadata
│   └── qc/
│       ├── sub-*/ses-*/sub-*_ses-*_metadata.json  # What was added to each sidecar
│       └── aggregate_report.html              # Metadata QC report
└── 4_fix/
    ├── bids-staging/
    │   ├── dataset_description.json            # BIDS dataset metadata
    │   ├── .bidsignore                         # BIDS ignore file
    │   └── sub-*/ses-*/                        # Per-subject/session fixed BIDS data (intermediate)
    ├── bids/                                   # Assembled fixed BIDS dataset (all subjects)
    └── qc/
        ├── sub-*/ses-*/                        # Per-subject/session provenance
        │   ├── sub-*_ses-*_provenance.json    # Fix provenance tracking
        │   └── sub-*_ses-*_report.html        # Individual subject/session report with fixes
        ├── bids_validator.json                # Post-fix validation results
        ├── final_bids_validator.txt           # Final validation (must pass)
        └── aggregate_report.html              # Aggregate QC report with fix provenance
```

## Repository Directory Structure
```
├── workflow/                   # Workflow files
│   ├── Snakefile              # Main Snakemake workflow
│   ├── lib/                   # Python modules
│   │   ├── query_filter.py   # DICOM query and filtering functions
│   │   ├── bids_fixes.py     # Post-conversion fix implementations
│   │   ├── convert.py        # Heudiconv conversion helpers (single/multi-study)
│   │   └── utils.py          # Utility functions
│   └── scripts/               # Workflow scripts
│       ├── run_heudiconv.py                   # Run heudiconv (handles single/multi-study)
│       ├── generate_convert_qc_figs.py       # QC report generation
│       ├── generate_subject_report.py        # Individual subject/session reports
│       ├── generate_aggregate_all_report.py  # Aggregate QC report
│       └── post_convert_fix.py               # Post-conversion fix application
├── heuristics/                 # Heudiconv heuristic files
│   ├── cfmm_base.py           # Base CFMM heuristic (supports DIS2D/DIS3D reconstruction)
│   ├── trident_15T.py         # Trident 15T scanner-specific heuristic
│   └── Menon_CogMSv2.py       # CogMS study-specific heuristic
├── resources/                  # Resource files
│   ├── dcm2niix_config.json   # dcm2niix configuration
│   └── dataset_description.json  # BIDS dataset metadata template
├── heuristics/                 # Heudiconv heuristics
│   ├── cfmm_base.py           # Base heuristic for CFMM data
│   ├── trident_15T.py         # Example: Trident 15T scanner heuristic
│   └── Menon_CogMSv2.py       # Example: CogMS study heuristic
├── config/                     # Configuration files
│   ├── config.yml             # Configuration template (customize this)
│   ├── config_trident15T.yml  # Example: Trident 15T scanner configuration
│   ├── config_cogms.yml       # Example: CogMS study configuration
│   └── trident/               # Example configs with SPIM linkage (experimental)
│       └── ki3.yml            # Example: Trident 15T + SPIM linkage configuration
└── pixi.toml                  # Pixi project configuration and dependencies
```

## Available Target Rules

The workflow provides several target rules for running specific stages:

- `all` (default): Run all stages from query to final BIDS output
- `head`: Process only the first subject (useful for testing)
- `download`: Run only query, filter, and download stages
- `prepdicom`: Run through the prepdicom stage (query, filter, download, and the DICOM splitting when `prep_dicom` is enabled; otherwise the same as `download`). Its output is temporary and deleted at the end of the run; add `--notemp` to keep it
- `convert`: Run through convert stage (includes download, conversion, and QC)
- `metadata`: Run through the metadata stage (when `extract_metadata` is enabled)
- `fix`: Run through fix stage (includes all above plus post-conversion fixes)
- `recon`: Run the recon stage (when `recon.coil_combine` or `recon.dsamp_combine` is enabled)

Example usage:
```bash
# Test with first subject only
pixi run snakemake -C head=1 --cores all

# Download all DICOMs without conversion
pixi run snakemake download --cores all

# Convert and generate QC reports
pixi run snakemake convert --cores all
```

## Testing

The repository includes unit and integration tests to ensure code quality and workflow correctness.

### Running Tests

```bash
# Run all tests
pytest workflow/lib/tests/ -v

# Run unit tests only (test individual functions)
pytest workflow/lib/tests/test_bids_fixes.py -v

# Run integration tests (test workflow with Snakemake dry-run)
pytest workflow/lib/tests/test_integration.py -v
```

### Test Structure

- **Unit tests** (`test_bids_fixes.py`): Test individual functions in the bids_fixes module
- **Integration tests** (`test_integration.py`): Test the complete Snakemake workflow using dry-run mode
- **Test fixtures** (`workflow/lib/tests/fixtures/`): Sample data for testing
  - `sample_studies.tsv`: Mock query results
  - `test_config.yml`: Test configuration file

### Integration Testing Approach

The integration tests use Snakemake's dry-run mode (`--dry-run` flag) to validate that:
- The workflow can parse successfully without errors
- All stages (query, filter, download, convert, fix) can be planned
- The workflow correctly handles pre-generated TSV query outputs

This approach allows testing the workflow without requiring:
- CFMM server access or credentials
- Actual DICOM data
- Full workflow execution (which would be time-consuming)

The tests use pre-populated query results (TSV files) to simulate the query stage, allowing the workflow to proceed through planning all subsequent stages.

### CI/CD

Tests run automatically on every push and pull request via GitHub Actions:
- Lint checks (ruff)
- Code formatting checks (ruff, snakefmt)
- Unit tests
- Integration tests (dry-run)
