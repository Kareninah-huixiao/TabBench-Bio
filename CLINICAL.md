# Clinical extension

These ten research tasks contribute 24,470 rows to the registry. A row is an
eligible observation in one task. The total makes no claim about unique people
across studies. Each task has one original modality and a second label,
**Clinical**. Use `--include-data-type Clinical` with `tabbench-bio run` to select
all ten or `--exclude-data-type Clinical` to omit them. Explicit dataset lists
still constrain the selection.

To reproduce a run on the original 46 datasets, reuse its cell configurations,
source versions, split manifest and model environments. The CLI filters match
the registry's exact data types, plus the Clinical tag. The site groups some
types under a broader display name. For example, the CLI filter
`Molecular properties` selects only the dataset with that curated type.
The dashboard also includes fingerprint datasets in that category.

The clinical sampling retries and training-constant filter apply only to the
new loaders. Including all 56 datasets changes the pool for aggregate rankings
even when every original fold score is identical. Compare the same roster for
overall or per-modality Elo. Match hardware, thread counts and software
versions as well. A tied nearest-neighbour distance, for example, can change
which sample KNN uses on different machines.

The Clinical filter identifies this curated extension. Other benchmark datasets
may also have medical endpoints. The overall ranking and chart legend count
each task once. The chart has a separate Clinical bar. A clinical dataset
contributes to that bar and its regular modality. The bars and modality
rankings overlap, so their counts cannot be added.
The existing **Other** category covers hospital records, survey tables, targeted
protein assays, mass spectrometry and metabolomics.

## What each split tests

Widths below are numeric columns before training-fold filtering and the grid cap.
Binary counts refer to the positive class. Each row is held out once in five folds.

| Registry ID | Primary modality | Rows × features | Target | Held-out unit |
| --- | --- | ---: | --- | --- |
| `Clinical-PDAC-OS1y` | Gene expression | 528 × 17,747 | Death by day 365 (172) | Study |
| `Clinical-CRC` | Metagenomics | 957 × 898 | Colorectal cancer (483) | Country and study |
| `Clinical-DIVINE` | Other | 5,789 × 60 | In-hospital death (1,038) | Hospital |
| `Clinical-eICU` | Other | 1,631 × 587 | In-hospital death (137) | Block of hospitals |
| `Clinical-NAFLD-Fibrosis` | Gene expression | 550 × 15,828 | F0 to F4, five classes | Study |
| `Clinical-Placenta-GA` | DNA methylation | 1,061 × 30,000 | Gestational weeks at delivery | Study |
| `Clinical-4C-eGFR` | Other | 645 × 77 | Natural log of eGFR | Pair of plates |
| `Clinical-RCC-OS24m` | Other | 720 × 202 | Death by month 24 (380) | Acquisition-order proxy |
| `Clinical-GAinS-SRS1` | Other | 477 × 2,760 | SRS1 endotype (271) | Block of assay plates |
| `Clinical-NHANES-HbA1c` | Other | 12,112 × 66 | Natural log of HbA1c in percent | Two-year survey cycle |

The first six tasks measure transfer between studies or hospitals. The next
three probe technical variation within a study. NHANES measures transfer between
survey cycles in both temporal directions. These designs do not establish clinical
utility, prospective performance, or generalization to an independent health system.

## Cohort decisions and limitations

**Pancreatic cancer.** The five sources are [GDC](https://portal.gdc.cancer.gov/)
TCGA-PAAD (130) and CPTAC-3 (128), [ICGC release 28](https://object.genomeinformatics.org/icgc25k-open/)
PACA-AU (64) and PACA-CA (155), and [GSE79668](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE79668)
(51). Each patient contributes one expression profile. For the Nicolle and
Cao patient lists, the loader requires a diagnosis time origin and checks all
samples contributing to a GDC file. CPTAC can pool several primary specimens.
For deceased patients, the recorded death date takes precedence even when
GDC lists a later contact. Kirby reports survival in days without specifying
the origin in GEO.

Both ICGC cohorts exclude identified acinar and ampullary disease, known
collection outside days 0–90 from diagnosis, and documented prior treatment
other than surgery. The 90-day window is a benchmark choice to limit delayed
sampling. Missing interval, treatment or confirmation fields remain eligible.
A negative confirmation flag requires a specific carcinoma or invasive
histology. This excludes the two previously selected Canadian donors without
supporting histology. Many Australian specimens carry that flag alongside a
specific carcinoma diagnosis. They remain eligible under the same rule.
These are broad pancreatic cancer cohorts. Canadian laser microdissection
and flow sorting can change tissue composition. Patients must survive until
collection, so interpret this as a retrospective association with one-year
survival. Prediction at diagnosis or one year from resection would require
different cohorts and timing information.

Identical repeated Canadian read counts collapse within sample, analysis,
accession and gene. Conflicting counts affected 90 Ensembl IDs across the
Canadian release. All studies exclude those IDs, including 58 otherwise shared
coding genes. New conflicts fail the build. Both RNA tasks use approved HGNC
symbols and reject blank and ambiguous source identifiers. Intersect the
mapped gene panels before computing per-sample log1p counts per million.

**Colorectal cancer.** [curatedMetagenomicData](https://bioconductor.org/packages/curatedMetagenomicData/)
provides the Japanese Yachida (504), Chinese Yu (128), French Zeller (114),
Austrian Feng (107) and US Vogtmann (104) cohorts. Use one earliest available
adult stool sample per subject, exclude few-polyps controls and transform
species percentage abundances with log1p. Study and country coincide. Collection
timing around colonoscopy and bowel preparation varies, limiting screening claims.
The Japanese cohort includes 73 stage 0 cancers among 258 cases. Feng includes
seven in situ cases. Control populations also differ. In Feng, 45 of 61 controls
have diabetes, fatty liver or hypertension. In Yu, 16 of 54 have diabetes.

**DIVINE.** The [DIVINE release by Carmezim Correia and colleagues](https://zenodo.org/records/19206706)
covers five hospitals. Exclude 24 records with unresolved outcomes or symptom
onset after admission. The 56 retained fields yield 60 numeric predictors.
Exclude wave, centre, symptom and vaccination fields, ceilings of care, derived
scores, availability flags and follow-up. Treatment decisions, shorter-stay
exclusions and site-specific documentation can still influence outcomes.
Hospital E lacks pleural effusion, Barthel score and prior statin data.
All 532 eligible records there also report negative values for alcohol,
mild kidney disease, coronary disease, depression and frailty. Treat these
five blocks as unavailable as a conservative coding decision. Elsewhere,
frailty and nursing-home residence can still reflect care limitations.

**eICU.** Use the [PhysioNet demo 2.0.1 by Johnson and colleagues](https://physionet.org/content/eicu-crd-demo/2.0.1/).
Choose one adult first-unit visit per patient, breaking same-year ties by
identifier because precise chronology is unavailable. Require the stay to extend
past six hours. Reject inverted admission or discharge times and check every
unit stay in that hospitalization for death contradictions. Labs must have both
collection and revision between −24 and +6 hours, in order. Blood pressures use
the same window. Diagnosis and history entries must be available by hour six.
Use full paths for recorded diagnoses and history so repeated leaf names
stay distinct. Remove administrative history statuses. A zero for a code
means it was not recorded in the window. Separate flags mark the presence
of eligible history (1,361 stays) and diagnosis (1,462 stays) entries.
An explicit "No Health Problems" entry counts as recorded history.
The 186 hospital identifiers are
assigned intact to five blocks by size alone. Missingness and recorded care
intensity can reflect local practice.

**Liver fibrosis.** Combine [GSE135251](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE135251)
(206), [GSE162694](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE162694) (112),
[GSE174478](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE174478) (94),
[GSE130970](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE130970) (71)
and [GSE240729](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE240729) (67).
The final cohort has 107, 151, 137, 110 and 45 samples in stages F0
through F4. The benchmark scores these ordered stages as multiclass labels.
VCU reports six controls without identifying them individually. Exclude all
seven records with both steatosis grade 0 and fibrosis stage 0. This can
remove one genuine case and narrow the F0 population.
Explants and biopsy procedures can confound F4.

**Placenta.** Combine [GSE307289](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE307289)
(492), [GSE71678](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE71678) (343),
[GSE169598](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE169598) (96),
[GSE100197](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE100197) (82)
and [GSE98224](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE98224) (48).
Remove Vancouver replicates and the shared plate, check for overlapping slide
IDs, use the recorded gestational age and include Toronto's fractional weeks.
Vancouver reports whole weeks. The other three series already include
fractions. Toronto and Vancouver come from [one study](https://pubmed.ncbi.nlm.nih.gov/29092053/)
and share upstream laboratory processing. Holding out a GEO series therefore
does not guarantee independent preprocessing.
The release spans 24 to 42.4 weeks. Rank Toronto CpG names by 64-bit BLAKE2b,
intersect the first 65,000 with the other arrays and take the first 30,000
shared probes. The exact panel was checked against GPL13534 chromosomes 1–22
and is protected by a digest. Age range, pathology, label precision and upstream
preprocessing differ between studies. This is a retrospective estimate at delivery.

**4C.** Use QC-passing [4C serum Olink measurements from Bartolomaeus and colleagues](https://zenodo.org/records/20622389).
Keep the 77 raw NPX columns, including negative and nonzero below-limit values.
Nine exact zeros across five children match substitutions at half the maximum
detection limit in the release's imputed columns and `analytes_lod.csv`.
Mask those nine entries. The released imputed values never enter the models. Pair
adjacent plates 1–2 through 9–10. Upstream normalization across plates 1–9
and an atypical final plate limit batch independence. This is cross-sectional
estimation of a kidney function measure.

**CheckMate 025.** [ST001237, AN002055](https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?StudyID=ST001237)
contains 741 baseline sera across both treatment arms. The dictionary describes
0 as failure and 1 as censoring. The file contains 505 dashes and 236 ones.
We interpret the dash as the failure level. Exclude 21 early censored patients. Use
the deposited log10 peak areas without the Kyn/Trp ratio or the two additional
absolute measurements. Numeric filename prefixes define five equal blocks of
144. They approximate acquisition order and can share trial sites. Pooled
quality control, treatment and medication effects limit interpretation.
The [source record](https://www.metabolomicsworkbench.org/rest/study/study_id/ST001237/summary)
lists [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).

Both survival tasks require positive follow-up and known status. A death at the
cutoff counts as an event. A later death or recorded follow-up beyond the horizon
counts as a negative. Censoring at or before the horizon is excluded, which can
introduce selection bias.

**GAinS.** Use day-one plasma from [Mi and colleagues, PXD039875](https://www.ebi.ac.uk/pride/archive/projects/PXD039875).
Remove 22 contamination-associated proteins before log2 transformation and
within-sample median centering. Zero intensity denotes non-detection. Plate
blocks cover 1–6, 7–12, 13–17, 18–23 and 24–28. Upstream IonQuant
match-between-runs crosses these boundaries. The target is a transcriptomic
endotype. Both detection patterns and intensities carry predictive information.
Of 2,760 raw columns, 183 meet the 50% missingness threshold across the pooled
cohort. This count is descriptive. Filtering separately within the five
full training folds retains 181–187 columns before the feature cap.

**NHANES.** Use the [NCHS public-use files](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx)
for five cycles from 2009 through 2018. Adults must have fasted for at least
8.5 and under 24 hours, with positive fasting weight, insulin and HbA1c, and
available triglycerides, white cell count and albumin. Withhold glucose,
insulin, calculated osmolality, design fields and cycle identifiers. Use of an
unweighted fasting subset limits population inference. Adult education is
structurally missing at ages 18–19. The benchmark keeps reported values across
[blood count](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/CBC_H.htm)
and [chemistry analyzer changes](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BIOPRO_J.htm).
Cycle transfer includes the instrument changes in 2013–14 and 2017–18.
For repeated pressure readings, omit the first observed reading when there
are multiple readings. Following the [NHANES physician manual](https://wwwn.cdc.gov/nchs/data/nhanes/public/2017/manuals/2018-Physician-Examination-Manual-508.pdf#page=66),
average only the nonzero diastolic measurements in the 121 mixed cases and
retain zero for the 29 with only zero readings.

## Reproducing the checks

Install the checkout and pytest with Python 3.13. The ordinary test suite uses
small offline fixtures. For source verification set `TABBENCH_CLINICAL_CACHE`
to a writable **bio** cache directory. An empty directory triggers a multi-GB
build and many individual PDAC requests. A warm directory reuses the assembled
tables. Keep this cache private.

```bash
uv pip install -e . pytest
TABBENCH_CLINICAL_CACHE="$PWD/.cache/bio" python -m pytest -q tests/bio/test_clinical.py
```

[The registry](src/tabbench_bio/bio/data/bio_datasets.json) supplies source
URLs, citations, terms and SHA-256 digests. The PDAC loader also pins normalized
GDC and ICGC manifests and verifies individual file checksums. It retains
verified manifests in the private source cache for offline reassembly. Fresh
builds still depend on the live APIs, including cBioPortal and Metabolomics
Workbench. A changed release or response format can prevent a cold build.
Keep the verified raw cache for reproducibility. All ten tasks disable redistribution
of source data. The DIVINE and 4C transformations above use releases under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The audit checks aligned identifiers, row and feature counts, finite targets,
duplicate profiles, forbidden predictors, class coverage and the exact outer test
partition. The cross-study tissue screen flags profile correlations of 0.99
or higher. It cannot rule out a patient re-assayed across studies. Inner
group separation is checked at all seven budgets for seeds 0–4 and 42,
including the adjusted validation fraction for small multiclass samples.
Grouped regression keeps the first feasible split with two or more rows
per side. The clinical sampler retries a draw only if no study can satisfy
that condition. For clinical classification with at least two allocated examples
per class, use the first deterministic stratified training draw that permits one
group and its complement to contain all classes. Preserve the standard class
quotas and fail after 100 unsuccessful draws. Only seven 20-row draws changed
in this release, three in eICU and four in fibrosis. Every model sees the same
training rows. Outer test rows and label counts remain fixed.

The benchmark drops columns with more than 50% missing values in the sampled
training data. These tasks also remove training-constant columns before random
feature capping. Missing values then follow each model's configured policy.

The local integration check used Python 3.13, pandas 2.3.3 and NumPy 2.4.6.
At the 2,000-feature cap and 20 training rows, the CLI produced 105
classification and 45 regression scores across DUMMY, LR and LR-TUNED. The
three models agreed on the held-out target digest for every fold. All 50
tuning records used grouped validation and completed the seven-candidate grid.
REALMLP and TABM each completed placenta folds 1 and 4 at that cap and budget.

## Replay of the original 46 datasets

The comparison against `54ecf23` covered 230 outer folds, all seven training
budgets and all four feature caps for cache identity. Every split, training
draw and cache path matched. At 2,000 features, DUMMY and KNN predictions,
class probabilities and metrics matched between revisions for all 920 fits
using 20 rows and the full training split. The full-training replay of saved
fold scores also produced identical Elo results across all 32 metric and
modality combinations at that cap.

The historical MGYS00001056 and MGYS00005379 caches predate the correction
to multiclass. The replay checked their archived fingerprints and three
observed classes, then corrected only the task type in memory. Both revisions
require refreshed caches for normal use. Against the published predictions,
all 5,086 successful DUMMY results matched across the grid. With the original
CPU count, 459 of 460 KNN results matched exactly. In TDC-AqSolDB fold 2 at
20 rows, two predictions differed at ties for the fifth neighbour and one
changed by less than `1e-12`. Both revisions produced the same local RMSE
(2.348949, compared with 2.348939 in the published run).

## Baseline checks

These are local CPU diagnostics for the source releases above. Each entry is
the unweighted mean of five held-out fold scores at up to 10,000 features and
100 training rows. Use the native DUMMY and RF estimators with default parameters,
fold index as the seed and argmax classification. Higher macro-F1 and lower RMSE
are better. RMSE is in target units, including log units where shown.

| Task | Metric | DUMMY | RF |
| --- | --- | ---: | ---: |
| PDAC | Macro-F1 | 0.4031 | 0.5217 |
| CRC | Macro-F1 | 0.3152 | 0.6480 |
| DIVINE | Macro-F1 | 0.4492 | 0.5548 |
| eICU | Macro-F1 | 0.4780 | 0.4780 |
| Fibrosis | Macro-F1 | 0.0758 | 0.2147 |
| Placenta | RMSE, weeks | 3.1955 | 2.5666 |
| 4C | RMSE, log eGFR | 0.3797 | 0.2645 |
| CheckMate | Macro-F1 | 0.3453 | 0.6339 |
| GAinS | Macro-F1 | 0.3605 | 0.6614 |
| NHANES | RMSE, log HbA1c | 0.1545 | 0.1467 |

Three results warrant particular care before interpreting a ranking.

- **eICU** had zero positive RF predictions at 100 training rows despite a mean
  AUROC of 0.704. Full training folds gave one positive prediction in total
  and a mean AUROC of 0.801. The fixed decision rule matters sharply here.
- **GAinS** gave a full-training RF AUROC of 0.721 using just binary missingness
  indicators and 0.823 using the measured inputs. For the same diagnostic on
  DIVINE, eICU and CheckMate, missingness alone gave 0.508, 0.545 and 0.471.
  Run this check after training-only column filtering, replacing features by
  their missing-value masks while retaining the original target.
- **Placenta** had a mean fold R² of −0.223, with two negative folds. Report
  study-specific errors because the mean RMSE hides substantial variation.

These checks establish reproducible benchmark inputs and expose limitations.
They do not constitute a full model sweep or clinical validation.
