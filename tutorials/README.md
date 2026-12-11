# Roxy Tutorials

A practical introduction to **classical protein and peptide descriptors with [Roxy](https://github.com/kren-ai-lab/roxy)**.

This tutorial collection shows how amino-acid sequences can be characterized through multiple interpretable descriptor families, how descriptor parameters change the numerical representation, and how several complementary descriptor blocks can be assembled into one auditable feature matrix.

The three notebooks use the same antibacterial peptide (**ABP**) dataset so that the biological observations remain fixed while the descriptor definition changes.

> These tutorials focus on **classical sequence characterization and representation construction**. They do not attempt to identify a universally optimal descriptor set, perform feature selection, impute undefined values, or train predictive models.

---

## Overview

Roxy represents protein and peptide sequences through interpretable numerical descriptors.

Rather than exposing one fixed representation, it provides several complementary families describing aspects such as:

```text
amino-acid sequence
        │
        ├── composition
        ├── physicochemical properties
        ├── residue-property scales
        ├── sequence-order relationships
        ├── complexity
        ├── positional organization
        ├── functional residue groups
        └── pseudo-composition
                  │
                  ▼
          tabular descriptor blocks
```

The tutorials progressively move from discovering the public descriptor families to configuring individual descriptors and finally assembling a reproducible multi-family representation.

| # | Notebook | Main question | Main topics |
|---|---|---|---|
| **01** | [`01_descriptor_families.ipynb`](01_descriptor_families.ipynb) | What descriptor families are available and what kind of sequence information do they encode? | Descriptor registry, AAIndex, autocorrelation, complexity, composition, CTD, hybrid summaries, motif-related descriptors, physicochemical descriptors, positional descriptors, PseAAC |
| **02** | [`02_configurable_descriptors.ipynb`](02_configurable_descriptors.ipynb) | How do scientifically meaningful parameters change a descriptor representation? | AAIndex accessions, pH, local/terminal windows, full-alphabet k-mers, autocorrelation lags, custom residue groups, sliding windows, PseAAC parameters |
| **03** | [`03_multifamily_descriptor_matrix.ipynb`](03_multifamily_descriptor_matrix.ipynb) | How do we combine complementary descriptor families into one traceable numerical matrix? | Descriptor panel design, block computation, feature manifest, joins by ID, numerical QC, non-finite values, constant features, metadata separation |

The notebooks are designed to be followed in order, although each notebook remains sufficiently self-contained to be inspected independently.

---

# Learning path

```text
01 — Descriptor families
│
│   sequence
│      ↓
│   inspect DESCRIPTOR_REGISTRY
│      ↓
│   one representative descriptor
│   from each family
│
▼
02 — Configurable descriptors
│
│   descriptor
│      ↓
│   explicit parameters
│      ↓
│   changed feature values
│   and/or changed feature schema
│
▼
03 — Multi-family matrix
    │
    ├── define panel
    ├── compute blocks
    ├── preserve IDs
    ├── join safely
    ├── build feature manifest
    └── audit matrix quality
             ↓
      reproducible descriptor representation
```

The central idea throughout the collection is:

> **A descriptor is not fully defined by its name alone. Its family, configuration, feature schema, and numerical behavior are all part of the representation.**

---

# Shared tutorial dataset

All three notebooks use the same demonstration dataset:

```text
data/
└── demo_ABP/
    └── abp_sequences.csv
```

The examples focus on **antibacterial peptide sequences**.

The only biological input required to compute descriptors is:

| Column | Description |
|---|---|
| `sequence` | amino-acid sequence |

If the source dataset already contains an `id` column, the tutorials preserve it.

If no ID is available, deterministic tutorial identifiers are created so independently computed descriptor blocks remain traceable to the original sequence.

Additional columns such as:

```text
label
source
class
other metadata
```

remain external to descriptor computation.

---

## Data provenance

The 16,556-row ABP CSV is the tutorial copy of the antibacterial peptide dataset derived from [UniDL4BioPep](https://github.com/dzjxzyd/UniDL4BioPep). The [source publication](https://academic.oup.com/bib/article/24/3/bbad135/7107929) and processing details are recorded in [`data/demo_ABP/metadata.json`](data/demo_ABP/metadata.json). The metadata reports an MIT license and a 2026-09-30 processing date. The notebooks use this fixed CSV only; they do not download data.

---

## Sequence validation

Before descriptor generation, the tutorials:

- normalize sequence case;
- remove surrounding whitespace;
- require non-empty sequences;
- require the 20 canonical amino acids;
- preserve one unique ID per observation.

The canonical alphabet used in these tutorials is:

```text
A C D E F G H I K L M N P Q R S T V W Y
```

Roxy can perform internal sequence handling, but explicit validation is intentionally kept visible in the tutorials so input problems are not hidden inside descriptor calculation.

---

# Tutorial 01 — Descriptor families

[`01_descriptor_families.ipynb`](01_descriptor_families.ipynb) introduces the public Roxy descriptor ecosystem.

The first objective is not to compute every descriptor available in the library.

Instead, the notebook teaches how to:

```text
inspect the public registry
        ↓
identify descriptor families
        ↓
instantiate descriptors
        ↓
compute one representative block per family
        ↓
inspect feature names and dimensionality
```

---

## The descriptor registry

Roxy exposes its descriptor classes through:

```python
DESCRIPTOR_REGISTRY
```

Each registry entry associates a public descriptor key with the corresponding implementation.

The tutorial uses the registry as the authoritative map of the currently available descriptor API rather than maintaining a separate manually written catalog.

This makes it possible to inspect:

- which descriptors are registered;
- which families they belong to;
- how many descriptors are currently available in each family.

---

## Representative descriptor families

Tutorial 01 computes one default representative from each family.

| Family | Representative descriptor | Main perspective |
|---|---|---|
| `aaindex` | `aaindex` | residue-property scale summaries |
| `autocorrelation` | `autocorrelation` | physicochemical relationships across sequence lags |
| `complexity` | `entropy_complexity` | sequence diversity, entropy, and repetition |
| `composition` | `aac` | amino-acid composition |
| `ctd` | `ctd_classic` | grouped composition, transition, and distribution |
| `hybrid` | `family_summary` | compact multi-perspective summaries |
| `motif` | `functional_residue_content` | functional residue-group content |
| `physicochemical` | `charge` | charge-related sequence properties |
| `positional` | `normalized` | normalized positions of residue groups |
| `pseudo` | `pseaac` | composition with sequence-order terms |

The purpose is to understand the **scope and structure** of Roxy, not to claim that these specific default descriptors should be used in every study.

---

## AAIndex descriptors

AAIndex descriptors summarize amino-acid property scales across the sequence.

Conceptually:

```text
amino-acid sequence
        ↓
AAIndex residue values
        ↓
sequence-level summary statistics
```

AAIndex-based representations are useful when the selected residue scale has a clear interpretation relevant to the scientific problem.

The exact AAIndex accession is therefore part of the descriptor definition.

---

## Autocorrelation descriptors

Autocorrelation descriptors quantify relationships between residue-property values at defined sequence separations.

Conceptually:

```text
property profile along sequence
        ↓
lag = 1, 2, 3, ...
        ↓
relationship between positions
separated by that lag
```

Roxy's autocorrelation family includes several classical formulations, including:

```text
Moreau–Broto
Moran
Geary
```

These descriptors introduce explicit sequence-order information into otherwise residue-property-based representations.

---

## Complexity descriptors

The complexity family captures properties related to:

- residue diversity;
- entropy;
- repetition;
- low-complexity behavior.

These features characterize sequence organization from a different perspective than simple composition.

Two peptides can have similar overall composition while differing substantially in how repetitive or diverse their residue arrangement is.

---

## Composition descriptors

Amino-acid composition is one of the most direct classical representations:

```text
sequence
   ↓
fraction or count of each residue
```

Composition provides a compact global summary but discards residue position.

It is therefore complementary to descriptors that explicitly encode sequence order or location.

---

## CTD descriptors

CTD stands for:

```text
Composition
Transition
Distribution
```

These descriptors group residues according to physicochemical classes and summarize:

- how much of each group occurs;
- how often transitions occur between groups;
- where groups appear along the sequence.

CTD therefore combines global and positional aspects within one classical descriptor framework.

---

## Hybrid descriptors

Hybrid descriptors provide compact summaries drawing information from several descriptor perspectives.

Tutorial 01 includes `family_summary` as the representative hybrid example.

Later, Tutorial 03 intentionally avoids this block because the final matrix already includes several detailed descriptor families and the hybrid summary would overlap conceptually with them.

---

## Functional residue and motif-related descriptors

The motif family includes descriptors that summarize residue groups or sequence characteristics associated with functional sequence patterns.

The tutorial uses:

```text
functional_residue_content
```

as a representative example.

These features should be interpreted as numerical sequence descriptors, not as direct evidence of biological function.

---

## Physicochemical descriptors

The representative physicochemical example is the charge descriptor.

Charge-related features can depend on:

- pH;
- sequence length;
- local windows;
- terminal regions.

This makes physicochemical descriptors especially useful for illustrating why configuration must remain explicit.

Tutorial 02 explores this in detail.

---

## Positional descriptors

Positional descriptors ask:

> **Where do selected residue groups occur along the sequence?**

This complements composition.

For example, two peptides may contain the same number of cationic residues while placing them in different regions of the sequence.

A purely compositional representation cannot distinguish those cases.

---

## Pseudo-amino-acid composition

PseAAC extends standard composition by including sequence-order information.

Conceptually:

```text
amino-acid composition
        +
property correlations across residue lags
        ↓
pseudo-amino-acid composition
```

Its parameters determine how much order information enters the representation.

Tutorial 02 makes those choices explicit.

---

# Undefined and non-finite descriptor values

One important topic introduced immediately in Tutorial 01 is that some descriptors can be mathematically undefined for particular sequences or parameter settings.

Examples include:

- a ratio whose denominator is zero;
- an autocorrelation lag longer than the available sequence;
- a residue-group statistic when that group is absent;
- a local-window feature when the peptide is shorter than the selected window.

In these cases, Roxy may return values such as:

```text
NaN
```

instead of silently replacing them.

This is deliberate and scientifically useful.

A non-finite value is **not automatically an implementation error**.

The tutorials therefore follow the rule:

```text
undefined descriptor
        ↓
keep visible
        ↓
audit explicitly
        ↓
decide treatment downstream
```

Imputation is not hidden inside descriptor generation.

---

# Tutorial 02 — Configurable descriptors

[`02_configurable_descriptors.ipynb`](02_configurable_descriptors.ipynb) develops the most important reproducibility idea in the Roxy series:

> **Descriptor configuration is part of the representation itself.**

Two descriptor objects with the same general biological purpose can generate different numerical feature spaces when their parameters differ.

A parameter can affect a representation in two major ways.

### Change feature values

For example:

```text
charge at pH 5
≠
charge at pH 9
```

even when the output column names remain unchanged.

### Change feature schema

For example:

```text
more AAIndex codes
more lags
more window sizes
larger k
```

can change the number and identity of generated columns.

Both effects matter for reproducibility.

---

# AAIndex configuration

`AAIndexDescriptor` is configured through options such as:

```text
codes
include_terminal
terminal_window
```

Tutorial 02 uses two explicit AAIndex accessions:

```text
ANDN920101
KYTJ820101
```

and demonstrates that adding scales or terminal summaries changes the resulting representation.

Roxy bundles the AAIndex table required by these descriptors, so the example does not depend on an external AAIndex download.

For reproducible reporting, the accession codes should always remain explicit.

---

# Charge configuration

`ChargeDescriptor` exposes scientifically meaningful controls including:

```text
ph_values
local_window
terminal_window
```

These settings answer different questions.

### `ph_values`

Changes the ionization state used to estimate charge-related quantities.

```text
same peptide
+
different pH
→
different numerical charge representation
```

### `local_window`

Controls the sequence scale over which local charge patterns are summarized.

### `terminal_window`

Controls how much of the N- and C-terminal regions contributes to terminal summaries.

For short peptides, these windows can cover a substantial fraction of the complete sequence, so they must be selected and reported carefully.

---

# Full-alphabet k-mer descriptors

Roxy provides a full-alphabet k-mer descriptor in which the possible vocabulary is defined by the canonical amino-acid alphabet.

For a selected `k`:

```text
vocabulary size = 20^k
```

Tutorial 02 explores how changing `k` changes dimensionality.

It also distinguishes the Roxy k-mer representation from the Sylphy k-mer encoder.

Conceptually:

```text
Roxy
fixed complete amino-acid alphabet
counts and/or frequencies

Sylphy
observed vocabulary
TF-IDF weighting
```

They should therefore not be treated as interchangeable merely because both use k-mers.

---

# Autocorrelation lag configuration

`AutocorrelationDescriptor` uses one or more physicochemical property scales and sequence lags.

A lag `d` asks:

```text
How are property values related
between residues separated by d positions?
```

Tutorial 02 varies:

```text
lags
```

and examines how additional lags change feature dimensionality and the number of potentially undefined values.

For short ABPs, sequence length places a natural limit on meaningful lag values.

---

# Positional configuration

Tutorial 02 explores three complementary positional descriptor types:

```text
NormalizedPositionDescriptor
SlidingWindowDescriptor
TerminalDescriptor
```

Each describes sequence organization from a different perspective.

---

## Custom residue groups

`NormalizedPositionDescriptor` accepts explicit residue-group definitions.

The tutorial uses ABP-oriented groups:

```text
cationic → K R
anionic  → D E
aromatic → F W Y
```

These groups are not hidden defaults.

They are part of the representation contract.

Changing the group definitions changes what the numerical features mean.

---

## Sliding-window descriptors

`SlidingWindowDescriptor` summarizes local sequence profiles at defined window sizes.

The tutorial considers quantities such as:

- hydropathy;
- polarity;
- charged fraction;
- aromatic fraction;
- entropy.

The selected window size determines the biological scale at which local sequence structure is summarized.

---

## Terminal descriptors

`TerminalDescriptor` computes features independently for the N- and C-terminal regions.

The terminal window size is particularly important for short peptide datasets because a large requested terminal region may approach the total peptide length.

---

# PseAAC configuration

`PseAACDescriptor` exposes three key configuration components:

```text
lam
w
properties
```

### `lam`

Controls the number of sequence-order correlation lags.

### `w`

Controls the relative contribution of sequence-order information compared with standard amino-acid composition.

### `properties`

Defines which residue-property scales contribute to the order terms.

The default properties used by Roxy include:

```text
hydrophobicity
hydrophilicity
side-chain mass
```

An important lesson from the tutorial is:

```text
same feature names
≠
same representation
```

because changing a parameter such as `w` can change the numerical values while leaving the schema unchanged.

---

# What should be reported for configurable descriptors?

A descriptor name alone may be insufficient for reproducibility.

The tutorials recommend keeping the relevant configuration explicit:

| Descriptor | Configuration that should remain traceable |
|---|---|
| AAIndex | accession codes, terminal inclusion, terminal window |
| Charge | pH values, local window, terminal window |
| Full-alphabet k-mer | `k`, counts/frequencies |
| Autocorrelation | property scales, lags |
| Normalized position | residue-group definitions |
| Sliding window | window sizes |
| Terminal | terminal window sizes |
| PseAAC | `lam`, `w`, property scales |

The general principle is simple:

> **If a parameter can change the numerical matrix, it belongs in the reproducibility record.**

---

# Practical considerations for short peptide datasets

The tutorials use ABPs, so several descriptor choices deserve particular attention.

For short sequences:

- large k-mer alphabets can become highly sparse;
- long autocorrelation lags may be undefined for many peptides;
- large sliding windows may leave few or no complete windows;
- terminal windows can represent most of the entire sequence;
- large PseAAC `lam` values may exceed sequence lengths;
- pH-dependent charge descriptors should be interpreted only at the explicitly selected pH.

These are not limitations that make the descriptors unusable.

They are reasons to choose configuration values in relation to the actual dataset.

---

# Tutorial 03 — Multi-family descriptor matrix

[`03_multifamily_descriptor_matrix.ipynb`](03_multifamily_descriptor_matrix.ipynb) combines the first two tutorials into one practical representation-building workflow.

The objective is:

```text
selected descriptor panel
        ↓
independent Roxy blocks
        ↓
block-level quality audit
        ↓
feature manifest
        ↓
join by sequence ID
        ↓
complete numerical matrix
        ↓
matrix-level quality audit
```

The notebook deliberately does **not** compute every Roxy descriptor.

More features are not automatically better.

A very large concatenated representation can contain:

- overlapping information;
- undefined values;
- constant features;
- highly correlated variables;
- unnecessarily high dimensionality.

The descriptor panel is therefore defined explicitly before computation.

---

# Descriptor panel used in Tutorial 03

The multi-family matrix contains nine deliberately selected blocks.

| Family | Descriptor | Configuration | Main information |
|---|---|---|---|
| composition | AAC | default | residue composition |
| physicochemical | Charge | pH 7, local window 5, terminal window 5 | charge organization |
| complexity | Entropy complexity | default | sequence diversity and repetition |
| aaindex | AAIndex | ANDN920101 + KYTJ820101, terminal summaries, window 5 | residue-property summaries |
| ctd | CTD classic | default | grouped composition, transition, distribution |
| autocorrelation | Autocorrelation | lags 1–3 | physicochemical sequence order |
| positional | Normalized position | cationic KR, anionic DE, aromatic FWY | residue-group location |
| motif | Functional residue content | default | functional residue-group content |
| pseudo | PseAAC | `lam=3`, `w=0.05` | composition + order terms |

The hybrid `family_summary` descriptor is intentionally omitted from the final panel because several of its perspectives are already represented by the detailed blocks.

The panel is illustrative.

It is not presented as a universally optimal descriptor set.

---

# Compute descriptor blocks independently

Each descriptor is computed as an independent block.

Conceptually:

```text
same sequence IDs
      │
      ├── AAC block
      ├── charge block
      ├── entropy block
      ├── AAIndex block
      ├── CTD block
      ├── autocorrelation block
      ├── positional block
      ├── motif block
      └── PseAAC block
```

Before any concatenation, the notebook verifies that every block:

- contains an `id` column;
- has the expected number of rows;
- contains unique IDs.

This prevents silent row misalignment during assembly.

---

# Block-level quality audit

Before joining descriptor blocks, Tutorial 03 audits each one separately.

For each block it records:

```text
number of features
number of numerical values
number of non-finite values
fraction of non-finite values
number of features containing non-finite values
number of constant features among finite values
```

This makes it possible to identify which descriptor families contribute quality issues before those features are merged into a large matrix.

---

# Feature manifest

A central object created by Tutorial 03 is:

```text
feature_manifest
```

Each feature is associated with:

```text
feature name
descriptor block
descriptor family
configuration
```

Conceptually:

```text
feature
   ↓
where did it come from?
   ↓
which descriptor?
which family?
which parameters?
```

This becomes especially important once hundreds of numerical columns are assembled.

The manifest ensures that every feature remains interpretable and traceable.

---

# Feature-name uniqueness

Roxy prefixes descriptor outputs to reduce collisions between independently computed blocks.

The tutorial nevertheless verifies feature-name uniqueness explicitly before joining.

The workflow is:

```text
collect all feature names
        ↓
count occurrences
        ↓
duplicate?
    ├── yes → stop
    └── no  → continue
```

This is preferable to assuming that independent descriptor blocks can always be concatenated safely.

---

# Join by biological identity

Descriptor blocks are joined using:

```text
id
```

not row position.

The assembled matrix is validated to ensure:

- the final row count matches the source dataset;
- every original ID is present;
- no ID appears twice;
- no unexpected ID has entered;
- metadata columns are not part of the numerical feature block.

This gives the final representation an explicit identity contract.

---

# Numerical dtype audit

The final descriptor representation should contain:

```text
id
+
numeric descriptor columns
```

Tutorial 03 verifies that descriptor features use numerical dtypes.

Columns such as:

```text
sequence
label
source
length
```

remain outside the numerical feature block.

---

# Matrix-level non-finite audit

After joining, the complete matrix is checked again for:

```text
NaN
+Inf
-Inf
```

at both levels:

```text
feature
```

and:

```text
sequence
```

The tutorial does **not** automatically:

```text
fill NaN with zero
drop rows
drop features
```

because those are downstream analytical decisions.

This is a deliberate boundary.

---

# Constant-feature audit

The final matrix is also checked for features that are constant across the current dataset when considering their finite values.

A constant feature may be:

- mathematically valid;
- perfectly reproducible;
- completely uninformative for a specific downstream statistical or predictive task.

Roxy generates the descriptor.

The decision to remove or retain the feature belongs to the downstream workflow.

---

# Keep metadata separate from model features

Tutorial 03 maintains two conceptual objects:

```text
metadata
```

and:

```text
numerical representation
```

The final joined object can contain both for convenience:

```text
descriptor_dataset
├── metadata
│   ├── id
│   ├── sequence
│   ├── label
│   └── length
│
└── numerical features
    └── feature_columns
```

Downstream analyses should use the explicit:

```text
feature_columns
```

list rather than assuming that every column in the joined dataset is a model feature.

This prevents labels or biological metadata from accidentally entering the representation.

---

# Main in-memory outputs from Tutorial 03

The final tutorial produces several reusable objects:

| Object | Purpose |
|---|---|
| `metadata_df` | biological identifiers and metadata |
| `descriptor_blocks` | independent Roxy feature blocks |
| `feature_manifest` | feature → descriptor/family/configuration mapping |
| `feature_matrix` | `id` + assembled numerical representation |
| `feature_columns` | explicit numerical feature list |
| `feature_quality` | per-feature numerical QC |
| `sequence_quality` | per-sequence non-finite-value audit |
| `descriptor_dataset` | metadata reattached to the complete representation |

These outputs separate representation construction from downstream data-cleaning or modeling policy.

---

# What the Roxy tutorials intentionally do not do

The Roxy collection stops after **descriptor generation, configuration, assembly, and audit**.

It does not decide:

- which descriptor family is biologically best;
- which descriptor panel is universally optimal;
- how missing or undefined values should be imputed;
- whether constant features should be removed;
- whether correlated features should be filtered;
- whether descriptors should be standardized;
- whether two biological classes differ statistically;
- whether dimensionality should be reduced;
- whether a feature is predictive;
- which model should be trained.

Those questions require downstream analytical context.

They belong naturally to tools such as:

```text
Ruddy
BioSieve
Saber
```

depending on the scientific task.

---

# Reproducibility principles

The three notebooks share several conventions.

### Descriptor configuration is explicit

Parameters that change feature values or schema are never treated as hidden implementation details.

### Biological identity is preserved

Descriptor blocks are associated with sequence IDs and assembled by ID rather than positional assumptions.

### Labels remain external

Class labels and metadata are not used to compute Roxy descriptors.

### Undefined values remain visible

Non-finite descriptor outputs are audited instead of silently overwritten.

### Feature provenance is preserved

The final multi-family workflow records which descriptor, family, and configuration produced every feature.

### Feature construction is separated from feature selection

Roxy generates numerical descriptors.

Whether those descriptors are statistically informative, redundant, stable, or predictive is a later analytical decision.

---

# Requirements

From the Roxy repository root, use Python 3.11 through 3.14 and install the package with the tutorial dependencies (Jupyter kernel and notebook runner):

```bash
uv sync --group tutorials
uv run jupyter lab tutorials/
```

The notebooks import the installed `roxy` package and read their data relative to the `tutorials/` folder, so run them with `tutorials/` as the working directory (Jupyter does this by default). To execute all notebooks headlessly:

```bash
uv run pytest --nbmake tutorials/
```

Roxy is distributed on PyPI as:

```text
roxylib
```

and imported in Python as:

```python
import roxy
```

The tutorial workflows primarily use:

- **Roxy**
- **Polars**
- **NumPy**

The AAIndex resource required by the demonstrated AAIndex descriptors is bundled with Roxy.

No external AAIndex download is required for the tutorial examples.

---

# Repository layout

Within the Roxy repository, the collection is:

```text
tutorials/
  README.md
  01_descriptor_families.ipynb
  02_configurable_descriptors.ipynb
  03_multifamily_descriptor_matrix.ipynb
  data/demo_ABP/abp_sequences.csv
  data/demo_ABP/metadata.json
```

The CSV and source metadata are kept together under `tutorials/data/demo_ABP/`.

---

# Relationship to the KrenAI ecosystem

Roxy provides interpretable classical sequence descriptors.

Conceptually:

```text
protein / peptide sequences
          ↓
         Roxy
          ↓
classical numerical descriptors
          │
          ├── exploratory analysis
          ├── feature engineering
          ├── distance calculations
          ├── redundancy-aware workflows
          └── supervised machine learning
```

In the KrenAI ecosystem, Roxy representations are naturally reused where classical descriptors are scientifically appropriate.

Examples include:

```text
Roxy
  ↓
Ruddy
EDA and feature engineering
```

```text
Roxy
  ↓
BioSieve
descriptor-space redundancy
and distance-aware splitting
```

```text
Roxy
  ↓
Saber
classical supervised machine learning
```

These downstream integrations are demonstrated in the corresponding tutorial collections.

The role of the Roxy tutorials themselves remains focused:

> **construct interpretable, configurable, traceable classical sequence representations.**

---

# Roxy and Sylphy are complementary

Roxy and Sylphy both transform biological sequences into numerical representations, but they do so through different representation philosophies.

Conceptually:

```text
Roxy
├── classical descriptors
├── interpretable properties
├── explicit scientific configuration
└── feature-level semantics

Sylphy
├── sequence encoders
├── protein language models
├── learned embeddings
└── latent representation spaces
```

Neither family is intrinsically superior.

They preserve different information and can be compared downstream under a controlled evaluation design.

---

# Suggested next steps

After completing the Roxy collection, three natural directions are available.

### Explore the descriptor space

```text
Roxy
  ↓
Ruddy
```

Use exploratory analysis, statistical comparison, correlation analysis, and feature-engineering workflows.

### Use descriptors for data-centric splitting

```text
Roxy
  ↓
BioSieve
```

Use the descriptor matrix as a numerical geometry for redundancy reduction or distance-aware partitioning.

### Train predictive models

```text
Roxy
  ↓
Saber
```

Use the final descriptor matrix as input to controlled classical machine-learning workflows.

These are downstream possibilities, not mandatory dependencies.

---

# Tutorial series summary

The three notebooks form one coherent progression:

```text
01_descriptor_families.ipynb
        ↓
What descriptor families exist?
What information do they capture?
        ↓
02_configurable_descriptors.ipynb
        ↓
Which parameters define each representation?
How do values and schema change?
        ↓
03_multifamily_descriptor_matrix.ipynb
        ↓
How do we assemble complementary blocks safely?
How do we audit the final numerical matrix?
```

Together they establish the complete representation-building contract needed before Roxy features are passed into downstream KrenAI workflows.

---

# Roxy

For the library source code, installation instructions, API documentation, and command-line reference, see the official Roxy project:

**https://github.com/kren-ai-lab/roxy**

This directory contains the tutorials; the repository root contains the Roxy source and reference documentation.
