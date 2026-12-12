# Multimodal AI for Personalized Assessment of Human Resilience to Extreme Temperature Conditions

An interpretable machine-learning framework for personalized assessment of human resilience to heat and cold as two complementary physiological dimensions.

<p align="center">
  <img src="materials/temperature-resilience-profiles.png" width="720">
</p>

<p align="center">
  <em>Schematic visualization of personalized temperature-resilience profiles in the two-dimensional heat–cold resilience space; points do not reproduce individual reference-cohort coordinates.</em>
</p>

> Heat resilience and cold resilience are modeled separately rather than collapsed into a single score, allowing asymmetric individual responses to remain visible.

## Research Motivation

People can respond very differently to the same environmental temperature exposure. Individual variation in thermoregulation depends on physiological characteristics, adaptation, fitness, and other personal factors, while resilience to heat does not necessarily imply resilience to cold.

This creates a need for personalized models that move beyond population-average assessment and represent how a specific individual responds across different environmental conditions.

Personalized assessment is relevant to work involving extreme heat, extreme cold, or transitions between them. The physiological demands depend on the exposure and the individual, so each resilience dimension needs to be assessed in its own right.

Representing heat and cold separately supports research into individual response patterns across outdoor, industrial, and temperature-controlled environments, including Arctic regions and hot-climate regions such as the UAE.

## Research Question

**Can resilience to heat and cold be represented as separate personalized dimensions, and how reliably can the resulting profiles be identified from multimodal individual-level data?**

## Research Approach

The study combines interpretable feature aggregation with machine-learning analysis to construct and evaluate personalized temperature-resilience profiles.

> **2,000 individual profiles → 205 analytical features → 14 physiologically interpretable components → H + C resilience indices → 4 personalized profiles → machine-learning classification and validation**

## Data Representation

The analysis uses a reference dataset of **2,000 individual profiles**, synthetically constructed and calibrated from distributions and relationships reported in open physiological, population, and experimental data sources. These are reference profiles, not a prospectively observed participant cohort. The reported validation measures agreement with the reference profile definition; it is not external or clinical validation.

Each profile is represented by **205 analytical features** covering baseline physiological state, heat and cold response, cardiovascular dynamics, thermoregulation, pain response, recovery, biochemical response, individual characteristics, and environmental conditions.

The feature space is reduced to **14 physiologically interpretable components**:

- **7 heat-response components**
- **7 cold-response components**

After robust standardization and orientation, the components are aggregated into two complementary indices:

- **H — Heat Resilience Index**
- **C — Cold Resilience Index**

## Personalized Profile Model

The two resilience indices form a two-dimensional representation of individual temperature resilience, preserving heat and cold response as separate dimensions.

Four personalized profiles are formed from the combination of H and C:

| Profile | Reference cohort |
| --- | ---: |
| Increased resilience to heat and cold | 60 (3%) |
| Predominantly cold-resilient | 240 (12%) |
| Predominantly heat-resilient | 520 (26%) |
| Reduced resilience to heat and cold | 1,180 (59%) |

## Machine Learning Experiments

To understand how much information is needed for reliable profile classification, three Extra Trees models were compared.

| Model | What the model uses | Accuracy | Balanced accuracy | Macro F1 | Min recall |
| --- | --- | ---: | ---: | ---: | ---: |
| Early-response model | Baseline characteristics and measurements available at the beginning of the heat and cold protocols | 63.65% | 34.62% | 35.26% | 2.08% |
| Full post-protocol model | The complete set of 205 features available after the heat and cold protocols were completed | 95.50% | 92.65% | 93.54% | 86.67% |
| Two-index model (H, C) | Only the final Heat Resilience Index (H) and Cold Resilience Index (C) | **98.45%** | **98.88%** | **97.91%** | **98.14%** |

The early-response model tested whether the final profile could be identified before the full physiological response to heat and cold had been observed. Its performance was substantially lower, indicating that early information alone was not sufficient for reliable classification.

The full post-protocol model used all 205 features available after both temperature protocols and achieved high classification quality.

The two-index model used only H and C and achieved the best overall performance, showing that the two-dimensional heat–cold representation can reproduce the four-profile classification with high accuracy.

## Feature Importance

In the full post-protocol Extra Trees model, the two resilience indices were the most informative features. Together, H and C accounted for approximately **48% of total feature importance**, substantially more than any individual physiological feature.

<p align="center">
  <img src="materials/feature-importance.png" width="720">
</p>

<p align="center">
  <em>Feature importance in the full post-protocol Extra Trees model.</em>
</p>

## Application Contexts

The framework is relevant to occupational environments where resilience to high temperatures, low temperatures, or pronounced temperature contrasts may be important.

### Arctic and Cold-Climate Environments

In Arctic environments, temperature resilience is relevant to outdoor work, mining, metallurgy, energy infrastructure, compressor and gas-turbine facilities, and ship engine rooms. Depending on the occupation, workers may be exposed to extremely low temperatures, high-temperature industrial environments, or strong contrasts between them.

### UAE and Hot-Climate Environments

In the UAE and other hot-climate regions, prolonged exposure to extreme heat is relevant to outdoor and industrial work. At the same time, refrigerated facilities and cold-chain logistics create occupational contexts involving low temperatures and pronounced transitions between hot outdoor conditions and controlled cold environments.

These application contexts illustrate why heat and cold resilience are represented as separate dimensions: the same personalized profile can characterize resilience to heat, resilience to cold, and their combination under contrasting temperature conditions.

## Research Presentation

An overview of the research methodology, machine learning experiments, key findings and future research directions.

[View Research Presentation (PDF)](materials/research-presentation.pdf)

## Scientific Article

**Status: Working manuscript — currently in preparation for conference submission.**

The research methodology, experiments, results, and discussion are documented in the current manuscript:

**Personalized Profiling of Human Resilience to Heat and Cold Using Machine Learning**

The manuscript is under active development and may be revised as the research progresses and preparation for submission continues.

[Read the current manuscript](article/personalized-heat-cold-resilience.pdf)


## Implementation

`classify_temperature_profiles.py` implements the frozen operational definition:
raw measurements → signed robust z-scores → H/C indices → threshold rules → profile.
It loads reference parameters from `models/two_index_model.joblib`; it does not call
an Extra Trees predictor. The bundle also contains the fitted two-index Extra Trees
estimator (`operational_model`) used in the ML experiments. The other two model
files contain fitted prediction pipelines.

The numerical rules and profile IDs are unchanged. English profile names match
this README and `temperature_profile_schema.json`. The output contains
`group_name_en`, the indices, profile scores, and a `borderline_review` flag.
“Reduced resilience” denotes the residual category under these reference rules;
it is not a clinical diagnosis or an independently validated impairment threshold.

### Run the Operational Classifier

The pinned dependencies were checked with Python 3.9 by loading all three saved
model artifacts. They describe the verified loading environment, not a recovered
record of the original training environment.

```bash
pip install -r requirements.txt
python classify_temperature_profiles.py examples/input_template.csv results/predictions.csv
```

The supplied CSV contains headers only. Populate it with post-protocol measurements
before classifying individual profiles. `--model` selects an alternative compatible
scoring bundle.

### Reproducibility Status

The repository includes fitted models, frozen scoring parameters, and reported
five-fold validation metrics. Original training/evaluation scripts, fold assignments,
and the full reference dataset are not included, so the reported cross-validation
results cannot currently be reproduced from this repository alone. Running the
operational classifier does not reproduce those ML validation experiments.

### Repository Structure

```text
README.md
requirements.txt
classify_temperature_profiles.py
temperature_profile_schema.json
article/
  personalized-heat-cold-resilience.pdf
materials/
  temperature-resilience-profiles.png
  feature-importance.png
  research-presentation.pdf
models/
  two_index_model.joblib
  full_post_protocol_model.joblib
  early_response_model.joblib
examples/
  input_template.csv
results/
  validation_summary.json
```
