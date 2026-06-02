# GPV — End-to-End Value Measurement Experiment

Replicating and extending the GPV paper (Ye et al., 2024, AAAI 2025) with a streamlined end-to-end approach using strong reasoning models.

## Hypothesis

A single strong LLM (DeepSeek-v4-pro) with a well-designed prompt can match or exceed the construct validity of GPV's three-stage pipeline (chunking → perception parsing → ValueLlama → aggregation) for measuring Schwartz human values from text.

## Directory Structure

```
.
├── data/scripts/          # Data pipeline: download + filter Blog Authorship Corpus
├── src/                   # Reusable code
│   ├── prompt.py          # E2E prompt templates (Schwartz value definitions)
│   ├── api_client.py      # DeepSeek API client with response parsing
│   ├── pvd.py             # PVD dictionary download, parsing, and scoring
│   ├── metrics.py         # Construct validity, MDS, gender analysis
│   └── sampling.py        # Shared sampling utilities
├── experiments/           # Experiment entry points
│   ├── e2e_human/         # End-to-end: raw blog → value vector
│   │   ├── run_async.py   # Main runner (async, 6-concurrent, resumable)
│   │   ├── run.py         # Deprecated sync version
│   │   └── analyze.py     # Standalone E2E analysis
│   ├── pvd_human/run.py   # PVD baseline: raw blog → dictionary-based value vector
│   └── analyze_all.py     # Combined analysis: E2E vs PVD vs GPV (paper)
└── requirements.txt       # Python dependencies
```

## Setup

```bash
pip install -r requirements.txt
export DEEPSEEK_API_KEY="sk-..."
```

## Usage

### 1. Download and filter the Blog Authorship Corpus

```bash
python data/scripts/download_and_filter.py
```

Filters to ~1300 blogs using the same criteria as the paper (gender not empty, word count > 1000, no URLs/special chars).

### 2. Run PVD baseline

```bash
python experiments/pvd_human/run.py --sample 500 --seed 42
```

Downloads the Ponizovskiy et al. (2020) Refined Dictionary (1068 words) and scores all blogs.

### 3. Run end-to-end measurement

```bash
python experiments/e2e_human/run_async.py --sample 500 --seed 42 --concurrency 6
```

Uses DeepSeek-v4-pro to directly output Schwartz 10-dim value vectors from raw blog text. Supports resume on interruption.

### 4. Analyze results

```bash
python experiments/analyze_all.py
```

Generates:
- Construct validity: MDS plots, correlation heatmaps, adjacent/opposing pair analysis
- Concurrent validity: E2E-PVD correlations vs paper's GPV-PVD (Table 7)
- Predictive validity: gender difference comparison vs Schwartz & Rubel (2005)
- All figures saved to `results/figures/`

## Key findings

| Metric | **End-to-End** | PVD | GPV (Paper) |
|--------|:---:|:---:|:---:|
| Adjacent pairs mean r | **+0.237** | +0.153 | positive |
| Opposing pairs mean r | **−0.149** | +0.080 ✗ | negative |
| Cohen's d (effect size) | **2.50** | 0.54 | — |
| Circumplex score | **0.80** | 0.70 | qualitative match |
| Concurrent validity (mean \|r\| with PVD) | **≈0.25** | — | ≈0.07 |
| Gender prediction accuracy | **6/7** | 6/7 | matches expectations |

The end-to-end approach achieves better construct validity than both the PVD dictionary method and demonstrates comparable validity to the paper's GPV pipeline — using a single prompt instead of a three-stage pipeline with a fine-tuned model.

## References

- Ye, H., Xie, Y., Ren, Y., et al. (2024). Measuring Human and AI Values Based on Generative Psychometrics with Large Language Models. AAAI 2025.
- Ponizovskiy, V., et al. (2020). Development and Validation of the Personal Values Dictionary. *European Journal of Personality*, 34(5), 885–902.
- Schwartz, S. H. (1992). Universals in the content and structure of values. *Advances in Experimental Social Psychology*, 25, 1–65.
- Schwartz, S. H., & Rubel, T. (2005). Sex differences in value priorities. *Journal of Personality and Social Psychology*, 89(6), 1010.
- Schler, J., et al. (2006). Effects of Age and Gender on Blogging. *AAAI Spring Symposium*.
