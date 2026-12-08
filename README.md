# Offbeat

Offbeat classifies 12-lead electrocardiograms (ECGs) into the five PTB-XL diagnostic superclasses with a one-dimensional convolutional neural network (CNN) front end followed by a Transformer encoder. The input is a sequence of 250 to 1,000 samples per lead at 100 Hz (2.5 to 10 s). The output is five independent sigmoid scores for normal ECG (NORM), myocardial infarction (MI), ST/T change (STTC), conduction disturbance (CD) and hypertrophy (HYP); a recording can carry several labels at once. Offbeat is compared with a training-prevalence predictor, logistic regression on hand-made waveform features, and two neural baselines that share its CNN front end: mean pooling and a bidirectional LSTM.

**At a glance**

- **Main result:** Offbeat reaches a test macro-AUROC of 0.926 ± 0.004 over three training seeds. The CNN with mean pooling reaches 0.925 ± 0.004, and a paired patient bootstrap puts the difference (+0.0013, 95% interval −0.0012 to +0.0038) within test-sample uncertainty.
- **Report:** [report/final_report.pdf](report/final_report.pdf), with its LaTeX source in [report/](report/). The project proposal is [report/proposal.pdf](report/proposal.pdf).
- **Numbers:** every reported number is stored in [results/benchmark.json](results/benchmark.json). The result tables in this file are written by `python -m offbeat.aggregate --readme README.md` from the experiment outputs, not typed by hand.

**Contents:** [Quick start](#quick-start) · [Model](#model) · [Data](#data) · [Training](#training) · [Results](#results) · [Reproduce](#reproduce) · [Repository layout](#repository-layout) · [Ethics and limitations](#ethics-and-limitations) · [Authors](#authors) · [References](#references)

## Quick start

Requires Python 3.12. From the root of a clone of this repository:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover tests   # 19 unit and end-to-end tests; a few seconds, no dataset needed
python -m offbeat.figures           # redraws the architecture, training and experiment figures from results/benchmark.json
```

Retraining requires the PTB-XL dataset (about 1.8 GB). The full study, 35 training runs plus evaluation, took about 2 hours on an Apple M2 Pro GPU (MPS backend). See [Reproduce](#reproduce) for the complete sequence.

## Model

![Offbeat forward pass](figures/architecture.png)

**Forward pass.** For an input $X \in \mathbb{R}^{12 \times T}$:

1. **CNN front end.** Three Conv1d → BatchNorm → ReLU blocks with kernel sizes 7, 5 and 5, stride 2 and channels 64, 128 and 128 turn $X$ into $\lceil T/8 \rceil$ tokens of width 128. Each token sees 31 input samples (0.31 s), and adjacent tokens are 8 samples apart.
2. **Token sequence.** A learned [CLS] token is prepended and learned positional embeddings (up to 126 positions) are added.
3. **Transformer encoder.** Four pre-LayerNorm encoder layers, each computing $u = x + \mathrm{Attention}(\mathrm{LN}(x))$ and $x' = u + \mathrm{FFN}(\mathrm{LN}(u))$, with 4-head self-attention, model width 128 and a GELU feed-forward network of width 512. Padded positions (for batched variable-length inputs) are masked.
4. **Output head.** The final [CLS] vector passes through LayerNorm and a linear layer (128 → 5); a sigmoid per class gives $\hat{y} \in [0, 1]^5$. Training uses the logits directly.

**Parameters.** Offbeat has **939,461** trainable parameters. BatchNorm running statistics are buffers, not parameters.

| Component | Where the parameters come from | Parameters |
|---|---|---:|
| CNN front end | 3 convolutions (weights + biases) and BatchNorm scale/shift | 129,216 |
| Token sequence | [CLS] vector (128) and 126 positional vectors (126 × 128) | 16,256 |
| Transformer encoder | 4 layers × (attention projections 66,048 + feed-forward 131,712 + 2 LayerNorms 512) | 793,088 |
| Output head | LayerNorm (256) and linear layer 128 → 5 (645) | 901 |
| **Total** | | **939,461** |

The neural baselines reuse the same front end (129,216 parameters) and replace steps 2–4:

| Baseline | Sequence model and head | Parameters |
|---|---|---:|
| CNN + pooling | Mean over tokens, then linear 128 → 5 (645) | 129,861 |
| CNN + BiLSTM | 2-layer bidirectional LSTM, 128 units per direction (659,456), final forward and backward states, then linear 256 → 5 (1,285) | 789,957 |

**Selected hyperparameters** (chosen on the validation fold, see [Training](#training)): learning rate 3 × 10⁻³, dropout 0, 4 layers, width 128.

### Examples from the test set

Two actual test recordings scored by the first training seed of Offbeat, chosen deterministically as the smallest ECG ID with a fully correct label set and the smallest with at least one wrong label. Scores are sigmoid outputs; a label is predicted when its score reaches its validation-selected threshold.

<!-- results:examples -->
| Outcome (ECG ID) | Reference | Predicted | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|---|
| Success (9) | NORM | NORM | 0.956 | 0.065 | 0.018 | 0.196 | 0.004 |
| Failure (38) | NORM | NORM, CD | 0.688 | 0.011 | 0.021 | 0.667 | 0.001 |
<!-- /results:examples -->

## Data

**Source.** [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) (Wagner et al., 2020) contains 21,799 ten-second 12-lead recordings from 18,869 patients, recorded with Schiller AG devices between 1989 and 1996 and released under CC BY 4.0. We use the 100 Hz waveforms in millivolts. The data itself is not included in this repository.

**Labels.** Every SCP-ECG statement marked diagnostic in `scp_statements.csv` is mapped to its superclass, regardless of its likelihood value (as in Strodthoff et al., 2021), giving a five-dimensional multi-hot target. Records without any diagnostic superclass (411) are excluded, leaving 21,388.

**Split.** We use the dataset's recommended patient-disjoint `strat_fold` column: folds 1–8 for training, fold 9 for validation and fold 10 for testing. No patient appears in more than one split. All validation and test labels were checked by a cardiologist (about 68% of training labels were).

<!-- results:cohort -->
| Split | ECGs | Patients | NORM | MI | STTC | CD | HYP | Multi-label |
|---|---|---|---|---|---|---|---|---|
| Train | 17,084 | 14,823 | 7,596 | 4,379 | 4,186 | 3,907 | 2,119 | 4,127 |
| Validation | 2,146 | 1,917 | 955 | 540 | 528 | 495 | 268 | 509 |
| Test | 2,158 | 1,877 | 963 | 550 | 521 | 496 | 262 | 508 |
<!-- /results:cohort -->

**Summary statistics.** About 24% of records carry two or more superclasses, most often MI with CD (1,794 records). Diseased records are older than normal ones, and the sex balance differs by class, so test results are also reported by age, sex and signal quality. About 23% of records carry a noise or electrode flag. Ages above 89 are stored as 300 in PTB-XL and are excluded from age statistics (they count as 70+ in subgroup results).

<!-- results:eda -->
| Statistic | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|
| Records | 9,514 | 5,469 | 5,235 | 4,898 | 2,649 |
| Only this class | 95% | 46% | 46% | 35% | 20% |
| Median age (years) | 54 | 67 | 67 | 67 | 67 |
| Male | 46% | 62% | 49% | 61% | 57% |
| Noise flag | 21% | 26% | 24% | 23% | 20% |
<!-- /results:eda -->

![Class counts and co-occurrence](figures/eda_classes.png)

![Example single-label training records, leads II and V2](figures/eda_examples.png)

**Transformations.**

- *Normalization:* each lead is standardized with one mean and standard deviation computed over all training samples (training fold only); validation and test use the same statistics.
- *Augmentation (training only):*
  - random crop of 2.5–10 s (length drawn uniformly in 0.1 s steps, shared within a batch; start drawn per record);
  - amplitude scaling by a factor from U(0.9, 1.1) per record;
  - Gaussian noise with a per-record standard deviation drawn from U(0, 0.05 mV);
  - baseline wander: a sinusoid of 0.1–0.5 Hz with amplitude drawn from U(0, 0.3 mV) and a random phase per lead.

  Noise and wander magnitudes are specified in millivolts and converted to each lead's standardized units.
- *Evaluation* uses complete 10 s recordings; the input-length experiment uses central 2.5 s and 5 s crops.

## Training

**Objective.** Weighted binary cross-entropy on the five logits, with each positive term weighted by the ratio of negative to positive training records for that class (1.25, 2.90, 3.08, 3.37 and 7.06 for NORM, MI, STTC, CD and HYP).

**Optimization.** AdamW (weight decay 0.01), batch size 64, one epoch of linear learning-rate warm-up followed by cosine decay over 50 epochs, at most 50 epochs, and early stopping after 5 epochs without improvement in validation macro-AUROC. The checkpoint with the best validation macro-AUROC is kept.

**Hyperparameter tuning.** All choices use the validation fold only; the test fold is never used for selection.

- *Offbeat:* random search over 12 of the 36 configurations of learning rate {3 × 10⁻⁴, 10⁻³, 3 × 10⁻³} × layers {2, 4} × width {64, 128} × dropout {0, 0.1, 0.3}. The search always includes the proposal's default configuration (10⁻³, 4, 128, 0.1); the other 11 are drawn with a fixed seed.
- *Neural baselines:* the same three learning rates, width 128.
- *Logistic regression:* the regularization strength C ∈ {0.01, 0.1, 1, 10}.

<!-- results:search -->
| Learning rate | Layers | Width | Dropout | Parameters | Best epoch | Validation AUROC |
|---|---|---|---|---|---|---|
| 0.003 | 4 | 128 | 0 | 939,461 | 41 | 0.9348 * |
| 0.003 | 4 | 64 | 0 | 242,405 | 29 | 0.9331 |
| 0.003 | 2 | 64 | 0.3 | 142,437 | 26 | 0.9330 |
| 0.0003 | 2 | 128 | 0.1 | 542,917 | 19 | 0.9324 |
| 0.001 | 4 | 128 | 0 | 939,461 | 24 | 0.9317 |
| 0.001 | 4 | 128 | 0.1 | 939,461 | 29 | 0.9314 |
| 0.001 | 4 | 64 | 0 | 242,405 | 24 | 0.9305 |
| 0.0003 | 2 | 128 | 0.3 | 542,917 | 12 | 0.9290 |
| 0.0003 | 4 | 128 | 0.3 | 939,461 | 16 | 0.9286 |
| 0.001 | 2 | 64 | 0.3 | 142,437 | 14 | 0.9283 |
| 0.0003 | 4 | 64 | 0.3 | 242,405 | 20 | 0.9278 |
| 0.001 | 2 | 128 | 0.3 | 542,917 | 9 | 0.9266 |
<!-- /results:search -->

<!-- results:baselines -->
| Model | Learning rate | Parameters | Best epoch | Validation AUROC |
|---|---|---|---|---|
| CNN + pooling | 0.0003 | 129,861 | 38 | 0.9294 |
| CNN + pooling | 0.001 | 129,861 | 28 | 0.9320 * |
| CNN + pooling | 0.003 | 129,861 | 18 | 0.9310 |
| CNN + BiLSTM | 0.0003 | 789,957 | 32 | 0.9332 * |
| CNN + BiLSTM | 0.001 | 789,957 | 31 | 0.9327 |
| CNN + BiLSTM | 0.003 | 789,957 | 31 | 0.9303 |
<!-- /results:baselines -->

**Final models.** Each selected neural configuration is trained with three seeds (413, 414, 415). The training curves of the final Offbeat model are shown below; panel (b) compares validation curves of all neural models.

![Training curves](figures/training.png)

## Results

**Metrics.**

- *Macro-AUROC* (primary): the unweighted mean of the five one-vs-rest AUROCs, so rare classes count as much as common ones. AUROC is the probability that a random positive record is scored above a random negative one.
- *Macro average precision (AP):* summarizes each class's precision–recall curve.
- *Thresholded metrics:* F1, sensitivity and specificity use a per-class threshold that maximizes F1 on the validation fold and is then fixed for the test fold.
- *Exact match:* the fraction of recordings whose entire five-label set is correct.
- *Aggregation:* neural results are the mean ± standard deviation over the three training seeds.
- *Uncertainty:* a paired patient bootstrap (1,000 resamples of test patients, all of a patient's records together) gives 95% intervals for seed-averaged macro-AUROC differences.

### Test results

<!-- results:main -->
| Model | Parameters | Macro-AUROC | Macro-AP | Macro-F1 | Exact match |
|---|---|---|---|---|---|
| Prevalence | -- | 0.500 | 0.259 | 0.401 | 0.000 |
| Logistic regression | -- | 0.787 | 0.586 | 0.570 | 0.325 |
| CNN + pooling | 129,861 | 0.925 ± 0.004 | 0.814 ± 0.009 | 0.747 ± 0.006 | 0.594 ± 0.011 |
| CNN + BiLSTM | 789,957 | 0.923 ± 0.005 | 0.813 ± 0.008 | 0.740 ± 0.007 | 0.600 ± 0.011 |
| Offbeat | 939,461 | 0.926 ± 0.004 | 0.819 ± 0.006 | 0.747 ± 0.004 | 0.609 ± 0.005 |
<!-- /results:main -->

<!-- results:bootstrap -->
| Comparison | Difference | 95% interval | Share of draws > 0 |
|---|---|---|---|
| Offbeat − CNN + mean pooling | +0.0013 | [-0.0012, +0.0038] | 0.859 |
| Offbeat − CNN + BiLSTM | +0.0026 | [+0.0004, +0.0050] | 0.988 |
<!-- /results:bootstrap -->

### Offbeat by class

<!-- results:per_class -->
| Class | Positives | AUROC | AP | F1 | Sensitivity | Specificity | Threshold |
|---|---|---|---|---|---|---|---|
| NORM | 963 | 0.945 ± 0.003 | 0.927 ± 0.003 | 0.859 ± 0.006 | 0.922 ± 0.007 | 0.820 ± 0.018 | 0.55 |
| MI | 550 | 0.929 ± 0.007 | 0.836 ± 0.016 | 0.737 ± 0.012 | 0.732 ± 0.025 | 0.913 ± 0.008 | 0.61 |
| STTC | 521 | 0.933 ± 0.001 | 0.819 ± 0.006 | 0.771 ± 0.003 | 0.806 ± 0.026 | 0.909 ± 0.016 | 0.63 |
| CD | 496 | 0.918 ± 0.008 | 0.845 ± 0.013 | 0.762 ± 0.023 | 0.748 ± 0.020 | 0.936 ± 0.008 | 0.65 |
| HYP | 262 | 0.905 ± 0.002 | 0.666 ± 0.009 | 0.604 ± 0.018 | 0.627 ± 0.056 | 0.937 ± 0.025 | 0.74 |
<!-- /results:per_class -->

### Input length

Central crops scored with the same weights and the thresholds fitted on full-length validation records.

<!-- results:lengths -->
| Model | 2.5 s | 5 s | 10 s |
|---|---|---|---|
| CNN + pooling | 0.918 ± 0.005 | 0.923 ± 0.004 | 0.925 ± 0.004 |
| CNN + BiLSTM | 0.921 ± 0.004 | 0.923 ± 0.005 | 0.923 ± 0.005 |
| Offbeat | 0.921 ± 0.003 | 0.924 ± 0.005 | 0.926 ± 0.004 |
<!-- /results:lengths -->

### Subgroups

Macro-AUROC by recorded sex, age band and signal-quality flag. The under-18 group contains only 13 test recordings, so its estimates are unstable.

<!-- results:groups -->
| Group | ECGs | CNN + pooling | CNN + BiLSTM | Offbeat | Offbeat HYP |
|---|---|---|---|---|---|
| Male | 1110 | 0.934 ± 0.003 | 0.932 ± 0.004 | 0.935 ± 0.003 | 0.907 ± 0.002 |
| Female | 1048 | 0.915 ± 0.005 | 0.914 ± 0.006 | 0.917 ± 0.004 | 0.904 ± 0.004 |
| Under 18 | 13 | 0.809 ± 0.028 | 0.781 ± 0.002 | 0.860 ± 0.010 | 1.000 ± 0.000 |
| 18--49 | 508 | 0.933 ± 0.003 | 0.929 ± 0.004 | 0.929 ± 0.001 | 0.925 ± 0.005 |
| 50--69 | 875 | 0.919 ± 0.003 | 0.916 ± 0.005 | 0.920 ± 0.005 | 0.915 ± 0.002 |
| 70+ | 762 | 0.907 ± 0.006 | 0.907 ± 0.005 | 0.908 ± 0.005 | 0.876 ± 0.004 |
| Noise flag | 513 | 0.916 ± 0.004 | 0.914 ± 0.007 | 0.916 ± 0.003 | 0.889 ± 0.007 |
| No noise flag | 1645 | 0.928 ± 0.003 | 0.927 ± 0.004 | 0.929 ± 0.004 | 0.910 ± 0.002 |
<!-- /results:groups -->

### Augmentation ablation and training-set size

Single-seed experiments with the selected Offbeat configuration. Training-set subsets keep whole patients and the class balance (label-stratified by patient) and use a fixed subset seed.

<!-- results:ablation -->
| Training augmentation | Validation AUROC | Test AUROC | Change vs. all |
|---|---|---|---|
| All augmentations | 0.9348 | 0.9272 | +0.0000 |
| No augmentation | 0.9205 | 0.9137 | -0.0135 |
| Without crop | 0.9237 | 0.9177 | -0.0095 |
| Without scaling | 0.9369 | 0.9290 | +0.0018 |
| Without noise | 0.9345 | 0.9291 | +0.0019 |
| Without wander | 0.9328 | 0.9276 | +0.0004 |
<!-- /results:ablation -->

<!-- results:fraction -->
| Model | 10% | 25% | 50% | 100% |
|---|---|---|---|---|
| Offbeat | 0.8787 | 0.8844 | 0.9182 | 0.9272 |
| CNN + pooling | 0.8932 | 0.9100 | 0.9183 | 0.9277 |
<!-- /results:fraction -->

![Training-set size and augmentation ablation](figures/experiments.png)

### Attention

Attention rollout from the [CLS] token for one test record per class: the single-label record with the highest score for its class (first training seed). Titles list the reference and the thresholded prediction.

![CLS attention over leads II and V2](figures/attention.png)

### Interpretation

**The model performs reasonably for this task.** Offbeat reaches 0.926 ± 0.004 test macro-AUROC, close to the roughly 0.93 reported for the strongest models on the same PTB-XL superclass task and folds (Strodthoff et al., 2021), and 0.14 above logistic regression on summary statistics, which shows that waveform shape rather than overall amplitude and frequency content carries the diagnosis. Errors concentrate where the labels are hardest: hypertrophy is the rarest class, co-occurs with other classes in 80% of its records, and relies on voltage criteria that vary with age, sex and body habitus (AUROC 0.905, AP 0.666). Exact match near 0.6 reflects that one wrong label out of five counts as a failure; in the failure example above, the extra CD label came from a score (0.667) just above its threshold (0.658) for a recording whose report notes a QRS axis that was difficult to determine.

**Self-attention adds little over the convolutional front end at this data scale.** The three neural models share the same front end and finish within 0.003 macro-AUROC; Offbeat's advantage over the pooled CNN (+0.0013, 95% patient-bootstrap interval −0.0012 to +0.0038) is within test-sample uncertainty and smaller than the spread between training seeds. Superclass labels depend mostly on local morphology (QRS width, Q waves, ST deviation, voltage), which the 0.31 s receptive field captures and averaging over 10+ repeated beats summarizes well. The training-set-size experiment supports this: with 10–25% of the training patients the pooled CNN is clearly better (0.893 vs. 0.879 at 10%), and Offbeat only catches up at 50%, consistent with Transformers needing more data.

**Other observations.** Random cropping is the only augmentation with a measurable effect (removing it costs 0.009 test macro-AUROC and makes training overfit by epoch 14); scaling, noise and baseline wander have effects within seed variation. Performance degrades gracefully on 2.5 s inputs (0.921). Macro-AUROC is lower for older patients, records labelled female and noise-flagged recordings; case mix differs between these groups, so these gaps are descriptive. Attention rollout is sparse and several of the most-weighted tokens fall on or just after QRS complexes, but the weights vary from beat to beat, so the maps indicate where the model looks rather than explain its decisions.

## Reproduce

Requires Python 3.12. The pinned package versions in `requirements.txt` were used for all reported results on an Apple-Silicon Mac (MPS backend); CUDA and CPU also work.

```bash
# 1. Data (about 1.8 GB); extract only what is needed.
mkdir -p data
curl -fL https://physionet.org/content/ptb-xl/get-zip/1.0.3/ -o data/ptb-xl-1.0.3.zip
unzip -q data/ptb-xl-1.0.3.zip '*/records100/*' '*/ptbxl_database.csv' '*/scp_statements.csv' -d data
ROOT=data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3

# 2. Environment.
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

# 3. Preprocess (labels, split, normalization) and check the code.
python -m offbeat.data --root $ROOT
python -m unittest discover tests

# 4. Experiments: tuning, final seeds, ablations, training-set size, attention.
python -m offbeat.experiments search baselines select
python -m offbeat.experiments final ablation fraction attention

# 5. Tables, figures and exploratory statistics.
python -m offbeat.aggregate --readme README.md
python -m offbeat.figures
python -m offbeat.explore --root $ROOT

# 6. Report: tables come from report/generated.tex and figures from figures/.
cd report && tectonic final_report.tex
```

Every stage is resumable: rerunning a command skips finished runs. After steps 1–3, `python -m offbeat.experiments all --quick --root /tmp/offbeat-check` runs the whole pipeline in a few minutes (one epoch on 2% of the training patients) to check an installation. Single runs can also be launched directly, for example `python -m offbeat.train --run runs/example --model transformer --lr 0.003 --dropout 0` and `python -m offbeat.evaluate --checkpoint runs/example/best.pt --output runs/example/test.json`.

`offbeat.aggregate` reads the experiment outputs in `runs/`, so run it only after step 4. On a fresh clone without `runs/` it would replace the saved results with partial tables. The submitted PDF was built with Tectonic. The source follows the NeurIPS template, which targets pdflatex with BibTeX, so it can also be built that way from `report/`. On Overleaf, upload `report/` and place the three figures it uses (`training.png`, `experiments.png` and `attention_compact.png`) in a `figures/` folder next to `final_report.tex`.

## Repository layout

| Path | Contents |
|---|---|
| `offbeat/data.py` | Label mapping, split checks, signal loading, training-only normalization |
| `offbeat/models.py` | Offbeat and the two neural baselines (shared CNN front end) |
| `offbeat/train.py` | Augmentation, weighted loss, AdamW schedule, early stopping |
| `offbeat/evaluate.py` | Validation thresholds, test metrics, subgroups, bootstrap, prevalence and logistic baselines |
| `offbeat/experiments.py` | Resumable study runner (search, baselines, selection, seeds, ablation, training size, attention) |
| `offbeat/aggregate.py` | Results JSON, Markdown and LaTeX tables, README tables |
| `offbeat/figures.py`, `offbeat/explore.py`, `offbeat/attention.py` | Figures, exploratory statistics, attention extraction |
| `tests/` | Unit and end-to-end tests |
| `results/` | `benchmark.json` (all reported numbers), `summary.md`, `eda.json` |
| `figures/` | Figures used here and in the report |
| `report/` | Course report (`final_report.tex`, `final_report.pdf`), its bibliography and style file, `generated.tex` (tables and number macros written by `offbeat.aggregate`), `fig_label_stats.pdf`, and the project proposal (`proposal.pdf`) |

The dataset (`data/`, step 1 above) and the training runs, checkpoints and logs (`runs/`, step 4) are not part of the repository.

## Ethics and limitations

Offbeat is a research classifier for historical ECG annotations. Using it for automated triage could delay review of an ECG with a missed finding or produce unnecessary follow-up from a false alert. The dataset has limited pediatric representation and originates from one historical device family. Recorded age and sex comparisons describe performance within the test set and can be unstable when a subgroup has few positive cases. The scores are optimized for weighted classification and have no established calibration for clinical risk. External validation requires harmonized labels and an independent dataset.

## Authors

Alexander Voidoc, Sahaj Malavia, Lav Ramnani and Esha Pakalapati (University of Toronto Mississauga). The work was divided by pipeline stage, as planned in the [proposal](report/proposal.pdf):

| Member | UofT email | Stage | Responsibilities |
|---|---|---|---|
| Sahaj Malavia | sahaj.malavia@mail.utoronto.ca | Data | Label mapping, split checks, normalization, data loading, exploratory analysis and figures, logistic-regression features, final rerun |
| Alexander Voidoc | alex.voidoc@mail.utoronto.ca | Evaluation | Repository, metrics, run logging, prevalence, logistic-regression and CNN-pooling baselines, three-seed results, error analysis by class, age, sex and noise |
| Lav Ramnani | lav.ramnani@mail.utoronto.ca | Model | CNN-Transformer and CNN-BiLSTM, training loop, hyperparameter tuning, training curves, input-length experiment |
| Esha Pakalapati | esha.pakalapati@mail.utoronto.ca | Experiments | Augmentation, ablations, attention maps, ethics and justification write-up, README |

Each member also wrote the report sections for their stage.

## References

- Wagner et al., *PTB-XL, a large publicly available electrocardiography dataset*, Scientific Data, 2020. [Paper](https://doi.org/10.1038/s41597-020-0495-6)
- Strodthoff et al., *Deep learning for ECG analysis: Benchmarks and insights from PTB-XL*, IEEE JBHI, 2021. [Paper](https://doi.org/10.1109/JBHI.2020.3022989)
- Natarajan et al., *A wide and deep Transformer neural network for 12-lead ECG classification*, Computing in Cardiology, 2020. [Paper](https://doi.org/10.22489/CinC.2020.107)
- Vaswani et al., *Attention is all you need*, NeurIPS, 2017. [Paper](https://arxiv.org/abs/1706.03762)
- Loshchilov and Hutter, *Decoupled weight decay regularization*, ICLR, 2019. [Paper](https://arxiv.org/abs/1711.05101)
- Abnar and Zuidema, *Quantifying attention flow in transformers*, ACL, 2020 (attention rollout). [Paper](https://doi.org/10.18653/v1/2020.acl-main.385)
