# CORDIS H2020 project classification

Final project for Data Processing, MSc in Telecommunication Engineering, Universidad Carlos III de Madrid.

Can the abstract of a Horizon 2020 research project predict its EuroSciVoc category? We compare sparse word counts, averaged word vectors and Transformer embeddings on the same projects. TF-IDF with logistic regression gave the best macro-F1 among the basic models; fine-tuned DistilBERT had the highest accuracy. The choice depends on whether each category or each project gets equal weight.

> Results below come from the completed English Colab rerun on 11 December 2026. The downloadable tables and plots in this repository contain the rerun results. The analysis below uses these results only.

## Contents

[Data and labels](#dataset-and-target) · [Experimental design](#experimental-design) · [Training details](#training-details) · [Level 2 results](#results-39-classes) · [Metadata extension](#metadata-extension) · [Level 1 results](#results-six-top-level-fields) · [Reproduction](#reproduction)

## Dataset and target

`projects.xlsx` contains 35,378 projects. `SciVocCodes.xlsx` maps EuroSciVoc codes to their hierarchy. We read the codes in their original order and label each abstract with the level-2 ancestor of the first code that reaches level 2. We keep its level-1 ancestor for the six-class experiment. Of the 35,378 projects, 3,326 have no code and 70 have codes but none reaching level 2. We retain **31,982 projects (90.40%) across 39 level-2 categories**. The brief's 90.31% is a check, not a filtering target; the source of the gap is unresolved.

Classes are highly imbalanced: the largest has 3,464 projects and the smallest has nine. Forty labelled projects share an abstract with another project (19 distinct repeated texts). We group identical abstracts in the same partition to keep the model from seeing test text during training.

![Distribution of projects by EuroSciVoc level-2 class](figures/eda_label2_distribution.png)

![Distribution across the six level-1 fields](figures/eda_label1_distribution.png)

## Experimental design

| Partition | Projects | Purpose |
|---|---:|---|
| Train | 22,385 | Fit vocabularies, feature transforms and model weights |
| Validation | 4,799 | Choose hyperparameters and checkpoints by macro-F1 |
| Test | 4,798 | Score fixed models and estimate uncertainty |

The split is stratified by level-2 class with seed 42. All 39 classes appear in every partition. Learned models are scored on test only in notebook 07, after selection. The fixed majority-class rule is also checked earlier; it does not tune or train on test. Macro-F1 averages the F1 of all classes equally, including classes with zero F1. Accuracy reports the share of correctly classified projects and is more sensitive to frequent classes.

| Representation or experiment | What it tests |
|---|---|
| TF-IDF + logistic regression | Whether sparse, topic-specific terms separate classes. The vocabulary and IDF weights are fitted on train only, with 16,971 features. |
| Averaged Word2Vec + logistic regression or PyTorch MLP | Whether 200-dimensional vectors learned from training abstracts retain the signal. Averaging removes word order. The MLP compares eight configurations and uses early stopping on validation macro-F1. |
| Frozen DistilBERT + logistic regression | Whether pretrained contextual features transfer without updating the encoder. We pool token vectors with the attention mask, excluding padding. |
| Fine-tuned DistilBERT | Whether updating the encoder for the 39-way task improves on frozen features. The run uses three epochs and chooses its checkpoint on validation. |
| Project metadata | Whether metadata alone predicts the category or adds measurable value alongside TF-IDF. The text-only control reuses the model from notebook 03. |

## Training details

### Preprocessing and representations

The EDA finds 57 coordinating countries and a median of 276 words per labelled abstract. The 39 level-2 classes range from nine to 3,464 projects; the most frequent class alone accounts for about 10.8%. For the sparse and Word2Vec models, spaCy processes each abstract independently: lowercase lemmas, letters only, no stop words or one- and two-letter tokens. The fitted TF-IDF vocabulary uses unigrams, sublinear term frequency, `min_df=5` and `max_df=0.5`. Its 22,385 × 16,971 training matrix is 0.632% non-zero. DistilBERT reads the original abstracts; 28 exceeded the 512-token limit (0.09%). Masked mean pooling for frozen DistilBERT yields one 768-dimensional vector per project.

![Abstract lengths and their spread](figures/eda_summary_length.png)

<details>
<summary>More exploratory figures: year, country and frequent terms</summary>

![Number of labelled projects by start year](figures/eda_projects_per_year.png)

![Fifteen most common coordinating countries](figures/eda_projects_per_country.png)

![Most frequent terms in the abstract corpus](figures/eda_top_terms.png)

![Word cloud of common terms in the abstract corpus](figures/eda_wordcloud.png)

</details>


### Training grids and checkpoints

- **Logistic regression:** compare `C` in {0.1, 1, 10, 100} with and without balanced class weights. TF-IDF selects `C=1` with balanced weights; the averaged Word2Vec and frozen DistilBERT models select `C=0.1` without class weights. The latter lies at the edge of the grid, so it is not evidence that a smaller value would fail.
- **Word2Vec:** fit five skip-gram epochs on training lemmas, with 200 dimensions, context window five, minimum count five, one worker and a fixed seed and hash. The vocabulary has 22,846 words. Out-of-vocabulary rates are 2.57%, 3.62% and 3.53% for train, validation and test; unknown words are ignored and an abstract with no known token receives the zero vector.
- **Word2Vec MLP:** compare 256/512 hidden units, dropout 0.2/0.5, and weighted/unweighted cross-entropy. Use Adam and early stopping by validation macro-F1. The selected run uses 256 units, dropout 0.2, no class weights, and epoch 21.
- **Fine-tuning:** update DistilBERT and a new 39-way head with AdamW (`2e-5`, weight decay `0.01`), linear warm-up for 10% of the steps, batch size 16 and mixed precision on a Colab T4. Validation macro-F1 across the three epochs was 0.2802, 0.3402 and 0.3645; epoch 3 supplied the saved predictions.

![TF-IDF validation curve across regularization strengths](figures/03_tfidf_logreg_validation_curve.png)

<details>
<summary>More validation curves: averaged Word2Vec and frozen DistilBERT</summary>

![Logistic regression validation curves for averaged Word2Vec](figures/04_validation_curve.png)

![Logistic regression validation curves for frozen DistilBERT](figures/08_bert_logreg_validation_curve.png)

</details>

![MLP learning curves for the best Word2Vec configuration](figures/05_learning_curves.png)
![Fine-tuning loss and validation macro-F1 by epoch](figures/09_finetuning_learning_curves.png)

## Results: 39 classes

| Model | Validation macro-F1 | Test macro-F1 | Test accuracy |
|---|---:|---:|---:|
| Majority baseline | 0.005 | 0.005 | 0.108 |
| TF-IDF + logistic regression | 0.397 | 0.372 | 0.476 |
| Word2Vec + logistic regression | 0.328 | 0.290 | 0.451 |
| Word2Vec + MLP | 0.345 | 0.291 | 0.456 |
| Frozen DistilBERT + logistic regression | 0.309 | 0.292 | 0.440 |
| Fine-tuned DistilBERT | 0.364 | 0.352 | 0.567 |
| Metadata only + logistic regression | 0.026 | 0.026 | 0.146 |
| Text + metadata + logistic regression | 0.411 | 0.374 | 0.496 |

![Model macro-F1 and marginal 95% intervals on the held-out test split](figures/07v5_model_comparison_test_revisada.png)

### Which differences are supported?

The paired bootstrap resamples projects with replacement 1,000 times, using the same project indices for both models within each replicate. We interpret the 95% interval of the **difference**, not the overlap of individual-model intervals.

| Test macro-F1 comparison (A minus B) | Difference | Paired 95% interval |
|---|---:|---:|
| TF-IDF minus Word2Vec + logistic regression | +0.0813 | [+0.0615, +0.1024] |
| TF-IDF minus Word2Vec + MLP | +0.0803 | [+0.0587, +0.1007] |
| TF-IDF minus frozen DistilBERT | +0.0799 | [+0.0581, +0.1016] |
| TF-IDF minus fine-tuned DistilBERT | +0.0201 | [-0.0022, +0.0400] |
| Text + metadata minus TF-IDF | +0.0024 | [-0.0132, +0.0162] |

![Paired bootstrap differences and 95% intervals from the English rerun](figures/paired_macro_f1_differences.png)

TF-IDF has the highest test macro-F1 point estimate among the basic models, while fine-tuned DistilBERT has the highest test accuracy. The paired macro-F1 interval for TF-IDF minus fine-tuned DistilBERT includes zero, so it establishes neither a difference nor equivalence.

### What counts as an error?

The best basic model (TF-IDF) made 2,512 test errors. Of these, 34.6% stayed within the correct level-1 field and 50.3% predicted a different level-2 category already assigned to that project. Those groups overlap, so their shares should not be added. The second result shows where the single-label choice can penalize a prediction for a plausible alternative. The class-by-class table also includes classes with only one to five test examples; their F1 is sensitive to a single prediction.

![Shares of TF-IDF test errors by error pattern](figures/error_patterns.png)

![Per-class held-out F1 for the selected basic model](figures/07v5_per_class_f1_best_basic_revisada.png)

![Row-normalized confusion matrix for TF-IDF on the held-out split, grouped by parent field](figures/07v5_confusion_matrix_best_basic.png)

## Metadata extension

Can administrative information improve classification beyond the abstract? The five predictors are total cost, EU contribution, duration, coordinator country and number of participating countries. Zero total cost is treated as missing (431 cases); 11 projects have a missing date. We log-transform financial amounts, use train-only median imputation with missingness indicators, scale numeric features and one-hot encode coordinator country. Categories with fewer than 10 training projects are pooled. IDs, label codes, funding calls and topics are not included.

Compare (1) metadata only, (2) the exact TF-IDF model reused from notebook 03, and (3) TF-IDF concatenated with weighted metadata. Notebook 10 checks that the text control reproduces 0.3965246 on validation before comparing models. It chooses the combined model from 24 configurations; the winner uses metadata weight 0.3, `C=10` and balanced class weights. Validation macro-F1 was 0.4111 versus 0.3965 for text alone, but on test the gain was only +0.0024, with paired interval [-0.0132, +0.0162]. That is not clear evidence for an improvement on the held-out projects.

![Metadata-only, text-only and combined validation scores](figures/10v2_extension_validation_summary.png)

<details>
<summary>Combined-model validation curves</summary>

![Combined text and metadata validation curves by regularization, feature weight and class weights](figures/10v2_text_metadata_validation_curve.png)

</details>


## Results: six top-level fields

The best level-2 basic model on validation belonged to the logistic regression family. The level-1 experiment retrained that family on the six broader classes and compared it with mapping the best level-2 model's predictions to their parent fields. This branch did not fine-tune a separate level-1 Transformer.

| Model | Test macro-F1 | Test accuracy |
|---|---:|---:|
| Majority baseline | 0.094 | 0.392 |
| TF-IDF + logistic regression | 0.612 | 0.657 |
| Word2Vec + logistic regression | 0.575 | 0.652 |
| Frozen DistilBERT + logistic regression | 0.572 | 0.646 |
| Parent field inferred from best level-2 model | 0.617 | 0.657 |

The direct TF-IDF model minus the inferred parent field scored -0.0047 (paired 95% interval [-0.0179, +0.0082]). This run does not distinguish the two approaches at level 1.

## Repository map

| Location | Contents |
|---|---|
| `notebooks/` | Numbered English Colab notebooks, with aggregate output from the completed run. Notebook 07 is the final test evaluation and runs last. |
| `src/` | Shared dataset, metadata and evaluation helpers, plus the results-plot script. |
| `results/` | Training grids, test scores, bootstrap summaries and per-class metrics. The metadata extension uses `10v2_*`. Per-project predictions are not distributed. |
| `figures/` | Exploratory plots, validation and learning curves, and held-out evaluation plots. |

## Reproduction

1. Put `projects.xlsx` and `SciVocCodes.xlsx` in a private data folder. Do not commit either file.
2. Set `DATA_DIR` in the Colab notebooks to that folder (the public copies use the example path `MyDrive/CORDIS_DATA`). Place `datos.py`, `datos_v2.py`, `datos_v3.py`, `evaluacion_v2.py` and `metadatos_v2.py` from `src/` in the same folder. Keep the intermediate file names and schemas unchanged.
3. Run in dependency order: **01 → 02 → 03 → 04 → 05 → 08 → 09 → 06 → 10 → 11 → 07**. The full embedding pass in 08 and fine-tuning in 09 need a GPU. Use a separate work folder when rerunning so prior results remain available.
4. Notebook 06 needs the trained basic models and `09_predicciones.csv`, which notebook 09 generates in the work folder. Run notebook 07 only after the prediction files from 06, 10 and 11 are present and pass the split, class and ID checks.

The rerun CSVs in `results/` include model grids, test metrics, paired differences and error counts. Hardware and library versions can change runtime and numerical results. The conclusions are limited to one grouped split and the configurations tested. This design does not isolate the effect of encoder size, training budget or label noise.

## Software and sources

- Inputs: CORDIS Horizon 2020 project abstracts and the EuroSciVoc vocabulary (European Commission). The source spreadsheets are not distributed with this repository.
- Tools: Python, spaCy (`en_core_web_sm`), gensim, scikit-learn, PyTorch and Hugging Face Transformers (`distilbert-base-uncased`). Observed Colab versions include spaCy 3.8.18, gensim 4.4.0, scikit-learn 1.6.1, PyTorch 2.14.1 and Transformers 5.24.1. A single fully pinned environment was not tested.
- Uncertainty: Bradley Efron and Robert J. Tibshirani, *An Introduction to the Bootstrap* (1993). The final notebook uses percentile intervals on paired resamples.



## Contribution statement

* Javier del Río Tarque (notebooks 01–04): data preparation and labelling, exploratory analysis, the train/validation/test split, and the TF-IDF and Word2Vec baselines.
* Samuel Sánchez García (notebooks 05, 08 and 09): the Word2Vec MLP, frozen DistilBERT embeddings, and DistilBERT fine-tuning.
* Marcos Casielles Suárez (notebooks 06, 07, 10 and 11): prediction generation, final test evaluation and paired bootstrap, the metadata extension, and the level-1 experiment.
