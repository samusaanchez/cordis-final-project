# CORDIS H2020 project classification

Final project of Data Processing (MSc Telecommunication Engineering, UC3M). Multi-class classification of the abstracts of 35,378 H2020 projects from CORDIS into their EuroSciVoc category, comparing TF-IDF, Word2Vec and Transformer representations.

> DRAFT. Sections marked TODO are to be completed by the team before the 11 Dec 2026 deadline (AI-use declaration, contribution statement).

## 1. Problem and dataset

- Input: `summary` (abstract) of each project in `projects.xlsx` (35,378 rows, 19 columns). `SciVocCodes.xlsx` maps each EuroSciVoc code to its path (1,013 rows, 1,010 usable codes).
- Target: first available valid EuroSciVoc code per project, mapped to its level-2 category (39 classes) and its level-1 category (6 classes).
- 3,326 projects have no code and 70 more have only invalid codes. We keep 31,982 of 35,378 projects (90.40 %); the assignment gives a control of about 90.31 %. We did not drop rows to match it.
- Strong class imbalance: the largest level-2 class is about 385 times the smallest. Majority-class baseline: accuracy 0.1083, macro-F1 0.0050 (level 2); accuracy 0.3916, macro-F1 0.0938 (level 1).
- 40 labelled projects share an abstract with another project (19 distinct texts). Duplicates are kept on the same side of the split.
- The labels were produced by automatic language processing and then validated, so some ambiguity is unavoidable (see the assignment, Section 3).
- Data is not in this repository. Code reads `projects.xlsx` and `SciVocCodes.xlsx` from a local folder (see `src/datos_v3.py`).

![Level-1 distribution](figures/eda_label1_distribution.png)
![Level-2 distribution](figures/eda_label2_distribution.png)
![Abstract length](figures/eda_summary_length.png)
![Top terms](figures/eda_top_terms.png)

## 2. Methodology

- **Split** (notebook 03): stratified 70/15/15 by level-2 class, seed 42: train 22,385, validation 4,799, test 4,798. No abstract appears in more than one part and no class is missing from any part. The test set is used once, in notebook 07.
- **Preprocessing** (03): spaCy `en_core_web_sm`, lemmas of content words, stop words removed. Contextual embeddings use raw text only.
- **TF-IDF** (03): `min_df=5`, `max_df=0.5`, sublinear tf, fitted on train only; 16,971 unigram features. Terms removed by `max_df`: project, develop, new. Logistic regression, grid over C and `class_weight`, selected by validation macro-F1.
- **Word2Vec** (04, 05): trained on the training corpus (gensim 4.4.0); document vector = mean of word vectors. Logistic regression (04) and a PyTorch MLP (05).
- **Frozen DistilBERT** (08): embeddings from raw text, pooled, then logistic regression.
- **Fine-tuned DistilBERT** (09): 3 epochs on a Colab T4.
- **Predictions and evaluation** (06, 07): final comparison on the test set with bootstrap 95 % confidence intervals and paired bootstrap differences in macro-F1.
- **Extension** (10): add project metadata to the text features (TF-IDF + metadata) and test whether it helps.
- **Level 1** (11): repeat the best configurations with the 6 first-level classes.
- Selection metric: macro-F1 on validation. Accuracy is reported as a secondary metric.

## 3. Results

### Validation (level 2, 39 classes)

| Model | Macro-F1 val | Notebook |
|---|---|---|
| Majority baseline | 0.005 | 03 |
| TF-IDF + LogReg (C=1, balanced) | 0.3965 | 03 |
| Word2Vec + LogReg (C=0.1) | 0.328 | 04 |
| Word2Vec + MLP | 0.345 | 05 |
| DistilBERT frozen + LogReg | 0.312 | 08 |
| DistilBERT fine-tuned (3 epochs) | 0.368 | 09 |
| Metadata only + LogReg | 0.026 | 10 |
| Text + metadata + LogReg | 0.411 | 10 |

![TF-IDF validation curve](figures/03_tfidf_logreg_validation_curve.png)
![Word2Vec validation curve](figures/04_validation_curve.png)
![MLP learning curves](figures/05_learning_curves.png)
![Frozen BERT validation curve](figures/08_bert_logreg_validation_curve.png)
![Fine-tuning learning curves](figures/09_finetuning_learning_curves.png)

### Test, evaluated once (level 2)

| Model | Accuracy | Macro-F1 | Macro-F1 95 % CI |
|---|---|---|---|
| TF-IDF + LogReg | 0.476 | 0.372 | 0.352 to 0.387 |
| Word2Vec + LogReg | 0.451 | 0.290 | 0.274 to 0.305 |
| Word2Vec + MLP | 0.456 | 0.291 | 0.274 to 0.307 |
| DistilBERT frozen + LogReg | 0.440 | 0.292 | 0.273 to 0.309 |
| DistilBERT fine-tuned | 0.565 | 0.348 | 0.332 to 0.362 |
| Text + metadata + LogReg | 0.496 | 0.374 | 0.354 to 0.391 |
| Metadata only + LogReg | 0.146 | 0.026 | 0.023 to 0.028 |
| Majority baseline | 0.108 | 0.005 | 0.005 to 0.005 |

Paired bootstrap on macro-F1 (A minus B): TF-IDF is ahead of Word2Vec (+0.081), Word2Vec + MLP (+0.080), frozen DistilBERT (+0.080) and fine-tuned DistilBERT (+0.024, CI 0.001 to 0.042); all intervals exclude zero. Text + metadata minus TF-IDF is +0.002 (CI -0.013 to 0.016), so the metadata gain is not significant.

![Model comparison on test](figures/07v5_model_comparison_test_revisada.png)
![Confusion matrix, best basic model](figures/07v5_confusion_matrix_best_basic.png)
![Per-class F1, best basic model](figures/07v5_per_class_f1_best_basic_revisada.png)
![Extension, validation summary](figures/10v2_extension_validation_summary.png)
![Text + metadata validation curve](figures/10v2_text_metadata_validation_curve.png)

### Level 1 (6 classes), test

| Model | Accuracy | Macro-F1 | Macro-F1 95 % CI |
|---|---|---|---|
| TF-IDF + LogReg | 0.657 | 0.612 | 0.594 to 0.629 |
| Word2Vec + LogReg | 0.652 | 0.575 | 0.553 to 0.596 |
| DistilBERT frozen + LogReg | 0.646 | 0.572 | 0.551 to 0.590 |
| Majority baseline | 0.392 | 0.094 | 0.092 to 0.096 |

Per-class results, bootstrap tables and raw outputs are in `results/`.

## 4. Discussion

- The simple TF-IDF model is the best basic model at both levels. With about 22,000 training abstracts and 39 classes, a sparse bag of words is hard to beat; averaging Word2Vec vectors loses information and frozen embeddings were not trained for this label set.
- Macro-F1 and accuracy disagree for the fine-tuned model: its accuracy (0.565) is the highest, but its macro-F1 (0.348) is lower than TF-IDF. It does better on large classes and worse on rare ones. Class weighting in TF-IDF helps macro-F1, which is why we select by it.
- Several classes have F1 near zero, mostly the rarest ones (author's reading, not tested per class).
- Part of the error is label ambiguity: most projects carry several categories and only the first valid one is the label.
- Metadata alone is nearly useless (0.026) and adds a non-significant +0.002 to text on test.

## 5. Conclusions and limitations

- Simple, well-tuned TF-IDF + logistic regression wins; more complex models did not pay off here.
- Limitations: single 70/15/15 split (no cross-validation); fine-tuning was run once on a T4 with a fixed number of epochs; no hyperparameter search for the MLP and fine-tuning beyond the reported runs; label noise from the automatic labelling; `requirements.txt` is a draft with only measured versions.

## 6. Reproduction

1. Place `projects.xlsx` and `SciVocCodes.xlsx` in a local data folder (not committed).
2. Run `notebooks/01` to `11` in order (they were run on Google Colab; Drive paths in the notebooks must be adapted). Shared code is in `src/`; `datos_v3.py`, `evaluacion_v2.py` and `metadatos_v2.py` are the current versions, the others are earlier versions kept for traceability.
3. `requirements.txt` lists the measured library versions.

## 7. Use of AI tools

TODO (to be written by the team).

## 8. Contribution statement

TODO (to be written by the team).
