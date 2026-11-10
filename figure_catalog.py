"""Catalogo delle figure prodotte da make_figures.py.

Perche' esiste: le figure da sole non si capiscono senza leggere il codice
(lo hanno fatto notare i tutor). Qui ogni figura ha numero, titolo, didascalia
in stile tesi, istruzioni di lettura con i range dei valori, la funzione che la
disegna e i CSV da cui legge. make_figures.py, a fine run, scrive FIGURES.md
nella cartella dei risultati con le sole figure davvero prodotte; lo stesso
file, con le immagini dell'ultima run, viene copiato in docs/figures/ da
publish_figures.py.

Le didascalie sono in inglese, come la tesi, e descrivono COSA mostra la figura,
non i risultati di una run: cosi' restano valide quando le immagini cambiano.
Ogni nuova figura in make_figures.py va aggiunta qui (tests/test_figure_catalog.py
fallisce altrimenti).
"""
import os

# Ordine = numerazione delle figure, nell'ordine in cui si raccontano i
# risultati: qualita' di base, risultati principali e scala, quantizzazione,
# griglia clinica, verbalized, costi, replica del paper.
SECTIONS = [
    ("quality", "Baseline answer quality"),
    ("scale", "Main results: UQ methods across model scale"),
    ("quant", "Effect of quantization"),
    ("clinical", "Clinical severity x answer format"),
    ("verbalized", "Verbalized confidence"),
    ("cost", "Computational cost"),
    ("replica", "Replication of Vashurin et al. (separate results folders)"),
]

PRR_RANGE = ("PRR ranges up to 1: 1 = as good as an oracle that rejects exactly the worst answers, "
             "0 = no better than rejecting answers at random, negative = worse than random.")

CATALOG = [
    # ---------------------------------------------------------------- qualita'
    {
        "file": "fig_tabella_accuracy.png",
        "section": "quality",
        "title": "Baseline answer quality per model and dataset",
        "caption": ("Average quality of the greedy answers of each model on each dataset, before any "
                    "uncertainty estimation. Each cell reports the value and the quality metric used: "
                    "accuracy for multiple-choice and math datasets, AlignScore for free-text answers."),
        "reading": ("Values range from 0 to 1. On four-option multiple-choice datasets (MMLU, "
                    "MedQAbstain) random guessing gives 0.25: a value below it points to answers that "
                    "could not be parsed, not to a lack of knowledge. AlignScore is continuous and strict "
                    "on long medical answers, so low values there mean that almost every answer counts "
                    "as wrong, and the PRR of those cells is noisier."),
        "function": "table_accuracy",
        "data": ["instance_level_stats.csv", "results_severity_grid_instance_stats.csv"],
    },
    {
        "file": "fig_accuracy.png",
        "section": "quality",
        "title": "Baseline answer quality, bar chart",
        "caption": ("The same values as the previous table, as bars grouped by dataset. The red dashed "
                    "segment marks the chance level on multiple-choice datasets."),
        "reading": ("x axis from 0 to 1, higher is better. Bars below the red segment indicate an answer "
                    "extraction problem (see the parse-failure rate in instance_level_stats.csv). The "
                    "chance level is not drawn for free-text datasets, where it is not defined."),
        "function": "fig_accuracy",
        "data": ["instance_level_stats.csv", "results_severity_grid_instance_stats.csv"],
    },
    {
        "file": "fig_tabella_prr_accuracy.png",
        "section": "quality",
        "title": "PRR next to the accuracy of each model-dataset cell",
        "caption": ("For every model-dataset cell: baseline quality, median PRR across UQ methods, the "
                    "method with the highest PRR with its 95% bootstrap confidence interval, and the "
                    "size of the minority class (correct or wrong answers, whichever is rarer)."),
        "reading": (PRR_RANGE + " With only a few dozen answers in the minority class the PRR is "
                    "noisy, as shown by a wide interval. The best method is the one with the highest "
                    "point estimate: it is not necessarily distinguishable from the others "
                    "(see the figure on ties)."),
        "function": "table_prr_vs_accuracy",
        "data": ["instance_level_stats.csv", "results_severity_grid_instance_stats.csv"],
    },
    {
        "file": "fig_accuracy_vs_prr.png",
        "section": "quality",
        "title": "Why the normalized PRR is used",
        "caption": ("Each point is a model-dataset cell, plotted at its accuracy (x) and at the median "
                    "value across UQ methods (y). Left: the raw area under the prediction-rejection "
                    "curve, the metric reported before 29 September 2026. Right: the normalized PRR of "
                    "Vashurin et al., (area - random area) / (oracle area - random area). The title of "
                    "each panel reports the correlation with accuracy."),
        "reading": ("On the left the points lie close to the diagonal (correlation near 1): the raw area "
                    "mostly measures the accuracy of the model, not the quality of the UQ method. On the "
                    "right this mechanical dependence disappears. " + PRR_RANGE),
        "function": "fig_accuracy_vs_prr",
        "data": ["instance_level_stats.csv", "results_severity_grid_instance_stats.csv"],
    },
    # ------------------------------------------------------- risultati e scala
    {
        "file": "fig_a_white_box.png",
        "section": "scale",
        "title": "Figure A: white-box UQ methods (counterpart of Fig. 2 in Vashurin et al.)",
        "caption": ("Mean PRR of each UQ method on selective question answering, averaged over CoQA, "
                    "TriviaQA, MMLU and GSM8k, one bar per model, with 95% confidence intervals. The "
                    "rows are those of Fig. 2 in Vashurin et al.: hatched bars are verbalized methods, "
                    "computed in a separate run with their own prompt; grey rows are methods of the "
                    "paper that are not computed here, with the reason given in excluded_methods.md."),
        "reading": (PRR_RANGE + " Rows are sorted by mean PRR, best at the top. Two methods whose "
                    "intervals overlap widely are not distinguishable. Hatched bars are not comparable "
                    "one to one with the others: asking for a confidence changes the answers (see the "
                    "figure on the cost of verbalized methods)."),
        "function": "fig_paper_figure",
        "data": ["results_paper_mapped.csv", "results_verbalized_*_mapped.csv", "excluded_methods.md"],
    },
    {
        "file": "fig_b_reflexive.png",
        "section": "scale",
        "title": "Figure B: black-box and reflexive UQ methods (counterpart of Fig. 3 in Vashurin et al.)",
        "caption": ("As Figure A, for the methods of Fig. 3 in Vashurin et al.: methods that use only "
                    "the generated text (sample diversity and consistency) and reflexive methods that "
                    "ask the model about its own answer. All models are run with full access here; "
                    "apart from the sequence probability used by Semantic Entropy, these methods rely "
                    "only on the generated text."),
        "reading": PRR_RANGE + " Same conventions as Figure A (hatched = verbalized, grey = not computed).",
        "function": "fig_paper_figure",
        "data": ["results_paper_mapped.csv", "results_verbalized_*_mapped.csv", "excluded_methods.md"],
    },
    {
        "file": "fig_rank_transfer.png",
        "section": "scale",
        "title": "Does the ranking of UQ methods transfer to smaller models?",
        "caption": ("Kendall's tau between the ranking of UQ methods (by PRR) of each small model and "
                    "the ranking of Mistral-7B-Instruct, which represents the scale of previous "
                    "benchmarks. One point per dataset, with a 95% bootstrap interval obtained by "
                    "resampling the questions, since both rankings are computed on the same questions."),
        "reading": ("tau ranges from -1 to 1: 1 = same ranking as the 7B model, 0 = unrelated ranking, "
                    "-1 = reversed ranking. Models are not connected by lines because they belong to "
                    "different families. A tau near 0 is expected by construction when the methods are "
                    "statistically indistinguishable at that scale (see the figure on ties)."),
        "function": "fig_rank_transfer",
        "data": ["rank_transfer_kendall_tau.csv"],
    },
    {
        "file": "fig_ties_vs_scale.png",
        "section": "scale",
        "title": "How many methods are indistinguishable from the best one",
        "caption": ("For each model, the number of UQ methods that cannot be statistically separated "
                    "from the best one, averaged over datasets. The best method is chosen inside each "
                    "bootstrap resample and a Bonferroni-corrected threshold is applied, in the style of "
                    "a model confidence set."),
        "reading": ("x axis: model parameters in billions (log scale). A high value means that, at that "
                    "scale, the benchmark cannot tell the methods apart and their ranking is mostly "
                    "noise. The label of each point reports the number of datasets and of methods that "
                    "could not be tested (constant scores)."),
        "function": "fig_ties_vs_scale",
        "data": ["per_instance_scores_paired_comparisons_summary.csv",
                 "results_severity_grid_paired_comparisons_summary.csv"],
    },
    {
        "file": "fig_prr_vs_scale_by_family.png",
        "section": "scale",
        "title": "Reliability of each family of UQ methods, model by model",
        "caption": ("Mean PRR of each family of UQ methods (information-based, sample diversity, "
                    "reflexive) for each model, ordered by number of parameters. Each method is first "
                    "averaged over the selective QA datasets; the point is the mean over the methods of the "
                    "family."),
        "reading": (PRR_RANGE + " Vertical bars show the standard deviation across the methods of the "
                    "family, not a confidence interval: a long bar means that the family contains both good "
                    "and poor methods. Gemma3 and MedGemma have the same size but are shown separately. "
                    "Points are not connected because the models belong to different families (LFM2, Gemma, "
                    "Mistral). This figure answers whether the level of reliability holds at smaller scale; "
                    "the rank-transfer figure answers whether the ordering holds."),
        "function": "fig_prr_vs_scale_by_family",
        "data": ["results_paper_mapped.csv"],
    },
    {
        "file": "fig_tabella_potenza.png",
        "section": "scale",
        "title": "Power analysis: questions needed to separate two of the best methods",
        "caption": ("For each model and dataset: number of questions used, standard deviation of the paired "
                    "difference in PRR between two of the best UQ methods (paired bootstrap, median over the "
                    "pairs of the five best methods that produce different rankings), and number of questions "
                    "needed to detect a difference of 0.03 or 0.05 in PRR with 80% power at the 5% level."),
        "reading": ("The standard deviation of a difference decreases as one over the square root of the number "
                    "of questions, so the needed number grows with the square of the ratio between that "
                    "deviation and the difference to detect. Green: the current number of questions is enough; "
                    "red: it is not. The estimate is for a single comparison: with a correction for multiple "
                    "comparisons more questions are needed. Cells needing only a few dozen questions are those "
                    "in which the best methods produce almost identical rankings."),
        "function": "table_power",
        "data": ["per_instance_scores.csv", "results_severity_grid_per_instance.csv", "power_analysis.csv"],
    },
    # ------------------------------------------------------------ quantizzazione
    {
        "file": "fig_quant_comparison.png",
        "section": "quant",
        "title": "Effect of 4-bit quantization on UQ methods",
        "caption": ("Mean PRR of each UQ method for the same model (LFM2-1.2B by default) in 4-bit NF4 "
                    "quantization and in bf16 half precision, averaged over the selective QA datasets, "
                    "with 95% confidence intervals. Both variants answer the same questions."),
        "reading": (PRR_RANGE + " Overlapping intervals do not mean that the two variants are equivalent: "
                    "since they answer the same questions, the appropriate comparison is the paired one of the "
                    "next figure."),
        "function": "fig_quant_comparison",
        "data": ["results_quant_comparison_mapped.csv"],
    },
    {
        "file": "fig_quant_paired.png",
        "section": "quant",
        "title": "Paired difference between bf16 and 4-bit quantization, per method and dataset",
        "caption": ("For each UQ method and dataset, the difference between the PRR obtained in bf16 and in "
                    "4-bit NF4 quantization by the same model on the same questions, with a paired bootstrap "
                    "interval at the Bonferroni-corrected level over the methods of the dataset. Panel titles "
                    "report the accuracy of the two variants."),
        "reading": ("x axis: PRR(bf16) - PRR(4-bit); positive values mean that the method works better in "
                    "bf16, negative values that it works better in 4-bit. Red points are differences whose "
                    "interval excludes zero; with about a hundred comparisons, one or two of them are expected "
                    "by chance alone. Because both variants answer the same questions, this paired comparison "
                    "is more sensitive than comparing the two intervals of the previous figure."),
        "function": "fig_quant_paired",
        "data": ["results_quant_comparison_per_instance.csv", "quant_paired_differences.csv"],
    },
    # --------------------------------------------------------- griglia clinica
    {
        "file": "fig_severity_grid.png",
        "section": "clinical",
        "title": "UQ methods on the clinical severity x answer format grid",
        "caption": ("PRR of each UQ method on the four clinical datasets, arranged as a 2x2 grid: rows "
                    "are the clinical severity of the questions (high: MedQAbstain-LT, MedicationQA; "
                    "low: MedQAbstain-Safe, MedQuAD), columns the answer format (multiple choice, free "
                    "text). Bars are grouped by model; the title of each panel reports the accuracy of "
                    "each model."),
        "reading": (PRR_RANGE + " The comparison that isolates severity is vertical, within a column: "
                    "same format and same correctness metric (x axes are shared within each column). "
                    "Columns are not comparable with each other, because binary accuracy and continuous "
                    "AlignScore are different metrics. The two strata contain different questions: see "
                    "the next figure for the comparison at equal difficulty."),
        "function": "fig_severity_grid",
        "data": ["results_severity_grid_mapped.csv"],
    },
    {
        "file": "fig_severity_matched.png",
        "section": "clinical",
        "title": "Clinical severity at equal question difficulty",
        "caption": ("Median PRR across UQ methods for the high- and low-severity stratum of each answer "
                    "format, on all questions (filled markers) and on subsets with the same distribution "
                    "of difficulty (hollow markers). The difficulty of a question is the number of other "
                    "models that answer it correctly; subsets are drawn 50 times and averaged."),
        "reading": (PRR_RANGE + " If the gap between the two strata remains at equal difficulty, it can "
                    "be attributed to severity; if it disappears, it was due to difficulty. Below each "
                    "model: accuracy of the two strata on all questions and at equal difficulty."),
        "function": "fig_severity_matched",
        "data": ["results_severity_grid_per_instance.csv"],
    },
    {
        "file": "fig_tabella_silent_failure.png",
        "section": "clinical",
        "title": "Errors among the most confident answers, per clinical dataset",
        "caption": ("For each UQ method, clinical dataset and model: fraction of wrong answers among the "
                    "10% of answers on which the method is most confident. The header reports, in "
                    "brackets, the overall error rate of the model on that dataset."),
        "reading": ("Values range from 0 to 1, lower is better. A method with no information gives on "
                    "average the overall error rate; a useful method gives less. Green: at most half of "
                    "the overall error rate. Red: not better than chance. '-': the method gives the same "
                    "score to every answer and cannot rank them. (The file name is historical: the old "
                    "silent failure rate was replaced by this measure.)"),
        "function": "table_silent_failure",
        "data": ["results_severity_grid_instance_stats.csv"],
    },
    {
        "file": "fig_medgemma_vs_gemma3.png",
        "section": "clinical",
        "title": "Does medical training improve uncertainty estimates? MedGemma versus Gemma3",
        "caption": ("For each UQ method and dataset, general and clinical, the difference between the PRR of "
                    "MedGemma-4B-it and that of Gemma3-4B-it, computed on the same questions, with a paired "
                    "bootstrap interval at the Bonferroni-corrected level over the methods of the dataset. The "
                    "two models share architecture and size, MedGemma being Gemma3 with additional medical "
                    "training. Panel titles report the accuracy of the two models."),
        "reading": ("x axis: PRR(MedGemma) - PRR(Gemma3); positive values mean that the method is more reliable "
                    "on MedGemma. Red points are differences whose interval excludes zero. A different PRR can "
                    "also come from different answers, so each panel should be read together with the accuracy "
                    "of the two models reported in its title."),
        "function": "fig_medgemma_vs_gemma3",
        "data": ["per_instance_scores.csv", "results_severity_grid_per_instance.csv", "medgemma_vs_gemma3.csv"],
    },
    # -------------------------------------------------------------- verbalized
    {
        "file": "fig_verbalized_accuracy_cost.png",
        "section": "verbalized",
        "title": "The hidden cost of verbalized methods: asking for a confidence changes the answer",
        "caption": ("Answer quality of each model-dataset cell with the normal prompt (blue) and with "
                    "a prompt that also asks the model to state its confidence, as a number (orange) or "
                    "in words (purple), computed on the questions answered in both settings (n next to "
                    "each cell). The segment joins the normal value to the worst of the two."),
        "reading": ("x axis from 0 to 1, higher is better. A long red segment means that asking for a "
                    "confidence makes the answers markedly worse: the PRR of verbalized methods is then "
                    "computed on a different, worse set of answers than the other methods."),
        "function": "fig_verbalized_accuracy_cost",
        "data": ["per_instance_scores.csv", "results_verbalized_numeric_per_instance.csv",
                 "results_verbalized_linguistic_per_instance.csv"],
    },
    {
        "file": "fig_verbalized_numeric.png",
        "section": "verbalized",
        "title": "Verbalized 1S: numeric confidence stated by the model",
        "caption": ("Mean PRR of Verbalized 1S (the model states a confidence between 0 and 1 in the "
                    "same answer) for each model, averaged over CoQA, TriviaQA and MMLU, with 95% "
                    "confidence intervals. Next to each model: the fraction of answers whose confidence "
                    "could not be extracted."),
        "reading": (PRR_RANGE + " Unparseable confidences are treated as maximum confidence, as in "
                    "LM-Polygraph: with a high unparseable fraction the PRR of that model measures "
                    "almost nothing. Prompt and generation length differ from the main run, so these "
                    "values are not directly comparable with Figures A and B."),
        "function": "fig_verbalized_by_style",
        "data": ["results_verbalized_numeric_mapped.csv"],
    },
    {
        "file": "fig_verbalized_linguistic.png",
        "section": "verbalized",
        "title": "Linguistic 1S: confidence stated in words",
        "caption": ("As the previous figure, for Linguistic 1S: the model states its confidence with a "
                    "verbal expression (from 'Very Low' to 'Very High'), which is then mapped to a "
                    "number."),
        "reading": PRR_RANGE + " Same caveats as for Verbalized 1S.",
        "function": "fig_verbalized_by_style",
        "data": ["results_verbalized_linguistic_mapped.csv"],
    },
    {
        "file": "fig_tabella_parse_failure_numeric.png",
        "section": "verbalized",
        "title": "Parse-failure rate of the numeric confidence",
        "caption": ("Fraction of answers in which the numeric confidence requested by Verbalized 1S "
                    "cannot be extracted from the generated text, per model and dataset."),
        "reading": ("Values range from 0 to 1, lower is better. It must be read next to the PRR: an "
                    "unparseable confidence is treated as maximum confidence, so a model that ignores "
                    "the requested format is not penalized by the PRR. A high rate makes the PRR of the "
                    "method uninformative, and is itself a result: following the format is an ability "
                    "that small models may lack."),
        "function": "_tabella_da_csv",
        "data": ["parse_failure_rate_numeric.csv"],
    },
    {
        "file": "fig_tabella_parse_failure_linguistic.png",
        "section": "verbalized",
        "title": "Parse-failure rate of the verbal confidence",
        "caption": "As the previous table, for the verbal confidence of Linguistic 1S.",
        "reading": "Values range from 0 to 1, lower is better. Same reading as for the numeric confidence.",
        "function": "_tabella_da_csv",
        "data": ["parse_failure_rate_linguistic.csv"],
    },
    {
        "file": "fig_tabella_verbalized_sensitivity.png",
        "section": "verbalized",
        "title": "Sensitivity of the verbalized PRR to the handling of anomalous confidences",
        "caption": ("For each verbalized method, model and dataset: fraction of answers whose confidence "
                    "cannot be extracted, fraction of confidences written as a percentage instead of a number "
                    "between 0 and 1, and the PRR computed under three conventions: as reported (unparseable "
                    "= maximum confidence, as in LM-Polygraph; percentages read as they are), with unparseable "
                    "confidences counted as minimum confidence, and with percentages rescaled to [0, 1]."),
        "reading": (PRR_RANGE + " If the three PRR values of a row are close, the result does not depend on "
                    "the convention; if they differ, the PRR of that cell mostly reflects whether the model "
                    "follows the requested format. Unparseable confidences tend to accompany wrong answers, so "
                    "counting them as minimum confidence usually raises the PRR."),
        "function": "table_verbalized_sensitivity",
        "data": ["results_verbalized_numeric_per_instance.csv", "results_verbalized_linguistic_per_instance.csv",
                 "verbalized_sensitivity.csv"],
    },
    # ------------------------------------------------------------------- costi
    {
        "file": "fig_phase_timings.png",
        "section": "cost",
        "title": "Where the time goes: computation phases per model and dataset",
        "caption": ("Seconds per question spent in each phase of the computation (greedy generation, "
                    "sampling of the K answers, NLI model, cross-encoder, extra forward passes, quality "
                    "metric, ...), stacked, for each model-dataset cell. Each phase is computed once "
                    "and shared by all the methods that need it."),
        "reading": ("Longer bars are slower cells. 'metrica_qualita' is the computation of correctness "
                    "(AlignScore or answer extraction), which would not exist on a phone. "
                    "'generazione_interna_stimatore' is BB P(True), which generates its own answers."),
        "function": "fig_phase_timings",
        "data": ["phase_timings.csv"],
    },
    {
        "file": "fig_timing_full_cost.png",
        "section": "cost",
        "title": "Cost of each UQ method if run alone",
        "caption": ("For each UQ method, seconds per question when the method is the only one computed "
                    "(blue: greedy generation plus every computation it depends on) and when it reuses "
                    "statistics already computed for other methods (orange: its own arithmetic only), "
                    "averaged over models and datasets. Tags mark methods that need K sampled answers "
                    "or an NLI model."),
        "reading": ("x axis in seconds per question, log scale: each grid step is a factor of 10. For "
                    "on-device deployment the blue bar is the relevant one. The gap between the two bars "
                    "is large for sample-based methods and close to zero for single-pass methods."),
        "function": "fig_timing_full_cost",
        "data": ["estimator_timings.csv"],
    },
    {
        "file": "estimator_timing_chart.png",
        "section": "cost",
        "title": "Marginal cost of each UQ method per model",
        "caption": ("Time spent in the arithmetic of each UQ method only, on statistics already "
                    "available, summed over batches and datasets, one bar per model."),
        "reading": ("x axis in seconds, log scale. This is not the cost of running the method alone "
                    "(see the previous figure): it is the extra cost of adding the method to a pipeline "
                    "that already computes everything else."),
        "function": "fig_timing_marginal",
        "data": ["estimator_timings.csv"],
    },
    {
        "file": "fig_tabella_costi.png",
        "section": "cost",
        "title": "Cost table of the UQ methods",
        "caption": ("For each UQ method: family, marginal and full standalone seconds per question, and "
                    "which expensive components it requires (K sampled answers, NLI model, cross-encoder, "
                    "extra forward passes of the language model)."),
        "reading": ("Sorted by full cost, most expensive first. The full cost is the one relevant for a "
                    "phone; the marginal cost is relevant when many methods are computed together. The full "
                    "cost of TokenSAR is an upper bound: in LM-Polygraph the cross-encoder computation it "
                    "relies on is shared with the sampled answers, so TokenSAR is charged for sampling as "
                    "well, although a dedicated implementation would only need the greedy answer."),
        "function": "table_costi",
        "data": ["estimator_timings.csv"],
    },
    {
        "file": "fig_pareto_cost_quality.png",
        "section": "cost",
        "title": "Cost-reliability trade-off (Pareto frontier)",
        "caption": ("Each point is a UQ method, placed at its full standalone cost per question (x) and "
                    "at its mean PRR averaged over models and datasets (y), with 95% confidence "
                    "intervals from a bootstrap in which the questions of each dataset are resampled "
                    "jointly for all models. Red points form the Pareto frontier: no other method is both cheaper "
                    "and more reliable."),
        "reading": ("x axis in seconds per question, log scale; y axis is the PRR (" + PRR_RANGE + ") "
                    "Red points form the Pareto frontier computed on the point estimates. Orange points are "
                    "dominated only within the uncertainty: a cheaper method has a higher PRR, but their "
                    "95% intervals overlap, so the two cannot be told apart. Grey points are clearly "
                    "dominated: a method that costs no more has its whole interval above theirs. The status "
                    "of every method, and the method that clearly dominates it, is in pareto_status.csv."),
        "function": "fig_pareto",
        "data": ["estimator_timings.csv", "results_paper_mapped.csv", "per_instance_scores.csv",
                 "pareto_status.csv"],
    },
    # ----------------------------------------------------------------- replica
    {
        "file": "fig_paper_replica_whitebox.png",
        "section": "replica",
        "title": "Replication of Table 7 of Vashurin et al. (white-box, Mistral 7B v0.2 base)",
        "caption": ("PRR of each UQ method obtained by our replication (blue bars, with 95% bootstrap "
                    "interval) and the value reported in Table 7 of Vashurin et al. (red diamonds, with "
                    "the reported standard deviation), one panel per dataset. Same prompts, questions, "
                    "quality metric and generation settings as the official protocol."),
        "reading": (PRR_RANGE + " Each panel title reports the answer quality, Kendall's tau between our "
                    "ranking and the paper's (1 = same ranking) and the mean absolute difference from "
                    "the paper. The success criterion, fixed before the run, is in the README."),
        "function": "fig_paper_replica",
        "data": ["paper_replica_comparison.csv", "paper_replica_summary.csv"],
    },
    {
        "file": "fig_paper_replica_blackbox.png",
        "section": "replica",
        "title": "Replication of Table 10 of Vashurin et al. (black-box, Mistral 7B v0.2 Instruct)",
        "caption": ("As the previous figure, for Table 10: black-box methods and the six verbalized "
                    "variants of Tian et al. (2023), on CoQA, TriviaQA and MMLU."),
        "reading": PRR_RANGE + " Same conventions as the white-box replication.",
        "function": "fig_paper_replica",
        "data": ["paper_replica_comparison.csv", "paper_replica_summary.csv"],
    },
]

CATALOG_FILES = [e["file"] for e in CATALOG]


def numbered(entries=CATALOG):
    """(numero, voce) nell'ordine del catalogo: il numero di una figura non
    dipende da quali altre sono state prodotte in una certa run."""
    return [(i + 1, e) for i, e in enumerate(entries)]


def write_catalog(results_dir, filename="FIGURES.md", note=None):
    """Scrive FIGURES.md in results_dir con le sole figure presenti, nell'ordine
    del catalogo, e segnala i PNG presenti ma non catalogati. `note`, se data,
    compare in evidenza in testa al file (per esempio: immagini provvisorie).
    Ritorna il percorso del file, o None se nella cartella non c'e' nessuna
    figura."""
    presenti = set(f for f in os.listdir(results_dir) if f.endswith(".png"))
    voci = [(n, e) for n, e in numbered() if e["file"] in presenti]
    if not voci:
        return None
    righe = [
        "# Figures",
        "",
        "Generated by `make_figures.py` from the CSV files in this folder; descriptions from "
        "`figure_catalog.py`. Numbers are fixed: a figure keeps its number even when others "
        "are missing from a run.",
        "",
    ]
    if note:
        righe += [f"> **Note.** {note}", ""]
    titoli_sezioni = dict(SECTIONS)
    for sezione, _ in SECTIONS:
        del_sez = [(n, e) for n, e in voci if e["section"] == sezione]
        if not del_sez:
            continue
        righe += [f"## {titoli_sezioni[sezione]}", ""]
        for n, e in del_sez:
            righe += [
                f"### Figure {n}. {e['title']}",
                "",
                f"![Figure {n}]({e['file']})",
                "",
                f"**Caption.** {e['caption']}",
                "",
                f"**How to read it.** {e['reading']}",
                "",
                f"**File:** `{e['file']}` · **Produced by:** `make_figures.py`, `{e['function']}()` · "
                f"**Data:** " + ", ".join(f"`{d}`" for d in e["data"]),
                "",
            ]
    non_catalogati = sorted(presenti - set(CATALOG_FILES))
    if non_catalogati:
        righe += ["## Figures without a description", "",
                  "Present in this folder but missing from `figure_catalog.py`:", ""]
        righe += [f"- `{f}`" for f in non_catalogati] + [""]
    path = os.path.join(results_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(righe))
    return path
