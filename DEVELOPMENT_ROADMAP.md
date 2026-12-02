# Development roadmap

1. **Data understanding**: acquire candidates, audit schemas and quality, protect external evaluation. Initial audit complete; rights and provenance remain open.
2. **Data eligibility and integration**: [preparation notebook](notebooks/02_data_preparation.ipynb) produces local historical + February candidates and a reconciled decision ledger, following the project owner's instruction to combine records. May extraction, source rights and individual vehicle scope remain unresolved. Candidates still require validation before modelling or publication.
3. **Exploration and validation design**: [EDA notebook](notebooks/03_eda_and_validation.ipynb) executed with training-only target analysis. Canonical name groups repaired across provisional splits; lineage checks pass. Review unusual specifications/prices, non-used condition records and possible cross-source duplicate signatures before defining training-only transformations. Collection dates do not yet support a defensible chronological evaluation.
   The [preprocessing notebook](notebooks/04_model_preprocessing.ipynb) now implements a provisional local policy: park known non-used and target-review records, sanitize optional specifications, and fit numeric/categorical transforms on training features only. Scope and source-rights limitations remain open; a fitted transformer is saved locally for a future baseline.
4. **Baseline and experiments**: compare historical, recent and combined training sets under a fixed protocol; investigate temporal generalization.
5. **Evaluation and research outputs**: assess selected models, uncertainty, subgroups and limitations; only then use the isolated external dataset under a frozen protocol.
6. **Prototype and reporting**: offline artifacts and a clearly labelled mock frontend, as described in the proposal. No backend or live inference in the proposed scope.

Later steps are proposed, not completed; modify only with evidence and appropriate authorization.
