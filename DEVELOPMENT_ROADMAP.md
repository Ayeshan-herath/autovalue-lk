# Development roadmap

1. **Data understanding**: acquire candidates, audit schemas and quality, protect external evaluation. Initial audit complete; rights and provenance remain open.
2. **Data eligibility and integration**: [preparation notebook](notebooks/02_data_preparation.ipynb) produces local historical + February candidates and a reconciled decision ledger, following the project owner's instruction to combine records. May extraction, source rights and individual vehicle scope remain unresolved. Candidates still require validation before modelling or publication.
3. **Exploration and validation design**: define chronological and group-aware splits, leakage controls and training-only transformations.
4. **Baseline and experiments**: compare historical, recent and combined training sets under a fixed protocol; investigate temporal generalization.
5. **Evaluation and research outputs**: assess selected models, uncertainty, subgroups and limitations; only then use the isolated external dataset under a frozen protocol.
6. **Prototype and reporting**: offline artifacts and a clearly labelled mock frontend, as described in the proposal. No backend or live inference in the proposed scope.

Later steps are proposed, not completed; modify only with evidence and appropriate authorization.
