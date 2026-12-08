# Final report draft

This folder was copied from `progress-report/`. The original folder is unchanged.
The title and implemented scope are updated, and the Dataset, Features and
Inputs, Implementation, and Results and Evaluation sections reflect the final
code and saved results. Feedback and Plans has been replaced with Progress and
Error Analysis. These two sections are intentionally blank for the teammate to
complete. The four main technical sections use the supplied revised wording,
with minimal first-person edits and LaTeX formatting. Implementation also
includes the actual folder structure.

The existing related-work discussion, bibliography, and contribution statements
are retained for the team's next editing pass. This is an editable draft, not a
submission-ready report.

Before submission:

- Expand and verify related work: the final instructions require at least seven
  references, including five published studies. The retained bibliography has
  five entries, several of which are blog posts or other non-study sources.
  Integrate citations into the discussion and verify its factual claims.
- Update the retained contribution statements to describe the final-stage work
  each member actually completed.
- Review all drafted prose and ensure the final report contains at least six
  pages of content, excluding graphs and tables. Do not count figures as prose.
- Compile the supplied template and check layout and citations. Local compilation
  currently stops because the pre-existing template dependency `inconsolata.sty`
  is missing from the installed TeX distribution. The template formatting is
  preserved; no package was removed to bypass that dependency.

## Supporting evidence

The figures under `figures/` are retained as supporting material for the teammate
and are not currently included in the blank Error Analysis section. They were
generated from saved predictions, not new model fits. Regenerate the statistics and source figures with:

```bash
python3 scripts/analysis/analyse_errors.py --run final_v1
```

Results are written to `results/analysis/final_v1/`: label distributions,
season-level errors, errors by actual outcome group, the ten largest misses,
summary statistics, and scatter/season plots. Copy the two PDF figures into this
folder's `figures/` after regeneration if updating the report.

The analysis retains the validation-selected 23-feature Ridge model. The report
also acknowledges the slightly better test result of ordinary linear regression,
and that the test seasons had already been examined in the progress report.
