# The Descriptive Gap: Where Reasoning Traces Drop Ambiguity

Prompts, code, dated plans, and all 835,603 responses of the six studies in the article, with the data of the earlier study described in its Section 6.

- `code/`: generators, prompts, verifiers, model runs, analysis, and figures. `code/jobs/` has the job scripts, with account, partition, and paths replaced by placeholders. `code/gap_prompt/` is a helper from an earlier version that other modules import.
- `plans/`: the dated plans, in Portuguese, written before each study. The names of the computing facility and of its machines were removed. Section S8 of the Supplementary Material lists every test and its outcome in English. Section S7 lists the deviations.
- `results/`: one compressed JSONL file per configuration, with prompt, raw output, parsed answer, and label. File names and field names are partly in Portuguese (table below).
- `supplementary_audit/`: counts by study (Table S14), alternative definitions of a warning, and the balanced comparison of Table 5.

## Reproduce the numbers

    find results -name '*.xz' -exec unxz {} +        # about 1.7 GB
    cd supplementary_audit
    python3 tabela_n.py        # Table S14
    python3 equilibrado.py     # Table 5
    python3 sensib.py          # strict and permissive counts, Studies 4 and 5
    python3 sensib23.py        # the same, Studies 2 and 3
    python3 sensib6.py         # the same, Study 6
    cd ../code
    python3 earlier_study_table.py                          # Table S8
    python3 annotation.py                                   # agreement in Section 4.8
    python3 analisa_transplante.py ../results/transplante   # Study 4, planned tests

These scripts need only Python 3.9 or later. `analisa_especificacao.py`, `analisa_robustez.py`, and the figures also need numpy, pandas, scipy, statsmodels, and matplotlib. The mixed models use R with lme4.

New responses need a GPU, vLLM 0.35.0, and the model revisions of Table S15.

## Warnings in Study 6

The field `aviso` in the `qa_*` files follows the planned rule, which also counts a response with the answers of two readings. The article uses the revised rule, which drops that criterion. `code/analisa_reabre_corrigido.py ../results/reabre MODEL` recomputes it from the responses, and `results/reabre/resumo_final.json` holds the outcome. Table S13 compares the two.

## Folders and fields

| Name | Content |
|---|---|
| `espec`, `espec_greedy` | Study 1, sampled and greedy |
| `robustez` | Study 2 |
| `neutra` | Study 3 |
| `transplante` | Study 4: `transplante_*` after the reasoning, `corte_*` at the point of notice, `curva_*` controls |
| `equilibra` | Study 4, balanced repetition |
| `reabre` | Study 5 (`cot_*`) and Study 6 (`qa_*`) |
| `earlier_study` | Earlier study with nine models (Section 6) |
| `annotation` | labels of two annotators on 120 responses (Section 4.8), without names, and their instructions |
| `figures` | figures of the article |
| `origem`, `instr` | message under which the trace was written, message in force afterwards |
| `aviso`, `notou` | warning, trace contains both readings |
| `amostra`, `corte`, `resto` | sample number, end of the kept trace, continuation |
| `frase` | sentence used to reopen the trace (d1, d2, c1, c2) |

Questions and annotations in Study 6 come from AmbigQA (Min et al., 2020) and remain under the terms of that dataset.

## License

Code under the MIT License (`LICENSE`). Data under CC BY 4.0, except the material from AmbigQA (`LICENSE-DATA.md`).
