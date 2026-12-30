# Stop Treating LLM Unlearning as Deletion

This repository contains the code behind two appendices of the paper "Stop Treating LLM Unlearning as Deletion" by Viktoriia Makovska, George Fletcher, and Julia Stoyanovich (IASEAI'27).

| Appendix | Files |
|---|---|
| Thematic Analysis and Temporal Trends in Machine Unlearning | `thematic_coding.py`, `paper_numbers.py` |
| A Completed Record for User 37 | [`user37_record/`](user37_record/README.md), with a notebook and all model answers |

## Thematic analysis

We collected 1,179 papers and submissions about machine unlearning from 2021 to 2026. Keyword rules label the topics of each record.

- `thematic_coding.py` adds public submissions from OpenReview (ICML, NeurIPS, and ICLR) to a Scopus export, removes duplicates, and labels each record. All keywords are in this file, in the list `THEMES`.
- `paper_numbers.py` groups the labels as in the paper and prints the counts, the shares per year, and the sensitivity analysis.

The rules only look for keywords, so some labels are wrong. The paper compares the labels with human annotations. These annotations are not in this repository.

### Data

The Scopus export and the labeled records are not in this repository, because they contain abstracts from Scopus. This is the documented search:

```text
TITLE-ABS-KEY ( "machine unlearning" OR "model editing" OR "model patching" OR "data unlearning" OR "certified unlearning" OR "exact unlearning" OR "aproximate unlearning" ) AND ( LIMIT-TO ( DOCTYPE , "cp" ) OR LIMIT-TO ( DOCTYPE , "ar" ) ) AND ( LIMIT-TO ( LANGUAGE , "English" ) ) AND ( LIMIT-TO ( SUBJAREA , "COMP" ) )
```

A new search finds newer records too, so the counts will differ from the paper.

### Run it

You need Python 3.10 or newer and no other packages.

```bash
python thematic_coding.py path/to/scopus_export.csv
```

```bash
python paper_numbers.py outputs/unlearning_combined_coded.csv
```

The first command downloads the submissions from OpenReview. On 30 December 2026, OpenReview blocked these automated requests with a verification step. In that case, the script prints an error and continues with the Scopus records only.

## Citation

```bibtex
@inproceedings{makovska2027stop,
  title     = {Stop Treating {LLM} Unlearning as Deletion},
  author    = {Makovska, Viktoriia and Fletcher, George and Stoyanovich, Julia},
  booktitle = {Proceedings of the 3rd IASEAI Conference (IASEAI'27)},
  year      = {2027},
  note      = {To appear}
}
```
