# Productive Grammar Signals

Data and analysis code for the paper:

> **From Dialogue to Learner Modeling: Identifying Candidate Signals of Productive Use in LLM-Based Grammar Practice**
> Luisa Ribeiro-Flucht, Lanhua Huang, and Xiaobin Chen.
> Proceedings of the 21st Workshop on Innovative Use of NLP for Building Educational Applications (BEA 2026), pages 933–940.

We propose a coding scheme for learner production in LLM-based grammar-practice
dialogue and examine how the resulting evidence types support adaptive decisions.
Each learner message is assigned to one of five mutually exclusive evidence
categories:

- **Independently initiated** — target produced without scaffolding, after a prior non-target message
- **Independently sustained** — target produced without scaffolding, after a prior target message
- **Scaffolded** — target produced after system support (recast or grammar tip)
- **Engaged non-target** — no target, but a response of more than two words
- **Underuse** — no target, response of two words or fewer

## Citation

```bibtex
@inproceedings{ribeiro-flucht-etal-2026-dialogue,
    title = "From Dialogue to Learner Modeling: Identifying Candidate Signals of Productive Use in {LLM}-Based Grammar Practice",
    author = "Ribeiro-Flucht, Luisa and Huang, Lanhua and Chen, Xiaobin",
    booktitle = "Proceedings of the 21st Workshop on Innovative Use of NLP for Building Educational Applications (BEA 2026)",
    month = jul,
    year = "2026",
    publisher = "Association for Computational Linguistics",
    pages = "933--940",
}
```

## License

Code is released under the [Apache License 2.0](LICENSE).
