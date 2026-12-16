# Grading

## Replicate a research paper

Choose a paper relevant to your interests and implement its main computational or quantitative methods. The project is assessed on the quality of the replication effort, technical understanding, and the clarity and runability of the code.

The project accounts for **100% of the course grade**. Teams of 2–3 are permitted; a team should replicate as many papers as it has members. All team members receive the same mark.

## Timeline

| Date | Step |
|------|------|
| **Thursday, December 31, 2026** | Email the teaching assistant with your paper and your presentation date. |
| **Friday, January 15, 2027** | Submit your project folder to the teaching assistant. |
| **Wednesday, January 20, 2027** | Replication presentations, first session (Week 13). |
| **Wednesday, January 27, 2027** | Replication presentations, second session (Week 14). |

Teaching assistant: [Hao Yuan](mailto:yuanhao@g.ecc.u-tokyo.ac.jp).

## Choose a paper

Choose from the [project paper list (Dropbox)](https://www.dropbox.com/scl/fo/cu8c6boocei4h5a5j4c87/AKU7vhpYaMO4uB6gt8VBiOA?rlkey=7e204n6e35wl3we6mtpe3pfrv&dl=0). The folder contains `Paper_List.md`, which gives each paper's field and difficulty, and a `Papers` folder with the PDFs. The list may be updated; check its date.

By **December 31, 2026**, email the teaching assistant with:

- the paper you will replicate, and
- your presentation date: **January 20** or **January 27, 2027**.

To replicate a paper that is not on the list, first email [Yaolang Zhong](mailto:yaolang.zhong@e.u-tokyo.ac.jp) with the paper attached for approval, then send your confirmed choice to the teaching assistant.

## Submission checklist

By **January 15, 2027**, send the teaching assistant one compressed project folder containing:

- The paper being replicated.
- A concise technical note (`note.md` or `note.pdf`) covering the research question, key equations and models, data, and computational approach.
- A `README.md` explaining the workflow: the role of each script, and which scripts or functions correspond to specific equations, algorithms or results in the paper.
- A `requirements.txt` listing the Python dependencies.
- Supporting `.py` scripts and either a notebook or a `main.py` that reproduces the replication output.

## Replication presentation

A **15-minute presentation of the replication work is required**. Present the research question, computational method, main replication results, and any differences from the original paper.

Presentations take place in the last two classes, on **January 20** and **January 27, 2027**. Choose one of these dates when you confirm your paper.

## Evaluation

1. **Choice of paper.** More recent or technically advanced papers, which are not trivial to replicate even with LLM tools, tend to receive higher marks. Classical papers are a safe choice for a pass or a mid-range mark.
2. **Technical understanding.** The note and README should show that you understand the technical side of the paper: its mathematical structure, algorithms, and data handling and implementation. Economic motivation and interpretation matter less.
3. **Code quality.** The code should run without errors once the environment is set up from `requirements.txt`. It should be readable, with clear comments, documented function inputs and outputs, and type hints where appropriate.
4. **Results.** This is the least important criterion. Exact numerical agreement with the paper is encouraged but not required; strong work on technical understanding and code quality is enough for a solid grade. Explain what you reproduced, how you tested it, and any remaining differences.

If the authors' code is published, your project should add something of your own, such as an alternative algorithm, a redesigned pipeline, or robustness checks.

## Sharing

Student projects will be shared only with the approval of the student group, as described in the existing course policy.
