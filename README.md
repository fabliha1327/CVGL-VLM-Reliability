# Same Images, Different Answers — Overleaf source

## Upload to your existing ICLR 2027 project
1. Replace the template's main.tex with the included main.tex.
2. Upload references.bib into the same directory.
3. Keep the official iclr2027_conference.sty and iclr2027_conference.bst already supplied by the template. They are not included in this package.
4. Set main.tex as the main document and use pdfLaTeX. Overleaf should invoke BibTeX automatically.
5. Compile. All missing figures render as labeled placeholders; no image files are required to compile the text.
6. Upload the final figures to a directory named figures/ in the same Overleaf project. The placeholders are replaced automatically when their filenames match.

## Author and review modes
- The draft defaults to course-report mode (\coursereporttrue), so it displays the author's name and intended private GitHub URL.
- Before submission for anonymous review, switch to \coursereportfalse and remove identifying information from the source and supplements as required by the venue. Check the selected workshop's actual formatting and anonymity rules.
- The supplied main-conference template states a 9-page initial main-text limit. This is a comprehensive course-report draft, not a certified page-limited submission. The main text ended around page 10 in a local approximate-layout check; final figures, references and the official style may change pagination. Trim/rearrange for the eventual workshop's limit rather than changing the style.

## Figure placeholders
- `figures/framework.pdf` — Ground and aerial triplet; LoRA adaptation; original/swapped inference; two separate uncertainty and verification branches.
- `figures/uncertainty_results.pdf` — Risk--coverage curves and paired AURC differences with adjusted confidence intervals.
- `figures/candidate_swap.pdf` — Actual dataset panorama and satellite candidates, before/after swapping; correct label changes A to B.
- `figures/training_curves.pdf` — Training loss and epoch-level validation accuracy, ECE and NLL.
- `figures/failure_cases.pdf` — Real benchmark triplets: adaptation-induced error, position-sensitive case, and persistent error.
- `figures/adaptation_effects.pdf` — Accuracy and physical consistency by city; introduced versus persistent residual errors.
- `figures/02_reliability_diagrams.pdf` — Existing E11 reliability diagrams, original versus symmetrized predictions.
- `figures/accuracy_cost_tradeoff.pdf` — Accuracy versus summed inference latency for the individual, unconditional fusion and adaptive policies.
- `figures/selective_verification.pdf` — Primary Qwen FT, confidence gate, accept or three extra passes, average remapped probabilities.

## Verification status
The LaTeX source passed a local pdfLaTeX draft-mode syntax and cross-reference check with a temporary substitute style that approximates the supplied page dimensions. The official ICLR 2027 style/BST and BibTeX executable were unavailable locally. All 13 citation keys match references.bib, but final bibliography rendering and pagination must be checked in Overleaf. No substitute style files are included. The final MedicineBow audit, repository push, figure inspection, and author verification of the AI-use statement remain pending.

The paper reports the completed geographic experiments; the proposed unified error detection/verification framework, new datasets, models and other-domain evaluations are future work. It does not include the separate Sample4Geo/OpenCVL experiment results.
