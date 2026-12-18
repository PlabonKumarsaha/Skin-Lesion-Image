# Systematic review protocol (draft v1, for author confirmation)

**Working title:** AI for skin lesion diagnosis, from CNNs to vision–language models and chatbots, 2016–2026: a systematic review of accuracy, external validity, fairness, explanation faithfulness and user-facing evaluation.

**Purpose:** evidence base for a Q1 research proposal (a better classifier plus a grounded, explainable assistant with user-experience evaluation). Reported to PRISMA 2020; protocol written to PRISMA-P 2015. Not yet registered: register on OSF before screening if this review will be published on its own.

## 1. Review questions (PICOS)

| | Definition |
|---|---|
| **P**opulation | Images of skin lesions (dermoscopic, clinical or smartphone) or people with skin lesions |
| **I**ntervention | Automated AI systems: CNNs, vision transformers, hybrid models, dermatology foundation models, image–text (CLIP-type) models, vision–language models (VLMs), LLM chatbots, retrieval-augmented generation (RAG) systems |
| **C**omparator | Other AI models, dermatologists or other clinicians, or none (single-arm evaluation) |
| **O**utcomes | O1 diagnostic performance (AUROC, sensitivity, specificity, balanced accuracy); O2 performance on external or shifted data; O3 performance by skin tone or other subgroup; O4 explanation quality and faithfulness (concept agreement, grounding); O5 user-facing outcomes (usability, trust, comprehension, clinician or patient decisions) |
| **S**tudy design | Primary empirical studies with a quantitative evaluation; for stream B, systematic reviews and meta-analyses |

Sub-questions:
- **RQ1** How has diagnostic performance changed from 2016 to 2026, and how much of it holds on external data?
- **RQ2** What evidence exists that VLM and LLM explanations are faithful to the image?
- **RQ3** How do models perform across skin tones, and which public datasets allow this to be tested?
- **RQ4** How have patient- or clinician-facing assistants (apps, chatbots, RAG) been evaluated for usability and safety?
- **RQ5** Which public datasets allow non-commercial research use, and what are their limits?

## 2. Two search streams (keeps the screening load feasible)

| Stream | Scope | Design | Expected records |
|---|---|---|---|
| **A: full systematic review** | VLMs, LLMs, chatbots, RAG, dermatology foundation and CLIP-type models; plus any classifier study reporting external validation, skin-tone results, explainability or usability | Primary studies | ≈ 400–700 after deduplication |
| **B: umbrella review** | CNN / ViT classifiers 2016–2026 (the ≈ 2,200 primary studies are summarised through existing reviews) | Systematic reviews and meta-analyses | ≈ 60–120 |

## 3. Sources (open access only; no Scopus or Web of Science licence)

PubMed (E-utilities), Europe PMC (includes medRxiv/bioRxiv preprints), arXiv (cs.CV, cs.CL, eess.IV) and OpenAlex (indexes IEEE, Springer, Elsevier, ACM metadata; stands in for Scopus). Backward and forward citation chasing on included key papers. Dates 2016-01-01 to search date (Dec 2026). English only.

Example PubMed string, stream A:
`(melanoma[ti] OR "skin lesion*"[ti] OR "skin cancer"[ti] OR dermoscop*[ti] OR dermatolog*[ti]) AND ("vision-language" OR "large language model*" OR "foundation model*" OR chatbot* OR "retrieval-augmented" OR GPT* OR CLIP OR "external validation" OR "skin tone" OR Fitzpatrick OR explainab* OR usability)`
(Pilot counts on 18 Dec 2026: 236 records for the VLM/LLM terms, 180 for the external/fairness/explainability/usability terms, 2,182 for all deep-learning terms.)

## 4. Eligibility

Include: meets PICOS; reports at least one of O1–O5 with numbers; peer-reviewed or preprint (preprints flagged).
Exclude, in this order (first matching code is recorded): E1 not skin lesions; E2 not an AI system; E3 no quantitative evaluation; E4 editorial, commentary, protocol only, or abstract only; E5 not English; E6 duplicate or superseded version; E7 (stream B only) not a systematic review or meta-analysis.

## 5. Screening and extraction

- Title/abstract then full text, by **two independent AI screening passes** with blinded criteria, disagreements adjudicated by a third pass. **Limitation:** not human dual screening. Recommended: the author checks a random 10% sample and all exclusions under E3.
- Extraction form: year, venue, model family, dataset(s), internal and external test metrics, skin-tone reporting, explanation method and how it was validated, user study design (n, participants, measures), code/data availability, licence of data.

## 6. Risk of bias and reporting quality

PROBAST+AI (2025) for diagnostic/prediction model studies; QUADAS-2 for reader studies with clinicians; AMSTAR 2 for stream B reviews; CLAIM items as a reporting-quality descriptor. Assessed on full text where open; otherwise marked "not assessed (abstract only)".

## 7. Synthesis

Outcomes, metrics and test sets are too varied for a single pooled estimate. Planned: structured narrative synthesis (SWiM) with evidence tables by RQ. Pre-specified quantitative summary, done only if ≥ 10 studies report the same metric on both internal and external test sets: random-effects meta-analysis of the internal-to-external AUROC drop. GRADE-style certainty statement per RQ.

## 8. Output

PRISMA 2020 flow diagram, study tables, a limitations/gaps table, then hand-off to the proposal (academic-paper plan mode) and three rounds of simulated Q1 review.
