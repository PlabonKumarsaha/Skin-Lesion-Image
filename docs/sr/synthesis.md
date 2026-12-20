# Systematic review, stage 1 output: search, screening and synthesis

AI for skin lesion diagnosis, 2016–2026. Protocol: [../sr_protocol.md](../sr_protocol.md). Search date 18 Dec 2026.

## 1. PRISMA 2020 flow

| Stage | n |
|---|---|
| Records identified | 2,228 (PubMed 785, Europe PMC preprints 104, arXiv 181, OpenAlex 1,158) |
| Duplicates removed | 612 |
| Records screened (title/abstract) | 1,616 |
| Excluded at screening | 573, by first-listed code (Qwen's code where the two screeners agreed to exclude for different reasons): E1 not skin lesions 266; E3 no quantitative results 163; E2 no AI 45; E3b outside scope 44; E4 editorial/letter 43; E6 duplicate 11; E5 not English 1 |
| Excluded at eligibility | 82 (E3b outcome outside scope, e.g. board exams, billing, segmentation-only, image generation: 72; E7 stream B but not a review: 10) |
| **Included** | **961** (776 primary studies, 185 systematic/scoping reviews or meta-analyses) |
| Added from citation chasing | 16 landmark papers ([other_sources.csv](other_sources.csv)) |

**Screening reliability.** Two local open LLM screeners (Qwen2.5-VL-7B, MedGemma-1.5-4B) agreed on 57.6% of the 1,363 records with abstracts (Cohen's κ = 0.23, poor). 468 of 578 disagreements were on study type alone; a spot check showed MedGemma mislabels primary studies as "other", so these were included (Rule A). The other 110 conflicts and all 253 title-only records were decided by Claude ([adjudication.txt](adjudication.txt), [ta_title_only_decisions.txt](ta_title_only_decisions.txt)). **This is weaker than human dual screening; a 10% human audit is recommended before publishing the review itself.**

**Deviations from protocol (stated, not hidden).**
1. OpenAlex dropped for stream A2 (stemmed search returned ~9,900 irrelevant hits).
2. Full texts were not retrieved for all 961 records. Characteristics were extracted from titles and abstracts with fixed keyword rules ([extract.py](../../scripts/sr/extract.py)); about 30 key papers were read at abstract level by Claude. This makes the review closer to a **rapid review**; counts below are keyword-based approximations.
3. Formal PROBAST+AI / AMSTAR 2 scoring was not done; risk of bias is described with abstract-level indicators (external test, prospective design, skin-tone reporting, open weights).

## 2. Growth of the field

Primary studies per year: 2017–2020: 11; 2021: 20; 2022: 24; 2023: 44; 2024: 111; 2025: 218; 2026: 346. Since 2023 the growth is driven by LLM/VLM studies (297 LLM, 170 VLM primary studies, against 281 CNN and 100 ViT studies in this LLM/fairness/explainability-weighted corpus).

## 3. Findings by research question

### RQ1. Accuracy over ten years, and how much of it survives outside data
- **Early decade (CNNs).** Esteva 2017 and Haenssle 2018 reported dermatologist-level accuracy on curated dermoscopic sets. A meta-analysis of 70 studies (Dick et al., 2019, *JAMA Dermatology*) pooled melanoma sensitivity 0.74 and specificity 0.84, but **sensitivity fell from 0.82 to 0.51 on independent test sets**, and prospective studies were rare.
- **Latest evidence.** An umbrella review of 46 systematic reviews (npj Digit Med 2026) finds pooled sensitivity 82–96% in specialist settings, comparable to experts, with real-world reliability and diverse-population performance "uncertain". A 2026 *JAMA Dermatology* meta-analysis of 11 **prospective** studies finds AI sensitivity 80.9% / specificity 75.6%, similar to dermatologists (78.6% / 75.2%), most studies at high risk of bias from lesion pre-selection.
- **Our corpus.** Only 72 of 225 CNN/ViT classifier studies mention external or prospective testing; of the 125 that name a dataset, **95 use only HAM10000/ISIC/PH2**, the same curated, light-skinned, dermoscopic sources.
- **Our own benchmark** (this project) reproduces the problem: melanoma AUROC drops by 0.09–0.13 between two HAM10000 sites, and HAM-trained models fall to 0.75–0.79 AUROC on BCN20000.

### RQ2. Are VLM and LLM explanations faithful to the image?
- 170 primary VLM studies; **only 7 test whether the answer changes when the image is removed or degraded**, and 26 evaluate explanations at the level of dermoscopic features or concepts.
- The strongest direct evidence is recent and small: an arXiv 2026 study shows MedGemma's own vision encoder outperforms the full model by ~10 points, and that plausible VLM predictions lack grounding in image evidence; JAAD 2026 shows prompt framing changes ChatGPT's melanoma accuracy; a 2026 reproducibility study shows stochastic instability of multimodal LLMs in dermoscopic triage.
- **Our own result** (this project): open VLMs cite dermoscopic features no better than an "always cite everything" baseline (concept F1 0.39–0.47 vs 0.404) and keep 79% of their cited features when the lesion is blurred away.
- XAI for classifiers: a 2022 systematic review of 37 studies found XAI widely applied but only 3 studies tested its effect on human users. A 2026 *Nature Medicine* experiment (623 lay people, 153 primary care physicians) found **XAI, including LLM explanations, affects clinicians and lay people differently** and can induce bias.

### RQ3. Skin tone and subgroups
- 31/225 classifier and 19/170 VLM studies mention skin tone. Reviews from 2022 and 2023 report that skin phototype is rarely reported. Results on DDI show dark-skin AUROC near chance for a classic CNN, but **frozen foundation-model embeddings recover much of the signal** (2026), and an arXiv 2026 study argues disease-distribution shift explains more of the gap than skin tone itself.
- Consumer chatbots evaluated on SCIN smartphone photos (2026) reach only ~45–53% top-1 accuracy, with skin-tone equity varying by model.

### RQ4. Chatbots, RAG and the user
- **RAG systems are new and untested with users.** 21 primary studies build retrieval-augmented dermatology systems (2024–2026, mostly conference papers and preprints, e.g. SkinBot-RAG, DermAgent, SkinMind, literature-grounded concept RAG). They report accuracy or F1; **none of the 21 report a user or usability study**, 8 mention hallucination or grounding, and 6 use open LLMs. One study found the effect of RAG depends on input format.
- **Patient-information chatbots.** 51 studies rate LLM answers to patient questions (readability in 26). **Only 1 involves real patients**; raters are almost always clinicians or readability formulas. A 2025 systematic review of patient-facing LLMs reports I² ≈ 90% and that retrieval-augmented systems did best on complex reasoning.
- **Human–AI collaboration** works when designed for it: AI assistance raised clinician accuracy in a 2024 meta-analysis (npj Digit Med), and multinational reader studies of the open foundation model DermFM-Zero (2026, >1,100 clinicians) nearly doubled GP differential accuracy.
- **Benchmark-to-bedside gap.** Open-weight MLLMs reach 26.6% top-3 accuracy on public dermatology sets and drop further on 5,811 real consultation cases (2026).

### RQ5. Datasets for non-commercial research (verified in this project, see KNOWLEDGE.md)
| Dataset | Images | Modality | Labels useful for this proposal | Licence |
|---|---|---|---|---|
| HAM10000 v4 | 10,015 | dermoscopy | 7 classes, lesion ID, site | CC BY-NC 4.0 |
| BCN20000 | 12,413 labelled | dermoscopy | 8 classes, external site | CC BY 4.0 |
| PAD-UFES-20 | 2,298 | smartphone | 6 classes + patient metadata | CC BY 4.0 |
| Derm7pt | 1,011 cases | dermoscopy + clinical | **7-point checklist concepts** | CC BY-NC-ND (no redistribution) |
| DDI + SkinCon | 656 / 3,886 | clinical | **Fitzpatrick I–VI, 48 concepts** | research terms, no redistribution |
| SCIN | ~10,000 | smartphone, crowdsourced | conditions, self-reported skin type | research use (Google) |
| Derm1M / DermLIP | 1M image–text pairs | mixed | text grounding | CC BY-NC 4.0 (gated) |

## 4. Gaps and limitations table (input to the proposal)

| # | Gap | Evidence | Consequence for a Q1 proposal |
|---|---|---|---|
| G1 | Accuracy claims rest on curated HAM/ISIC data | 95/125 classifier studies use only HAM/ISIC/PH2; sensitivity 0.82→0.51 on independent sets (2019 MA) | Train/test across sites and modalities by design (HAM→BCN, PAD, DDI) |
| G2 | VLM explanations are rarely checked against the image | 7/170 VLM studies use image-removal controls; ~10-point encoder-vs-VLM gap | Make feature-level faithfulness a primary outcome, not an afterthought |
| G3 | RAG chatbots are evaluated only for accuracy | 21 RAG studies, 0 user studies, 8 measure grounding | Evaluate retrieval grounding and the user, not only the answer |
| G4 | Patient-facing evaluations rarely include patients or lay users | 1/51 patient-information studies with real patients; XAI affects lay users differently (Nat Med 2026) | Include a lay-user study with comprehension and appropriate-reliance measures |
| G5 | Most capable systems are closed or proprietary | 38/170 VLM studies use open weights; consumer chatbots change silently | Build only on open weights; release code and evaluation |
| G6 | Skin-tone performance under-reported | 31/225 and 19/170 studies | Report Fitzpatrick-stratified results (DDI) for classifier and explanations |
| G7 | Instability and prompt sensitivity | framing-bias and stochastic-instability studies (2026) | Measure run-to-run and prompt-format stability; prefer deterministic grounding |
| G8 | Evaluation heterogeneity | I² ≈ 90% in LLM MA; reporting checklists (CLEAR Derm) seldom followed | Pre-register; follow CLEAR Derm, TRIPOD+AI / TRIPOD-LLM |

## 5. Closest prior work the proposal must beat (novelty pressure)
- **arXiv 2026, "How Medical VLMs Underutilize Their Vision Encoders"**: shows the grounding gap and a describe-then-decide prompt fix. We must go further: expert concept labels, blur/lesion masking, and a system that removes the gap by construction.
- **JAAD 2026, "Open-source vision-language and classification models for melanoma diagnosis"**: open VLM vs classifier accuracy (abstract not available; full text needed).
- **DermAgent / SkinMind / SkinBot-RAG (2026)**: agentic and RAG systems with evidence retrieval; no faithfulness metric against expert concepts, no user study.
- **DermFM-Zero, UniDerm, DermoGPT (2026)**: strong open foundation models, a source of components rather than competitors.
- **Nature Medicine 2026 XAI clinicians vs lay people**: the user-study design reference.

## 6. AI-use disclosure
Searches, screening and extraction were run with scripts and two local open-weight LLMs; adjudication and synthesis were done by Claude (Anthropic). All counts are reproducible from `docs/sr/` and `scripts/sr/`.
