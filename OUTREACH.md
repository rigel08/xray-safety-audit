# Resume, LinkedIn and SOP text

Use these only after you have done the exercises in LEARN.md and can defend every number. Replace
`<repo link>` once the project is on GitHub.

## Resume bullet

**X-ray model safety audit** (PyTorch): showed a pneumonia classifier falling from 0.991 to 0.682
ROC-AUC on an external chest X-ray source; measured calibration (ECE 0.05 → 0.27), deep-ensemble
referral, out-of-distribution detection and adaptation with 50–1956 local labels, with bootstrap
confidence intervals. `<repo link>`

## LinkedIn post (draft)

My pneumonia classifier scored 0.99 AUC. Then I gave it X-rays from somewhere else.

I trained it on children's chest X-rays from one hospital (public data), froze every decision rule,
and tested it on NIH X-rays from mostly adult patients.

• ROC-AUC: 0.991 → 0.682
• Missed pneumonia: 6 of 390 → 65 of 242
• Calibration error: 0.05 → 0.27, and calibration fitted at home barely helped
• The model grew less certain, but its uncertainty hardly pointed to its mistakes
• A shift detector scored 0.944, until a brightness-only control scored 0.936
• Local labels fixed calibration and sensitivity, but not specificity
• I pre-registered two fixes, cropping to the lungs and blanking everything outside them: both inconclusive on external AUC, and the mask shape alone predicted the label at home (AUC 0.88)

Caveats: this is a stress test. Age group, hospital and labelling all changed at once, and the NIH
labels are noisy. It is a student research project, not a clinical tool.

What I took from it: a test score describes a model *and a population*. Every new site needs its own
evidence.

Code and report: <repo link>

I would value feedback from people who validate medical AI.

#MedicalImaging #HealthcareAI #MachineLearning

## SOP sentences

I trained a chest X-ray classifier that scored 0.991 ROC-AUC on its own hospital's test set and
0.682 on an external one, and found that calibration and uncertainty estimates that looked sound at
home gave little protection away from it. That result moved my interest from building accurate
models to knowing when clinical models can be trusted, and how to show it. In a master's in AI I
want to study evaluation and robustness under distribution shift, with the aim of research that
makes healthcare AI safe to use in settings like India's.
