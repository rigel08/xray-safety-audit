# Decisions

Presentation and demo choices. Experimental choices are in `src/config.py` and the two
pre-registration files.

| Decision | Choice and reason |
|---|---|
| Name | **SecondSite**: the whole question is what happens at a second site. The folder and repository keep their old name. |
| Headline | The AUC drop (0.991 to 0.682), with calibration, subgroup and fragility findings. Shortcut learning is not claimed, because it was not demonstrated. |
| Verdict labels | Fail / Concern / Partial / Inconclusive in the summary table are the author's plain-language judgement, not pre-registered thresholds. |
| Demo framework | Gradio. Local only, analytics off. |
| Demo examples | Three random test images per source and class, fixed seed, so none is hand-picked. Images are read from the local data folder and not copied into the repository. |
| Demo model | The original full-image ensemble. Neither retraining showed an improvement. |
| Grad-CAM | Closed form for the pneumonia log-odds (identical to autograd Grad-CAM for this architecture, tested), averaged over the five models. |
| Attention flag | Outside-lung share above the 95th percentile of internal validation, matching the shift warning's rule. Reported as exploratory and, on these data, not predictive of errors. |
| Unchecked images | A failed or missing lung mask, or an empty map, shows "not checked", never "clear". |
| Docs | Detail lives in `docs/`; the README stays short. |
