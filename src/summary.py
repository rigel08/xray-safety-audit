"""Turn the result JSON files into markdown tables (results/tables.md).

    python -m src.summary

The tables in README, REPORT and MODEL_CARD are copied from this file, so no number is retyped
from a terminal.
"""
import json

from src import config

SYSTEMS = {"baseline": "Single model", "ensemble": "Ensemble (5)", "mc_dropout": "MC dropout"}
SITES = {"internal_test": "Internal test", "external_test": "External test"}


def read(name: str):
    path = config.RESULTS_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def with_ci(value, interval) -> str:
    return f"{value:.3f} ({interval[0]:.3f} to {interval[1]:.3f})"


def pct(value) -> str:
    return f"{100 * value:.1f}%"


def data_tables(summary) -> list[str]:
    rows = [[f"Internal {s}", str(v["images"]), str(v["pneumonia"]), str(v["normal"])]
            for s, v in summary["internal"].items()]
    rows += [[f"External {s}", str(v["selected_pneumonia"] + v["selected_no_finding"]),
              str(v["selected_pneumonia"]), str(v["selected_no_finding"])]
             for s, v in summary["external"].items()]
    return ["## Data", table(["Set", "Images", "Pneumonia", "Negative"], rows)]


def validation_tables(results) -> list[str]:
    out = ["## External validation (threshold from internal validation)"]
    for name, entry in results["systems"].items():
        rows = []
        for metric, label in (("auc", "ROC-AUC"), ("sensitivity", "Sensitivity"),
                              ("specificity", "Specificity"), ("ppv", "PPV"), ("npv", "NPV"),
                              ("accuracy", "Accuracy")):
            drop = entry["external_minus_internal"].get(metric)
            rows.append([label] + [with_ci(entry[s][metric], entry[s]["ci95"][metric])
                                   for s in SITES]
                        + [f"{drop['difference']:+.3f} ({drop['ci95'][0]:+.3f} to "
                           f"{drop['ci95'][1]:+.3f})" if drop else ""])
        rows.append(["Missed pneumonia / total"] + [
            f"{entry[s]['fn']} / {entry[s]['fn'] + entry[s]['tp']}" for s in SITES] + [""])
        rows.append(["False alarms / negatives"] + [
            f"{entry[s]['fp']} / {entry[s]['fp'] + entry[s]['tn']}" for s in SITES] + [""])
        v = entry["internal_val"]
        out += [f"### {SYSTEMS[name]} (flag if p >= {entry['threshold_probability']:.4f}; "
                f"validation AUC {v['auc']:.4f}, sensitivity {v['sensitivity']:.3f}, "
                f"specificity {v['specificity']:.3f})",
                table(["Metric", "Internal test", "External test", "External minus internal"],
                      rows)]
        needed = entry["descriptive_external_threshold_for_target"]
        half = entry["at_probability_0.5"]
        out.append(f"At p >= 0.5: " + "; ".join(
            f"{SITES[s].lower()} sensitivity {half[s]['sensitivity']:.3f}, specificity "
            f"{half[s]['specificity']:.3f}" for s in SITES) + ".  \n"
            f"Descriptive only: external 95% sensitivity needs p >= {needed['probability']:.2g}, "
            f"where specificity is {needed['specificity']:.3f}.")
    rows = [[str(r["seed"]), f"{r['val_auc']:.4f}", f"{r['internal_auc']:.3f}",
             f"{r['external_auc']:.3f}", f"{r['internal_sensitivity']:.3f}",
             f"{r['external_sensitivity']:.3f}", f"{r['internal_specificity']:.3f}",
             f"{r['external_specificity']:.3f}"] for r in results["per_seed"]]
    out += ["### Same recipe, five seeds",
            table(["Seed", "Val AUC", "Int AUC", "Ext AUC", "Int sens", "Ext sens", "Int spec",
                   "Ext spec"], rows)]
    rows = [[SYSTEMS[s], g, str(v["n"]), f"{v['sensitivity']:.3f}",
             f"{v['auc_vs_no_finding']:.3f}"]
            for s, groups in results["external_subgroups"].items() for g, v in groups.items()]
    out += ["### External pneumonia subgroups",
            table(["Model", "Group", "n", "Sensitivity", "AUC vs no finding"], rows)]
    rows = [[r["setting"], pct(r["prevalence"]), f"{r['ppv']:.3f}", f"{r['npv']:.3f}"]
            for r in results["ensemble_external_by_prevalence"]]
    out += ["### Ensemble external PPV and NPV by prevalence",
            table(["Setting", "Prevalence", "PPV", "NPV"], rows)]
    return out


def calibration_tables(calibration) -> list[str]:
    rows = []
    for name, entry in calibration.items():
        for site, label in SITES.items():
            for when in ("before", "after"):
                r = entry[site][when]
                rows.append([SYSTEMS[name], label,
                             "none" if when == "before" else f"T = {entry['temperature']:.2f}",
                             with_ci(r["ece"], r["ci95"]["ece"]), with_ci(r["brier"],
                             r["ci95"]["brier"]), f"{r['nll']:.3f}",
                             f"{r['mean_predicted']:.3f} vs {r['observed_rate']:.3f}"])
    return ["## Calibration",
            table(["Model", "Site", "Scaling", "ECE", "Brier", "Log loss",
                   "Mean predicted vs actual rate"], rows)]


def uncertainty_tables(results) -> list[str]:
    rows = [[SYSTEMS[s], SITES[site], f"{v['auc']:.3f}", f"{v['accuracy']:.3f}",
             f"{v['sensitivity']:.3f}", f"{v['specificity']:.3f}", f"{v['ece']:.3f}",
             f"{v['brier']:.3f}"]
            for s, sites in results["systems"].items() for site, v in sites.items()]
    out = ["## Predictors", table(["Model", "Site", "AUC", "Acc", "Sens", "Spec", "ECE", "Brier"],
                                  rows)]

    def number(x):
        return "n/a" if x is None else f"{x:.3f}"

    rows = []
    for entry in results["scores"].values():
        for site, label in SITES.items():
            r = entry[site]
            ci = r["error_detection_ci95"]
            rows.append([entry["label"], label, str(r["n_wrong"]), number(r["mean_when_correct"]),
                         number(r["mean_when_wrong"]),
                         "n/a" if ci is None else with_ci(r["error_detection_auroc"], ci)])
    out += ["## Uncertainty on right and wrong predictions",
            table(["Score", "Site", "Errors", "Mean when right", "Mean when wrong",
                   "Error-detection AUROC"], rows)]
    rows = [[e["label"], f"{e['internal_test']['mean']:.4f}", f"{e['external_test']['mean']:.4f}",
             f"{e['external_vs_internal_auroc']:.3f}"] for e in results["scores"].values()]
    out += ["## Uncertainty internal vs external",
            table(["Score", "Mean internal", "Mean external", "AUROC external vs internal"], rows)]
    rows = []
    for entry in results["scores"].values():
        for site, label in SITES.items():
            r = entry[site]["deployable_rule"]
            rows.append([entry["label"], label, f"{r['referred']} ({pct(r['referred_fraction'])})",
                         f"{r['sensitivity_on_kept']:.3f}", f"{r['specificity_on_kept']:.3f}",
                         f"{r['accuracy_on_kept']:.3f}", f"{r['system_sensitivity']:.3f}",
                         str(r["missed_pneumonia_not_referred"])])
    out += ["## Deployable referral rule (cutoff = refer 10% of internal validation)",
            table(["Score", "Site", "Referred", "Sens on kept", "Spec on kept", "Acc on kept",
                   "System sens", "Missed and not referred"], rows)]
    rows = []
    for entry in results["scores"].values():
        for site, label in SITES.items():
            need = entry[site]["descriptive_referrals_for_target"]
            kept = need["kept_only"]
            rows.append([entry["label"], label,
                         "never reached" if kept is None else
                         f"{kept['referred']} ({pct(kept['referred_fraction'])}); sens "
                         f"{kept['sensitivity_on_kept']:.3f} on {kept['positives_kept']} kept "
                         "pneumonia",
                         f"{need['system']['referred']} ({pct(need['system']['referred_fraction'])})"])
    out += ["## Referrals needed for 0.95 sensitivity (read off the curve; descriptive)",
            table(["Score", "Site", "Kept cases alone reach 0.95", "Model + radiologist reach 0.95"],
                  rows)]
    rows = [[e["label"], SITES[site], c, f"{v['accuracy']:.3f}", f"{v['sensitivity']:.3f}",
             f"{v['system_sensitivity']:.3f}"]
            for e in results["scores"].values() for site in SITES
            for c, v in e[site]["descriptive_at_coverage"].items()]
    out += ["## Selective prediction at fixed coverage",
            table(["Score", "Site", "Coverage", "Accuracy", "Sensitivity", "System sens"], rows)]
    return out


def shift_tables(results) -> list[str]:
    rows = [[r["label"], with_ci(r["auroc"], r["auroc_ci95"]), pct(r["internal_test_warned"]),
             pct(r["external_test_warned"]),
             *(f"{r['batch_auroc'][n]:.3f}" for n in ("5", "20", "50")),
             "n/a" if r["ensemble_accuracy_external_warned"] is None else
             f"{r['ensemble_accuracy_external_warned']:.3f}",
             "n/a" if r["ensemble_accuracy_external_not_warned"] is None else
             f"{r['ensemble_accuracy_external_not_warned']:.3f}"]
            for r in results["detectors"].values()]
    api = [[SITES[s], f"{v['referred']} / {v['n']} ({pct(v['referred_fraction'])})",
            str(v["kept"]), str(v["pneumonia_kept"]), str(v["missed_pneumonia_not_referred"]),
            str(v["false_alarms_not_referred"]), f"{v['specificity_on_kept']:.3f}"]
           for s, v in results["api_rule"].items()]
    return ["## Shift detection",
            table(["Detector", "AUROC (95% CI)", "Internal flagged", "External flagged",
                   "Batch 5", "Batch 20", "Batch 50", "Ext accuracy if flagged",
                   "Ext accuracy if not"], rows),
            "## API referral rule (uncertain OR unfamiliar; ensemble)",
            table(["Site", "Referred", "Kept", "Pneumonia kept", "Missed and not referred",
                   "False alarms not referred", "Spec on kept"], api)]


def adaptation_tables(results) -> list[str]:
    def spread(v, n):
        return f"{v['mean']:.3f}" if n == 1 else \
            f"{v['mean']:.3f} ({v['min']:.3f} to {v['max']:.3f})"

    rows = [[r["method"], str(r["n_labels"]), str(r["draws"]),
             *(spread(r[k], r["draws"]) for k in
               ("external_auc", "external_sensitivity", "external_specificity", "external_ece",
                "internal_auc", "internal_sensitivity", "internal_specificity")),
             f"{r['draws_meeting_sensitivity_target']} / {r['draws']}"] for r in results["rows"]]
    return ["## Adaptation (mean, with min to max across draws)",
            table(["Method", "Labels", "Draws", "Ext AUC", "Ext sens", "Ext spec", "Ext ECE",
                   "Int AUC", "Int sens", "Int spec", "Draws with ext sens >= 0.95"], rows)]


def greying_tables(results) -> list[str]:
    rows = [[system, SITES[site], condition, f"{r['auc']:.3f}", f"{r['sensitivity']:.3f}",
             f"{r['specificity']:.3f}"]
            for system, sites in results.items() for site, conditions in sites.items()
            for condition, r in conditions.items()]
    return ["## Greying the border or the centre (original models)",
            table(["Model", "Site", "Greyed", "AUC", "Sensitivity", "Specificity"], rows)]


def main():
    parts = ["# Result tables", "Generated by `python -m src.summary` from results/*.json."]
    for name, builder in (("data_summary.json", data_tables),
                          ("external_validation.json", validation_tables),
                          ("calibration.json", calibration_tables),
                          ("uncertainty.json", uncertainty_tables),
                          ("shift.json", shift_tables), ("adaptation.json", adaptation_tables),
                          ("greying_original.json", greying_tables)):
        content = read(name)
        if content is not None:
            parts += builder(content)
    (config.RESULTS_DIR / "tables.md").write_text("\n\n".join(parts) + "\n")
    print(f"Saved results/tables.md")


if __name__ == "__main__":
    main()
