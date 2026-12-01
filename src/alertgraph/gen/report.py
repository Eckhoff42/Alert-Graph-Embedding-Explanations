"""Markdown report for a training run, in the shape of the build report."""

from __future__ import annotations

from pathlib import Path

SPACE_TITLES = {
    "trained": "Trained GEN",
    "untrained": "Untrained GEN (random weights)",
    "meanpool": "Mean-pooled node features",
}

# Tables read trained-first, whatever order the spaces arrive in. `report.json`
# is written with sorted keys, so rendering from a reloaded report would
# otherwise put the baselines above the model they are baselines for.
SPACE_ORDER = ("trained", "untrained", "meanpool")


def _ordered(spaces: dict) -> list[tuple[str, dict]]:
    known = [(name, spaces[name]) for name in SPACE_ORDER if name in spaces]
    extra = [(name, s) for name, s in sorted(spaces.items()) if name not in SPACE_ORDER]
    return known + extra


def _num(value, digits: int = 4) -> str:
    if value is None:
        return "-"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    return "n/a" if value != value else f"{value:.{digits}f}"


# A class needs this many *other* held-out graphs before its mAP is a
# measurement rather than the rank of a single graph.
MEASURABLE = 10


def _split_by_size(per_class: dict) -> tuple[dict, dict]:
    """Classes big enough for retrieval to mean something, and the rest."""
    big, small = {}, {}
    for cls, entry in per_class.items():
        n = entry.get("n_relevant") or 0
        if n >= MEASURABLE:
            big[cls] = entry
        elif n >= 1:
            small[cls] = entry
    return big, small


def _macro_map(entries: dict) -> float:
    values = [e["map"] for e in entries.values() if e.get("map") is not None]
    return sum(values) / len(values) if values else float("nan")


def _table(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def _gallery_section(report: dict, spaces: dict) -> list[str]:
    """The operational question: does an incoming graph land on its own kind?

    Rendered above the fold section, so it cannot lean on anything that section
    explains -- it names the corpus and the files inline instead.
    """
    trained = spaces.get("trained", {})
    gallery = trained.get("gallery") or {}
    if not gallery.get("available"):
        return []

    lines: list[str] = ["## Matching against the training corpus", ""]

    corpus = report.get("dataset", {}).get("gallery") or {}
    scenarios = report.get("scenarios") or {}
    trained_on = scenarios.get("train") or []
    where = f" from {', '.join(f'`{s}`' for s in trained_on)}" if trained_on else ""
    lines.append(
        f"This is what the model is for. Every held-out graph is embedded and looked "
        f"up against the **{gallery['n_reference']:,} labelled training graphs**{where} "
        f"— {gallery['n_reference_attacks']:,} of them attacks across "
        f"{len(gallery['gallery_attack_classes'])} classes — and answered by what its "
        f"neighbours there are known to be. At inference there is no held-out split to "
        f"compare against; there is the corpus you already have and one incoming graph."
    )
    lines.append("")

    if gallery.get("split_kind") != "by_scenario":
        lines.append(
            "> **These numbers are flattered by the split.** This run split by graph, so "
            "the training corpus holds graphs from the same scenario files as the "
            "queries — often the same incident minutes apart, sharing hosts, addresses "
            "and users. A nearest neighbour found that way is a near-duplicate, not a "
            "recognition. Re-run with `--holdout-scenario` for the honest version."
        )
        lines.append("")

    lines.append(_table(
        ["embedding space", "mAP (training corpus)", "P@1 (training corpus)",
         "1-NN attack macro-F1", "macro per-class det AP", "core-attack det AP"],
        [[SPACE_TITLES.get(name, name),
          _num((space.get("gallery", {}).get("retrieval") or {}).get("macro_map")),
          _num((space.get("gallery", {}).get("retrieval") or {}).get("macro_p_at_1")),
          _num((space.get("gallery", {}).get("knn") or {}).get("attack_macro_f1")),
          _num((space.get("gallery", {}).get("detection") or {}).get(
              "macro_average_precision")),
          _num((space.get("gallery", {}).get("detection") or {}).get(
              "macro_average_precision_subset"))]
         for name, space in _ordered(spaces)],
    ))
    lines.append("")
    core_classes = (gallery.get("detection") or {}).get("subset_classes") or []
    lines.append(
        "`mAP` and `P@1` rank the whole corpus for each held-out attack graph. "
        "`1-NN attack macro-F1` scores the lookup as the classifier it would actually "
        "be, over the attack classes only — plain macro-F1 is inflated by a benign "
        "class that is right for free. `macro per-class det AP` averages one detector "
        "per attack class, each scoring every held-out graph by its distance to the "
        "nearest known member of that class. **`core-attack det AP` is the main "
        "evaluation metric**: the same per-class detector average, but restricted to "
        + (", ".join(f"`{c}`" for c in core_classes) if core_classes else "the core classes")
        + " — the attacks an operator actually cares about catching, rather than the "
        "high-volume scanning/cracking noise that otherwise dominates the average "
        "above. Scored at a minimum of 1 held-out graph per class rather than "
        f"{(gallery.get('detection') or {}).get('min_support', 5)}, since most of "
        "these classes have only 2-9 held-out examples to begin with."
    )
    lines.append("")

    missing = gallery.get("classes_missing_from_gallery") or []
    if missing:
        lines.append(
            f"**Not findable at all:** {', '.join(f'`{c}`' for c in missing)} — these "
            "classes appear in the held-out split but nowhere in the training corpus, "
            "so no lookup can return them. They are excluded from every average above "
            "rather than scored as zero."
        )
        lines.append("")

    # -- per class -----------------------------------------------------
    retrieval = (gallery.get("retrieval") or {}).get("per_class") or {}
    knn = gallery.get("knn") or {}
    knn_classes = (knn.get("per_class") or {})
    detection = (gallery.get("detection") or {}).get("per_class") or {}
    if retrieval:
        rows = []
        for cls in sorted(retrieval):
            entry = retrieval[cls]
            k = knn_classes.get(cls, {})
            d = detection.get(cls, {})
            rows.append([
                cls,
                entry.get("n_queries"),
                entry.get("n_gallery"),
                _num(entry.get("p_at_1"), 3),
                _num(entry.get("map"), 3),
                _num(k.get("recall"), 3),
                _num(k.get("precision"), 3),
                _num(d.get("average_precision"), 3),
                _num(d.get("base_rate"), 4),
                (_num(d.get("lift_over_base_rate"), 1) + "x")
                if d.get("scored") else "-",
            ])
        lines.append(_table(
            ["class", "held-out graphs", "in the corpus", "P@1", "mAP",
             "1-NN recall", "1-NN precision", "det AP", "base rate", "lift"],
            rows,
        ))
        lines.append("")
        lines.append(
            "**`1-NN precision` is the column that answers the question.** It is the "
            "share of held-out graphs whose nearest training graph was of this class "
            "that really were of this class — an incoming graph that lands on a known "
            "reverse shell, how often is it one? `1-NN recall` is the same lookup read "
            "the other way and is identical to `P@1` by construction. `lift` is "
            "`det AP / base rate`; below 1.0x the detector is worse than guessing at "
            f"the class's prevalence, and classes with fewer than "
            f"{(gallery.get('detection') or {}).get('min_support', 5)} held-out graphs "
            "are left unscored because their AP is the rank of one or two graphs."
        )
        lines.append("")

    # -- the detector's two k's ----------------------------------------
    variants = knn.get("variants") or {}
    if len(variants) > 1:
        lines.append(_table(
            ["classifier", "accuracy", "macro-F1", "attack macro-F1"],
            [[f"{key.removeprefix('knn')} nearest training graph"
              + ("s" if key != "knn1" else "")
              + ("  ← reported above" if key == knn.get("best_k") else ""),
              _num(v.get("accuracy")), _num(v.get("macro_f1")),
              _num(v.get("attack_macro_f1"))]
             for key, v in variants.items()],
        ))
        lines.append("")
        lines.append(
            "A single nearest neighbour is decided by one training graph; the "
            "5-nearest vote is the standard way to take that noise out. Every space "
            "reports both and headlines whichever scored better for it, so the "
            "headline row above can be comparing a 1-NN against a 5-NN — read this "
            "table when two spaces are close."
        )
        lines.append("")

    # -- per held-out scenario -----------------------------------------
    per_scenario = trained.get("per_scenario") or {}
    scoped = {k: v for k, v in per_scenario.items() if (v.get("gallery") or {}).get("available")}
    if scoped:
        lines.append("### Each held-out file, against the whole corpus")
        lines.append("")
        lines.append(
            "Queries narrow to one file at a time; the corpus stays whole. That is the "
            "asymmetry inference actually has — you do not get to restrict what you "
            "already know to the estate the alert came from — and it is why these rows "
            "differ from the same-file-only ones further down."
        )
        lines.append("")
        lines.append(_table(
            ["scenario", "graphs", "attacks", "mAP", "P@1", "1-NN attack F1",
             "macro det AP"],
            [[name, f"{e['n_graphs']:,}", f"{e['n_attacks']:,}",
              _num(((e.get("gallery") or {}).get("retrieval") or {}).get("macro_map"), 3),
              _num(((e.get("gallery") or {}).get("retrieval") or {}).get("macro_p_at_1"), 3),
              _num(((e.get("gallery") or {}).get("knn") or {}).get("attack_macro_f1"), 3),
              _num(((e.get("gallery") or {}).get("detection") or {}).get(
                  "macro_average_precision"), 3)]
             for name, e in scoped.items()],
        ))
        lines.append("")
    return lines


def _core_neighbors_section(spaces: dict) -> list[str]:
    """For each held-out core-attack graph, which known attack it landed on.

    The `core-attack det AP` above says how well-separated these classes are in
    aggregate; this names names, one row per graph, so a reader can check the
    metric against the actual lookups an analyst would see.
    """
    trained = spaces.get("trained", {})
    rows = trained.get("core_neighbors") or []
    if not rows:
        return []

    lines: list[str] = ["## Each core-attack graph against its nearest known attack", ""]
    lines.append(
        "Benign is dropped from the corpus entirely for this lookup, so every row "
        "answers \"of the attacks the model knows, which is this most like\" -- not "
        "whether the graph looks attack-shaped at all, which `core-attack det AP` "
        "above already covers."
    )
    lines.append("")
    lines.append(_table(
        ["class", "held-out graph", "nearest known attack", "distance", "match"],
        [[r["query_label"],
          f"{r['query_scenario']} #{r['query_graph_id']}",
          f"{r['nearest_label']} ({r['nearest_scenario']} #{r['nearest_graph_id']})",
          _num(r["distance"], 3),
          "✓" if r["correct"] else "✗"]
         for r in rows],
    ))
    lines.append("")
    n_correct = sum(1 for r in rows if r["correct"])
    lines.append(f"{n_correct} of {len(rows)} land on a training graph of their own class.")
    lines.append("")
    return lines


def render(report: dict, *, plots: dict[str, Path] | None = None) -> str:
    plots = plots or {}
    spaces = report["spaces"]
    trained = spaces.get("trained", {})
    lines: list[str] = []

    lines.append(f"# Graph embedding network — {report['run_name']}")
    lines.append("")
    lines.append(
        "Trained so that **two graphs of the same attack class are similar** and "
        "**benign/attack and cross-attack pairs are dissimilar**. Benign graphs are "
        "never paired with each other in either direction: benign traffic is not one "
        "phenomenon, and at ~98% of the corpus it would dominate the loss if it were "
        "treated as one."
    )
    lines.append("")

    # -- what it was trained on -------------------------------------------
    data = report["dataset"]
    lines.append("## Dataset")
    lines.append("")
    sources = data.get("sources") or [data["source"]]
    lines.append(_table(
        ["field", "value"],
        [["source", ", ".join(f"`{s}`" for s in sources)
          if len(sources) <= 2 else f"{len(sources)} build runs (listed below)"],
         ["preset", data.get("preset")],
         ["node schema fingerprint", f"`{data.get('fingerprint')}`"],
         ["node / edge feature dim", f"{data['node_dim']} / {data['edge_dim']}"],
         ["graphs used", f"{data['n_graphs']:,} (benign capped at {data['max_benign']:,})"],
         ["train / val / test", " / ".join(f"{n:,}" for n in data['split_sizes'])],
         ["classes held out of training", ", ".join(data["unseen_classes"]) or "none"],
         ["classes excluded entirely", ", ".join(data.get("excluded_classes") or []) or "none"]],
    ))
    lines.append("")
    lines.append(_table(
        ["class", "total", "train", "val", "test"],
        [[cls, counts["total"], counts["train"], counts["val"], counts["test"]]
         for cls, counts in data["class_split_counts"].items()],
    ))
    lines.append("")
    scenarios = report.get("scenarios") or {}
    if scenarios:
        lines.append("")
        lines.append("### The fold: which files trained, which were kept back")
        lines.append("")
        lines.append(
            "Test is not a random slice of the pooled graphs -- it is "
            f"**{len(scenarios['holdout'])} whole scenario file(s)** that training never "
            "touched. That is the harder question, and the one worth asking. A random "
            "split by graph puts graphs from the same file on both sides of the line, "
            "and graphs from one file share hosts, IP ranges and users, so a model can "
            "score well by recognising the estate rather than the activity. Holding "
            "whole files back removes that route: at test time every host, every "
            "address and every user is one the model has never seen."
        )
        lines.append("")
        per = scenarios["per_scenario"]
        lines.append(_table(
            ["scenario", "role", "graphs", "benign", "attacks", "attack classes"],
            [[name,
              "**held out**" if entry["role"] == "test" else "train + val",
              f"{entry['n_graphs']:,}", f"{entry['n_benign']:,}",
              f"{entry['n_attacks']:,}",
              ", ".join(entry["attack_classes"]) or "-"]
             for name, entry in per.items()],
        ))
        lines.append("")
        lines.append(
            "Train and validation both come from the training files, so the validation "
            "pair AUC is a checkpoint-selection signal and nothing more. Every number "
            "in *Results* below is measured on the held-out files."
        )
        lines.append("")

        training_pairs = scenarios.get("training_pairs", {})
        counts = training_pairs.get("counts", {})
        total = sum(counts.values())
        if total:
            lines.append("### Pairs within a file and across files")
            lines.append("")
            lines.append(_table(
                ["pair origin", "pairs drawn", "share"],
                [[origin.replace("_", " "), f"{n:,}", f"{n / total:.1%}"]
                 for origin, n in sorted(counts.items())],
            ))
            lines.append("")
            requested = training_pairs.get("p_cross_scenario_requested")
            lines.append(
                "Both kinds are trained on, and they ask different questions. Two graphs "
                "from **the same file** may be linked by a shared IP or hostname, so a "
                "same-file pair on its own measures how well the model recognises one "
                "estate. Two graphs from **different files** share none of that -- "
                "different organisations, different addresses, different users -- so a "
                "cross-file pair can only be answered from the shape and content of the "
                "alerts themselves."
                + (f" The sampler was asked for {requested:.0%} cross-file; the table is "
                   "what it actually drew, which differs wherever an attack class lives "
                   "in only one file and the draw had to fall back."
                   if requested is not None else "")
            )
            multi = training_pairs.get("classes_in_multiple_files")
            if multi is not None:
                lines.append("")
                lines.append(
                    f"Attack classes present in more than one training file, and so able "
                    f"to form a cross-file positive at all: "
                    + (", ".join(f"`{c}`" for c in multi) or "none") + "."
                )
            lines.append("")

    lines.append(
        f"Training pairs are drawn 50/50 positive/negative; negatives are "
        f"{report['config']['pairs']['p_benign_negative']:.0%} benign-vs-attack and the "
        f"rest attack-vs-other-attack. Positive classes are sampled uniformly, so "
        f"the small classes are not drowned by the large ones."
    )
    lines.append("")

    # -- headline ----------------------------------------------------------
    lines.append("## Results")
    lines.append("")
    lines.append(
        "Each row is a different embedding space put through identical metric code. "
        "The baselines are the point of the table: with a median graph size of "
        f"{data.get('median_nodes', '?')} nodes, mean-pooled node features are a "
        "serious competitor, and a trained model that does not beat them has not "
        "earned its propagation layers."
    )
    lines.append("")
    lines.append(_table(
        ["embedding space", "pair AUC", "mAP (held-out split)", "P@1 (held-out split)",
         "detection AP", "1-NN macro-F1 (held-out split)", "attack silhouette"],
        [[SPACE_TITLES.get(name, name),
          _num(space["pairs"].get("auc_all")),
          _num(space["retrieval"].get("macro_map")),
          _num(space["retrieval"].get("macro_p_at_1")),
          _num(space["detection"].get("average_precision")),
          _num(space["knn"].get("macro_f1")),
          _num(space["geometry"].get("attack_silhouette"))]
         for name, space in _ordered(spaces)],
    ))
    lines.append("")
    lines.append(
        "`pair AUC` is the held-out form of the training objective. The two "
        "`held-out split` columns retrieve **within the test split** — they say "
        "whether the held-out classes are internally tight, which is a property of "
        "the geometry, not of the lookup the model exists to do. The section below "
        "asks the operational question instead. `detection AP` is average precision "
        "for attack-vs-benign scored by distance to the nearest known attack in the "
        "training corpus — the honest number at this class imbalance, and the only "
        "one of the corpus-referenced metrics with enough positives to be steady."
    )
    lines.append("")

    # The macro average treats a class of 2 exactly like a class of 331, and on
    # this corpus most classes are the former. Splitting the average is not a
    # softer way of reading a bad result -- it can go either way, and on these
    # folds it usually goes both ways at once.
    big, small = _split_by_size(trained.get("retrieval", {}).get("per_class", {}))
    if big and small:
        lines.append("#### The held-out-split macro average, split by how much "
                     "there was to find")
        lines.append("")
        lines.append(_table(
            ["embedding space",
             f"mAP, classes with ≥{MEASURABLE} to find",
             f"mAP, classes with <{MEASURABLE}",
             "mAP (all)"],
            [[SPACE_TITLES.get(name, name),
              _num(_macro_map(_split_by_size(space["retrieval"].get("per_class", {}))[0])),
              _num(_macro_map(_split_by_size(space["retrieval"].get("per_class", {}))[1])),
              _num(space["retrieval"].get("macro_map"))]
             for name, space in _ordered(spaces)],
        ))
        lines.append("")
        lines.append(
            f"Classes carrying the left column: {', '.join(f'`{c}`' for c in sorted(big))} "
            f"({', '.join(str(e['n_queries']) for c, e in sorted(big.items()))} held-out graphs). "
            f"Carrying the middle: {', '.join(f'`{c}`' for c in sorted(small))} "
            f"({', '.join(str(e['n_queries']) for c, e in sorted(small.items()))})."
        )
        lines.append("")
        lines.append(
            "A class with two held-out graphs has an mAP that is just the rank of one "
            "other graph, and two graphs of the same rare attack in this corpus are "
            "usually near-duplicates -- same scenario, same alert pattern minutes "
            "apart -- so raw node features retrieve them trivially and a learned space "
            "that warps the geometry breaks that. The right-hand column is the "
            "headline above and weights those classes equally with the large ones. "
            "Read all three, and do not let either extreme stand in for the whole."
        )
        lines.append("")

    verdict = report.get("verdict")
    if verdict:
        lines.append(f"> **{verdict['headline']}**")
        lines.append(">")
        for line in verdict["detail"]:
            lines.append(f"> {line}")
        lines.append("")

    # -- the operational question ------------------------------------------
    lines += _gallery_section(report, spaces)
    lines += _core_neighbors_section(spaces)

    # -- objective ---------------------------------------------------------
    if trained.get("pairs"):
        pairs = trained["pairs"]
        lines.append("### Does the objective hold on held-out pairs?")
        lines.append("")
        rows = [
            ["all test pairs", _num(pairs.get("auc_all")), pairs.get("n_pairs")],
            ["positives vs benign-attack negatives", _num(pairs.get("auc_vs_benign_attack")),
             pairs.get("n_benign_attack")],
            ["positives vs attack-attack negatives", _num(pairs.get("auc_vs_attack_attack")),
             pairs.get("n_attack_attack")],
        ]
        if pairs.get("n_same_file") or pairs.get("n_cross_file"):
            rows += [
                ["both graphs from the same file", _num(pairs.get("auc_same_file")),
                 pairs.get("n_same_file")],
                ["the two graphs from different files", _num(pairs.get("auc_cross_file")),
                 pairs.get("n_cross_file")],
            ]
        lines.append(_table(["pair set", "AUC", "n"], rows))
        lines.append("")
        lines.append(
            f"Mean distance: **{_num(pairs.get('mean_dist_positive'), 3)}** within an "
            f"attack class, **{_num(pairs.get('mean_dist_negative'), 3)}** across labels. "
            "The attack-vs-attack row is the one that shows whether the classes stayed "
            "distinct rather than collapsing into a single 'not benign' blob."
        )
        if pairs.get("n_cross_file"):
            lines.append("")
            lines.append(
                "The last two rows are the same question asked of pairs drawn inside one "
                "held-out file and of pairs drawn across two. Read them against each "
                "other: similar numbers mean the model is keyed on the activity, while a "
                "clean same-file row beside a muddy cross-file one means it is keyed on "
                "the estate and will not carry to a network it has not seen."
            )
        lines.append("")

    # -- per held-out scenario ---------------------------------------------
    per_scenario = trained.get("per_scenario") or {}
    if per_scenario:
        rival = spaces.get("meanpool", {}).get("per_scenario", {})
        lines.append("### Each held-out scenario on its own")
        lines.append("")
        lines.append(
            "Every number so far pools the held-out files and scores them together, "
            "which lets a query be answered by another graph from its own file. These "
            "rows restrict both the query and the gallery to one scenario at a time. "
            "The spread between them is itself the finding: it says how much the result "
            "depends on which estate you happen to be looking at."
        )
        lines.append("")
        lines.append(_table(
            ["scenario", "graphs", "attacks", "macro mAP", "macro P@1", "detection AP",
             "det AP (mean-pool)", "attack classes"],
            [[name, f"{e['n_graphs']:,}", f"{e['n_attacks']:,}",
              _num(e.get("retrieval", {}).get("macro_map"), 3),
              _num(e.get("retrieval", {}).get("macro_p_at_1"), 3),
              _num(e.get("detection", {}).get("average_precision"), 3),
              _num(rival.get(name, {}).get("detection", {}).get("average_precision"), 3),
              len(e.get("classes", []))]
             for name, e in per_scenario.items()],
        ))
        lines.append("")

    # -- per class ---------------------------------------------------------
    per_class = trained.get("retrieval", {}).get("per_class", {})
    if per_class:
        rival = spaces.get("meanpool", {}).get("retrieval", {}).get("per_class", {})
        lines.append("### Retrieval within the held-out split (a geometry diagnostic)")
        lines.append("")
        lines.append(
            "The gallery here is the held-out split itself, not the training corpus: "
            "each attack graph is ranked against the other held-out graphs. Read it "
            "as a description of the space's shape, not as a result — a split whose "
            "classes cluster tightly among themselves can still fail to land on the "
            "training graphs of the same class, and that failure is the one that "
            "matters. The training-corpus table above is the operational one."
        )
        lines.append("")
        lines.append(_table(
            ["class", "test graphs", "retrievable", "P@1", "P@5", "mAP",
             "mAP (mean-pool)"],
            [[cls, entry.get("n_queries"), entry.get("n_relevant"),
              _num(entry.get("p_at_1"), 3), _num(entry.get("p_at_5"), 3),
              _num(entry.get("map"), 3),
              _num(rival.get(cls, {}).get("map"), 3)]
             for cls, entry in sorted(per_class.items())],
        ))
        lines.append("")
        lines.append(
            "`retrievable` is how many other graphs of that class exist in the test "
            "split — not in the training corpus, which is why these mAPs are not "
            "comparable with the ones above. A class with 0 has nothing to find and is "
            "excluded from the macro averages. The last column is the mean-pooling "
            "baseline on the same "
            "queries — read it against `mAP`, not against `P@1`, since a baseline can "
            "get the single nearest neighbour right while ordering everything after it "
            "badly."
        )
        lines.append("")

    # -- detection ---------------------------------------------------------
    detection = trained.get("detection", {})
    if detection.get("available"):
        lines.append("### Attack detection: is it an attack at all?")
        lines.append("")
        lines.append(
            "The binary collapse of the per-class detectors above — one score, "
            "attack-or-not, from the distance to the nearest known attack of any "
            "class. It is kept beside them because it is the only corpus-referenced "
            "number here with hundreds of positives rather than a handful."
        )
        lines.append("")
        lines.append(_table(
            ["detector", "ROC AUC", "average precision", "lift over base rate"],
            [[f"mean distance to the {k.removeprefix('knn')} nearest known "
              + ("attack" if k == "knn1" else "attacks")
              + ("  ← reported above" if k == detection.get("best_k") else ""),
              _num(v["roc_auc"]), _num(v["average_precision"]),
              _num(v["lift_over_base_rate"], 2) + "x"]
             for k, v in detection.get("variants", {}).items()],
        ))
        lines.append("")
        gallery_detection = (trained.get("gallery") or {}).get("detection") or {}
        if gallery_detection.get("classes_scored"):
            rates = ", ".join(
                f"`{c}` {gallery_detection['per_class'][c]['base_rate']:.2%}"
                for c in gallery_detection["classes_scored"])
            lines.append(
                f"Base rates differ by two orders of magnitude between the two "
                f"framings: any attack is {detection['base_rate']:.1%} of the held-out "
                f"split, while the individual classes are {rates}. An average precision "
                "means something different against each, which is why the per-class "
                "table reports lift beside it."
            )
            lines.append("")
        lines.append(
            f"Attacks are {detection['base_rate']:.1%} of the test split, scored against "
            f"{detection['n_reference_attacks']:,} attack graphs from train. A "
            "single-nearest-neighbour score is decided by one reference graph, so the "
            "5-nearest mean is reported beside it; the same choice is applied to every "
            "space in the comparison."
        )
        lines.append("")

    # -- unseen ------------------------------------------------------------
    unseen = trained.get("unseen", {})
    if unseen:
        lines.append("### Classes the model never trained on")
        lines.append("")
        lines.append(_table(
            ["class", "n", "dist to nearest attack", "dist to nearest benign", "lands with attacks", "nearest class"],
            [[cls, e["n"], _num(e["mean_dist_nearest_attack"], 3),
              _num(e["mean_dist_nearest_benign"], 3),
              "yes" if e["closer_to_attack"] else "no",
              ", ".join(sorted(set(e["nearest_attack_class"])))]
             for cls, e in sorted(unseen.items())],
        ))
        lines.append("")
        lines.append(
            "These classes had too few graphs to split, so they sit entirely in test. "
            "With one or two graphs each this is an anecdote, not a measurement, but "
            "it costs nothing and says whether an unfamiliar attack lands near the "
            "known attacks or out in the benign cloud."
        )
        lines.append("")

    # -- training ----------------------------------------------------------
    training = report.get("training", {})
    if training:
        lines.append("### Training")
        lines.append("")
        if training.get("checkpoint_step") is not None:
            # A `save_every` checkpoint: everything above is these weights, not
            # the best ones the table below describes.
            lines.append(
                f"These are the weights saved at step {training['checkpoint_step']:,} "
                f"of `{training.get('checkpoint_of', '?')}`, not its best checkpoint."
                + (f" Validation pair AUC at that step: {_num(training['checkpoint_val_auc'])}."
                   if training.get("checkpoint_val_auc") is not None else ""))
            lines.append("")
        lines.append(_table(
            ["field", "value"],
            [["steps", training["n_steps"]],
             ["best validation pair AUC", _num(training["best_val_auc"])],
             ["at step", training["best_step"]],
             ["wall clock", f"{training['elapsed_s']:.1f}s on {training['n_threads']} CPU threads"],
             ["parameters", f"{training['n_parameters']:,}"]],
        ))
        lines.append("")

    # -- plots -------------------------------------------------------------
    if plots:
        lines.append("## Figures")
        lines.append("")
        captions = {
            "pair_distance_hist": "Positive and negative test pair distances. If these "
                                  "overlap, nothing above means anything.",
            "pair_distance_by_origin": "The same distances, split by whether the pair's "
                                       "two graphs came from one scenario file or from "
                                       "two. The right panel is the honest one.",
            "scenario_metrics": "Detection and retrieval recomputed inside each held-out "
                                "scenario alone, against the mean-pooling baseline.",
            "pca_embeddings": "PCA of the test embeddings. Benign is grey and is expected "
                              "to be diffuse — it was never asked to cluster.",
            "training_curves": "Loss, the two similarity means, and validation pair AUC.",
            "class_distance_matrix": "Mean distance between every pair of classes.",
            "confusion_1nn": "1-NN leave-one-out confusion within the held-out "
                             "split, row-normalised. A diagnostic of the split's own "
                             "geometry — the training-corpus one below is the lookup "
                             "the model exists to do.",
            "gallery_confusion": "What each held-out graph is labelled by its nearest "
                                 "neighbours in the training corpus, row-normalised.",
            "gallery_detection_ap": "One detector per known attack class, scored over "
                                    "every held-out graph. The red tick is that "
                                    "class's base rate; a bar short of it is a "
                                    "detector doing worse than the prevalence.",
        }
        for key in ("gallery_confusion", "gallery_detection_ap",
                    "pair_distance_hist", "pair_distance_by_origin", "scenario_metrics",
                    "pca_embeddings", "training_curves",
                    "class_distance_matrix", "confusion_1nn"):
            if key in plots:
                lines.append(f"### {key.replace('_', ' ')}")
                lines.append("")
                lines.append(captions.get(key, ""))
                lines.append("")
                lines.append(f"![{key}](plots/{Path(plots[key]).name})")
                lines.append("")

    lines.append("## Reproducing")
    lines.append("")
    lines.append("```bash")
    lines.append(report["command"])
    lines.append("```")
    lines.append("")
    lines.append(
        "Models are only comparable within one node schema fingerprint. To train "
        "across scenarios, first fit a shared schema "
        "(`alertgraph fit-schema ... -o schema.json`) and rebuild each run with "
        "`--node-schema schema.json`."
    )
    lines.append("")
    return "\n".join(lines)
