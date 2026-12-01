"""Planted unrelated alerts: does the greedy search delete the ones that matter?

The greedy walk (`search.py`) finds deletions that carry a graph out of its
class, but nothing says which alerts *should* have gone. This plants a ground
truth. Take a training attack graph A that sits inside its own class's kNN
region, and a benign graph B. Link them into one graph C = merge(A, B) with
two edges from A to B, and keep C only if it is still inside A's region. B's
alerts are known to have nothing to do with the attack, so a search that has
learnt the class should take its deletions from A and leave B alone.

A keeps its node ids and B's follow, so every edge -- the two links included --
still runs from a lower id to a higher one, and C is a DAG that
`apply_deletions` can rewire like any graph the builder emitted. Each link
carries a copy of a randomly chosen edge of B, so it looks like a real edge and
its features come from the side that is unrelated to the attack.

A is a training graph, so it is in the corpus the regions were drawn around.
Both the selection and every walk leave its own row out (`exclude_row`): a graph
is always inside a region it helped draw.

The baseline is a random walk over the same merge: the same legal deletions,
the same budget and the same stop past the fringe, but each deletion drawn
uniformly from the legal ones. It is run `n_random` times, each run with its
own generator seeded (seed, run), and the summary compares the greedy walks
with the runs' mean and spread.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from .config import BENIGN
from .data import EncodedGraph
from .explain import ExplainSession, Subject, apply_deletions, enumerate_edits
from .search import (
    DEFAULT_MAX_FRAC,
    DEFAULT_MIN_NODES,
    STOPS,
    _budget_reason,
    _finite,
    _median,
    deletion_budget,
    greedy_walk,
    load_subjects,
)

DEFAULT_DRAWS = 5
DEFAULT_RANDOM = 10
DEFAULT_BENIGN_NODES = 3
N_LINKS = 2
LINK = "copy of a random edge of B"


def training_inside(session: ExplainSession) -> list[dict]:
    """Training attack graphs inside their own kNN region, leave-one-out."""
    hoods = session.neighbourhoods
    corpus = session.corpus
    out = []
    for row in range(len(corpus.labels)):
        label = str(corpus.labels[row])
        if label == BENIGN or label not in hoods.regions:
            continue
        ratio = float(hoods.ratios(corpus.embeddings[row:row + 1], exclude_row=row)[
            0, hoods.classes.index(label)])
        if ratio <= 1.0:
            out.append({"row": row, "scenario": str(corpus.scenarios[row]),
                        "graph_id": int(corpus.graph_ids[row]), "label": label,
                        "stored_ratio": ratio})
    return out


def merge(a: Subject, b: Subject, rng: np.random.Generator,
          n_links: int = N_LINKS) -> tuple[Subject, list[dict]]:
    """C = merge(A, B): A's ids first, B's after, and `n_links` edges A -> B.

    The links join distinct alerts of A to distinct alerts of B where both
    graphs have enough of them. Each copies the raw attribute row of a random
    edge of B; `ExplainSession.embed` standardises it like any other.
    """
    ga, gb = a.encoded, b.encoded
    if gb.n_edges == 0:
        raise ValueError("B has no edge to copy a link's features from")
    na, nb = ga.n_nodes, gb.n_nodes
    from_a = rng.choice(na, n_links, replace=na < n_links)
    to_b = rng.choice(nb, n_links, replace=nb < n_links)
    copied = rng.integers(gb.n_edges, size=n_links)
    links, rows = [], []
    for u, v, e in zip(from_a.tolist(), to_b.tolist(), copied.tolist()):
        if any(link["src"] == u and link["dst"] == na + v for link in links):
            continue  # only possible when one side has a single alert
        # `copied` names B's edge in C's ids, for anyone retracing a link.
        links.append({"src": int(u), "dst": int(na + v),
                      "copied": [int(gb.src[e]) + na, int(gb.dst[e]) + na]})
        rows.append(gb.edge_attr[e])

    encoded = EncodedGraph(
        x=np.concatenate([ga.x, gb.x]),
        edge_attr=np.concatenate([ga.edge_attr, gb.edge_attr, np.stack(rows)]).astype(np.float32),
        src=np.concatenate([ga.src, gb.src + na,
                            np.asarray([link["src"] for link in links], np.int64)]),
        dst=np.concatenate([ga.dst, gb.dst + na,
                            np.asarray([link["dst"] for link in links], np.int64)]),
        y=ga.y,
        graph_id=ga.graph_id,
        scenario=ga.scenario,
    )
    nodes = ([{**node, "origin": "A"} for node in a.nodes]
             + [{**node, "node": node["node"] + na, "origin": "B"} for node in b.nodes])
    edges = ([{**edge, "origin": "A"} for edge in a.edges]
             + [{**edge, "src": edge["src"] + na, "dst": edge["dst"] + na, "origin": "B"}
                for edge in b.edges]
             + [{"src": link["src"], "dst": link["dst"], "origin": "link"} for link in links])
    return Subject(a.scenario, a.graph_id, a.label, encoded, nodes, edges), links


def _origin_counts(steps: list[dict]) -> tuple[int, int]:
    n_a = sum(step["origin"] == "A" for step in steps)
    return n_a, len(steps) - n_a


def random_walks(session: ExplainSession, subject: Subject, n_a: int,
                 rngs: list[np.random.Generator], *, max_frac: float = DEFAULT_MAX_FRAC,
                 min_nodes: int = DEFAULT_MIN_NODES, exclude_row: int | None = None) -> list[dict]:
    """One random walk per generator over `subject`, stopping where `greedy_walk` would.

    The walks go in lockstep so each step embeds every live walk's graph in one
    pass. `origins` spells each path by where its deletions came from, A or B,
    in the order of `deleted`.
    """
    hoods = session.neighbourhoods
    own = hoods.classes.index(subject.label)
    tol = hoods.tol
    graph = subject.encoded
    n0 = graph.n_nodes
    budget = deletion_budget(n0, max_frac, min_nodes)
    start = float(hoods.ratios(session.embed([graph]), exclude_row)[0, own])
    walks = [{"deleted": [], "ratio": start, "radius": 0 if start > 1.0 else None, "stop": None}
             for _ in rngs]
    while True:
        live = []
        for walk, rng in zip(walks, rngs):
            if walk["stop"]:
                continue
            if walk["ratio"] > 1.0 + tol:
                walk["stop"] = "exit_fringe"
            elif len(walk["deleted"]) >= budget:
                walk["stop"] = _budget_reason(len(walk["deleted"]), n0, min_nodes)
            elif not (edits := enumerate_edits(graph, walk["deleted"])):
                walk["stop"] = "exhausted"
            else:
                walk["deleted"].append(edits[int(rng.integers(len(edits)))].node)
                live.append(walk)
        if not live:
            break
        ratios = hoods.ratios(session.embed([apply_deletions(graph, w["deleted"]) for w in live]),
                              exclude_row)[:, own]
        for walk, ratio in zip(live, ratios.tolist()):
            walk["ratio"] = ratio
            if walk["radius"] is None and ratio > 1.0:
                walk["radius"] = len(walk["deleted"])

    out = []
    for walk in walks:
        origins = "".join("A" if node < n_a else "B" for node in walk["deleted"])
        out.append({
            "deleted": walk["deleted"],
            "origins": origins,
            "n_deleted": len(origins),
            "n_from_a": origins.count("A"),
            "n_from_b": origins.count("B"),
            "final_ratio": _finite(walk["ratio"]),
            "exit_radius_step": walk["radius"],
            "exit_fringe_step": len(origins) if walk["stop"] == "exit_fringe" else None,
            "stop": walk["stop"],
        })
    return out


def planted_walk(session: ExplainSession, a: Subject, b: Subject, rng: np.random.Generator, *,
                 max_frac: float = DEFAULT_MAX_FRAC, min_nodes: int = DEFAULT_MIN_NODES,
                 exclude_row: int | None = None,
                 random_rngs: list[np.random.Generator] = ()) -> dict:
    """Merge one B into A, and walk the merge if it stayed inside A's region.

    A kept merge is also walked at random once per generator in `random_rngs`.
    """
    hoods = session.neighbourhoods
    merged, links = merge(a, b, rng)
    na, nb = a.encoded.n_nodes, b.encoded.n_nodes
    # Embedded alone, exactly as `greedy_walk` embeds its start, so a merge
    # kept here starts the walk at the same ratio.
    ratio = float(hoods.ratios(session.embed([merged.encoded]), exclude_row)[
        0, hoods.classes.index(a.label)])
    entry = {
        "label": a.label,
        "a": {"scenario": a.scenario, "graph_id": a.graph_id},
        "b": {"scenario": b.scenario, "graph_id": b.graph_id},
        "n_a": na,
        "n_b": nb,
        "links": links,
        "merged_ratio": _finite(ratio),
        "kept": ratio <= 1.0,
    }
    if not entry["kept"]:
        return entry

    walk = greedy_walk(session, merged, max_frac=max_frac, min_nodes=min_nodes,
                       exclude_row=exclude_row)
    for step in walk["steps"]:
        step["origin"] = "A" if step["node"] < na else "B"
    from_a, from_b = _origin_counts(walk["steps"])
    radius = walk["exit_radius_step"]
    to_radius = _origin_counts(walk["steps"][:radius]) if radius is not None else (None, None)
    for key in ("scenario", "graph_id", "label", "n_nodes"):
        walk.pop(key)
    return {
        **entry,
        **walk,
        "n_from_a": from_a,
        "n_from_b": from_b,
        "n_from_a_radius": to_radius[0],
        "n_from_b_radius": to_radius[1],
        "first_origin": walk["steps"][0]["origin"] if walk["steps"] else None,
        # What uniformly random deletions would take from A, on average.
        "chance": na / (na + nb),
        # The walk the figure calls ideal: out past the fringe within |A|
        # deletions, every one of them from A.
        "ideal": (walk["exit_fringe_step"] is not None
                  and walk["exit_fringe_step"] <= na and from_b == 0),
        "random": random_walks(session, merged, na, list(random_rngs), max_frac=max_frac,
                               min_nodes=min_nodes, exclude_row=exclude_row),
    }


def planted_search(session: ExplainSession, *, draws: int = DEFAULT_DRAWS,
                   benign_nodes: int = DEFAULT_BENIGN_NODES,
                   max_frac: float = DEFAULT_MAX_FRAC, min_nodes: int = DEFAULT_MIN_NODES,
                   seed: int = 0, limit: int | None = None, n_random: int = DEFAULT_RANDOM,
                   progress=None) -> dict:
    """`draws` merges for every training attack graph inside its own region."""
    picked = training_inside(session)
    n_inside = len(picked)
    if limit is not None and limit < len(picked):
        # Evenly spaced rather than the first N, which would all be one class.
        at = np.unique(np.linspace(0, len(picked) - 1, max(int(limit), 1)).round().astype(int))
        picked = [picked[i] for i in at]

    corpus = session.corpus
    pool = np.flatnonzero((corpus.labels == BENIGN) & (corpus.n_nodes == int(benign_nodes)))
    if not len(pool):
        raise ValueError(f"no benign training graph has exactly {benign_nodes} alerts")
    rng = np.random.default_rng(seed)
    # One generator per random run, apart from the one that draws the merges.
    random_rngs = [np.random.default_rng((seed, run)) for run in range(int(n_random))]
    for entry in picked:
        entry["b_rows"] = rng.choice(pool, min(int(draws), len(pool)), replace=False).tolist()

    wanted: dict[str, set[int]] = {}
    for entry in picked:
        wanted.setdefault(entry["scenario"], set()).add(entry["graph_id"])
        for row in entry["b_rows"]:
            wanted.setdefault(str(corpus.scenarios[row]), set()).add(int(corpus.graph_ids[row]))
    subjects: dict[tuple[str, int], Subject] = {}
    load = progress.task("loading graphs", total=len(wanted)) if progress else None
    for scenario, ids in sorted(wanted.items()):
        for gid, subject in load_subjects(session, scenario, sorted(ids)).items():
            subjects[(scenario, gid)] = subject
        if load:
            load.update()
    if load:
        load.close()

    task = progress.task("planted walks", total=sum(len(e["b_rows"]) for e in picked)) \
        if progress else None
    merges = []
    for entry in picked:
        a = subjects[(entry["scenario"], entry["graph_id"])]
        for row in entry["b_rows"]:
            b = subjects[(str(corpus.scenarios[row]), int(corpus.graph_ids[row]))]
            result = planted_walk(session, a, b, rng, max_frac=max_frac, min_nodes=min_nodes,
                                  exclude_row=entry["row"], random_rngs=random_rngs)
            result["stored_ratio"] = entry["stored_ratio"]
            merges.append(result)
            if task:
                task.update()
    if task:
        task.close()

    hoods = session.neighbourhoods
    n_attacks = int(sum(str(x) != BENIGN and str(x) in hoods.regions
                        for x in corpus.labels.tolist()))
    return {
        "run": session.run_dir.name,
        "config": {"method": "knn", "k": hoods.k, "q": hoods.q, "tol": hoods.tol,
                   "max_frac": max_frac, "min_nodes": min_nodes, "draws": int(draws),
                   "benign_nodes": int(benign_nodes), "n_links": N_LINKS, "link": LINK,
                   "seed": int(seed), "limit": limit, "n_random": int(n_random),
                   "random": "uniform over the legal deletions, same budget and stop; "
                             "run i seeded (seed, i)",
                   "selection": "training attack graphs inside their own region "
                                "(leave-one-out)",
                   "n_training_attacks": n_attacks, "n_inside": n_inside,
                   "n_picked": len(picked), "n_benign_pool": int(len(pool))},
        "summary": summarise(merges),
        "merges": merges,
    }


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _b_stats(walks: list[dict], origins) -> dict:
    """How much of B the walks took, and how often all of it, and all of it first.

    `origins(walk)` spells a walk's deletions, A or B each, in order.
    """
    emptied = [w for w in walks if w["n_from_b"] >= w["n_b"]]
    return {
        "mean_share_b": _mean(w["n_from_b"] / w["n_b"] for w in walks),
        "b_emptied": len(emptied),
        "b_emptied_first": sum(set(origins(w)[:w["n_b"]]) == {"B"} for w in emptied),
    }


def _greedy_origins(walk: dict) -> str:
    return "".join(step["origin"] for step in walk["steps"])


# What each random run is scored on, as a share of the walks where it is a count.
RANDOM_METRICS = ("share_a", "mean_share_b", "b_emptied", "b_emptied_first",
                  "exit_radius", "exit_fringe", "mean_deleted")


def _random_run(walks: list[dict]) -> dict:
    """One random run over a group of merges: `walks` are its walks, one per merge."""
    n = len(walks)
    from_a = sum(w["n_from_a"] for w in walks)
    from_b = sum(w["n_from_b"] for w in walks)
    b = _b_stats(walks, lambda w: w["origins"])
    return {
        "share_a": from_a / (from_a + from_b) if from_a + from_b else None,
        "mean_share_b": b["mean_share_b"],
        "b_emptied": b["b_emptied"] / n if n else None,
        "b_emptied_first": b["b_emptied_first"] / n if n else None,
        "exit_radius": sum(w["exit_radius_step"] is not None for w in walks) / n if n else None,
        "exit_fringe": sum(w["exit_fringe_step"] is not None for w in walks) / n if n else None,
        "mean_deleted": _mean(w["n_deleted"] for w in walks),
    }


def summarise_random(walks: list[dict]) -> dict | None:
    """Each random run scored on its own, then the runs' mean and std per metric."""
    n_runs = min((len(w.get("random", ())) for w in walks), default=0)
    if not n_runs:
        return None
    runs = [_random_run([{**w["random"][i], "n_b": w["n_b"]} for w in walks])
            for i in range(n_runs)]
    out: dict = {"n_runs": n_runs}
    for key in RANDOM_METRICS:
        values = [r[key] for r in runs]
        known = np.asarray([v for v in values if v is not None], float)
        out[key] = {"mean": float(known.mean()) if len(known) else None,
                    "std": float(known.std()) if len(known) else None,
                    "runs": values}
    return out


def summarise(merges: list[dict]) -> dict:
    """Per class: how many merges survived, and where their walks' deletions came from."""
    per_class: dict[str, list[dict]] = {}
    for merge_ in merges:
        per_class.setdefault(merge_["label"], []).append(merge_)

    def block(group: list[dict]) -> dict:
        walks = [m for m in group if m["kept"]]
        moved = [w for w in walks if w["n_deleted"]]
        radius = [w for w in walks if w["exit_radius_step"]]
        from_a = sum(w["n_from_a"] for w in walks)
        from_b = sum(w["n_from_b"] for w in walks)
        radius_a = sum(w["n_from_a_radius"] for w in radius)
        radius_b = sum(w["n_from_b_radius"] for w in radius)
        firsts = Counter(w["first_origin"] for w in moved)
        return {
            **_b_stats(walks, _greedy_origins),
            # The same walks taken at random, None for a file without them.
            "random": summarise_random(walks),
            "n_merged": len(group),
            "n_discarded": len(group) - len(walks),
            "discard_rate": (len(group) - len(walks)) / len(group) if group else None,
            "n_a_graphs": len({(m["a"]["scenario"], m["a"]["graph_id"]) for m in group}),
            "n_walks": len(walks),
            "n_moved": len(moved),
            "deleted_a": from_a,
            "deleted_b": from_b,
            "share_a": from_a / (from_a + from_b) if from_a + from_b else None,
            "mean_share_a": _mean(w["n_from_a"] / w["n_deleted"] for w in moved),
            "chance": _mean(w["chance"] for w in moved),
            "share_a_radius": radius_a / (radius_a + radius_b) if radius_a + radius_b else None,
            "first_from_a": firsts.get("A", 0),
            "only_a": sum(w["n_from_b"] == 0 for w in moved),
            "any_b": sum(w["n_from_b"] > 0 for w in moved),
            "exit_radius": sum(w["exit_radius_step"] is not None for w in walks),
            "exit_fringe": sum(w["exit_fringe_step"] is not None for w in walks),
            "ideal": sum(w["ideal"] for w in walks),
            "stops": {s: sum(w["stop"] == s for w in walks) for s in STOPS},
            "median_n_a": _median(m["n_a"] for m in group),
            "median_steps_fringe": _median(w["exit_fringe_step"] for w in walks),
        }

    return {"all": block(merges),
            "classes": {name: block(group) for name, group in sorted(per_class.items())}}


def format_summary(result: dict) -> str:
    """The summary as a table for the terminal."""
    config = result["config"]
    lines = [f"planted unrelated alerts: {result['run']} "
             f"(kNN k={config['k']} q={config['q']} tol={config['tol']}, "
             f"{config['draws']} x {config['benign_nodes']}-alert benign B per A, "
             f"max_frac={config['max_frac']}, min_nodes={config['min_nodes']})", "",
             "  class                   A  merged  discard  walks  del A  del B  "
             "share A  chance  first A  >fringe  ideal"]

    def fmt(v, spec):
        return "-" if v is None else format(v, spec)

    summary = result["summary"]
    for name, c in [*summary["classes"].items(), ("ALL", summary["all"])]:
        lines.append(
            f"  {name:<20} {c['n_a_graphs']:>4} {c['n_merged']:>7} {fmt(c['discard_rate'], '.1%'):>8}"
            f" {c['n_walks']:>6} {c['deleted_a']:>6} {c['deleted_b']:>6}"
            f" {fmt(c['share_a'], '.1%'):>8} {fmt(c['chance'], '.1%'):>7}"
            f" {c['first_from_a']:>4}/{c['n_moved']:<4} {c['exit_fringe']:>6} {c['ideal']:>6}")

    def pct(v):
        return "-" if v is None else f"{100 * v:.0f}%"

    def vs(greedy, random):
        if random["mean"] is None:
            return f"{pct(greedy)} / -"
        return f"{pct(greedy)} / {pct(random['mean'])}±{100 * random['std']:.0f}"

    n_runs = summary["all"]["random"]["n_runs"] if summary["all"].get("random") else 0
    if n_runs:
        lines += ["", f"  greedy / random deletions, {n_runs} runs (mean±std over runs)",
                  "  class                  share A       B deleted     B emptied     >fringe"]
        for name, c in [*summary["classes"].items(), ("ALL", summary["all"])]:
            r = c["random"]
            if not r:
                continue
            n = c["n_walks"]
            lines.append(
                f"  {name:<20} {vs(c['share_a'], r['share_a']):>13} "
                f"{vs(c['mean_share_b'], r['mean_share_b']):>13} "
                f"{vs(c['b_emptied'] / n if n else None, r['b_emptied']):>13} "
                f"{vs(c['exit_fringe'] / n if n else None, r['exit_fringe']):>13}")
    return "\n".join(lines)


def write(result: dict, out: Path) -> None:
    import json

    out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False))
