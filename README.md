# Alert Graph Embedding Explanations

Code for the paper's experiments: building alert graphs from IDS alerts,
training a Graph Embedding Network (GEN), defining kNN attack neighbourhoods,
and finding counterfactual explanations and noise in the alert graphs.

## Install

```bash
git clone https://github.com/Eckhoff42/Alert-Graph-Embedding-Explanations
cd Alert-Graph-Embedding-Explanations
git clone https://github.com/Lin-Yijie/Graph-Matching-Networks   # GEN model code, loaded from here

uv venv --python python3.11 .venv && source .venv/bin/activate
uv pip install -e '.[gen,dev]'
```

## Dataset

1. Download the AIT Alert Data Set v2 from <https://zenodo.org/records/8263181>
   and unpack it. It contains `<scenario>_aminer.json` and
   `<scenario>_wazuh.json` for eight scenarios.
2. Label the alerts with the published attack timings, then combine each
   scenario's AMiner and Wazuh alerts into one time-ordered file:

```bash
RAW=/path/to/ait_ads    # unpacked Zenodo files
DATA=dataset            # output folder (git-ignored)
mkdir -p $DATA
python3 data_prep/label_events.py --labels data_prep/labels.csv $RAW/*_aminer.json $RAW/*_wazuh.json
python3 data_prep/combine_events.py --dir $RAW --suffix .labeled.json --out-dir $DATA
```

This writes `$DATA/<scenario>.combined.json` for each scenario. Keep these
file names: the scenario name is read from them.

## Reproducing the experiments

```bash
# 1. Build the alert graphs of every scenario (burst merging, Δt = 30 s).
#    shared_schema.json is the 211-dimensional node feature schema the paper uses.
for s in fox harrison russellmitchell santos shaw wardbeck wheeler wilson; do
  alertgraph build $DATA/$s.combined.json --preset linked4 --time-cutoff 30 \
    --burst-merge --burst-gap 60 --max-key-share 0.85 \
    --node-schema shared_schema.json --save-graphs --run-name build-$s
done

# 2. Train the GEN (60/5/35 split, batch 256, 500k iterations).
alertgraph train-gen reports/build-* --preset linked4 \
  --train-frac 0.6 --val-frac 0.05 --batch-size 256 --n-steps 500000 \
  --exclude-class privilege_escalation --exclude-class wpscan \
  --run-name gen-paper

# 3. Attack neighbourhoods (k = 5, alpha = 0.95).
alertgraph neighbourhoods reports/gen-paper --k 5 --q 0.95

# 4. Experiments 1-3.
alertgraph explain-search   reports/gen-paper    # Exp. 1: changes needed to exit the neighbourhood
alertgraph explain-planted  reports/gen-paper    # Exp. 2: are the attack's alerts the ones removed?
alertgraph explain-smallest reports/gen-paper    # Exp. 3: alerts the model has learnt to ignore
alertgraph kb-clean         reports/gen-paper    # Exp. 3: knowledge-base noise reduction
```

`alertgraph run-experiments reports/gen-paper` runs everything in step 4 in
one go. Results are written to `reports/gen-paper/` (`kb-clean` writes to
`results/`). Every command lists its options with `--help`.

## Tests

```bash
python -m pytest -m "not slow"
```

## License

MIT, see [LICENSE](LICENSE).
