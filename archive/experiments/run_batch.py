"""
run_batch.py - KICKOFF DRIVER for the training campaign. Run only when told to.

Examples:
    python experiments/run_batch.py --dry-run            # list what would run
    python experiments/run_batch.py --phases A,B         # baselines + ablations
    python experiments/run_batch.py --phases A,B,C,E     # full screening campaign
    python experiments/run_batch.py --names A1_vgg_ref   # a single experiment
    python experiments/run_batch.py --phases C --epochs 120   # override epochs

Loads CIFAR-10 once and reuses it. Logs each run to results/results.csv as it
finishes (so progress survives interruption), and continues past any failure.
"""
import sys, pathlib, argparse, time, traceback
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common
import run_experiment as R
import campaign as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="A,B,C,E", help="comma list of phases")
    ap.add_argument("--names", default="", help="comma list of experiment names (overrides --phases)")
    ap.add_argument("--epochs", type=int, default=0, help="override epochs for all selected runs")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.names:
        cfgs = C.by_name([s.strip() for s in args.names.split(",") if s.strip()])
    else:
        cfgs = C.by_phase([s.strip() for s in args.phases.split(",") if s.strip()])
    if args.epochs:
        for c in cfgs:
            c["epochs"] = args.epochs

    print(f"Selected {len(cfgs)} experiment(s):")
    for c in cfgs:
        print(f"  - {c['name']:24s} [{c['phase']}] {c['epochs']} epochs  ({c.get('notes','')[:60]})")
    if args.dry_run:
        return

    info = common.setup(verbose=True)
    if info["n_gpu"] == 0:
        print("[run_batch] WARNING: no GPU detected - running on CPU (slower).")
    data = common.load_cifar10()

    t_start = time.time()
    done, failed = [], []
    for i, cfg in enumerate(cfgs, 1):
        print(f"\n{'='*100}\n[{i}/{len(cfgs)}] {cfg['name']}  ({cfg['epochs']} epochs)\n{'='*100}")
        try:
            R.run(cfg, data=data, verbose=2)
            done.append(cfg["name"])
        except Exception:
            print(f"[run_batch] FAILED {cfg['name']}:\n{traceback.format_exc()}")
            failed.append(cfg["name"])

    dt = (time.time() - t_start) / 60
    print(f"\n{'='*100}\nCAMPAIGN DONE in {dt:.1f} min | ok={len(done)} failed={len(failed)}")
    if failed:
        print("  failed:", ", ".join(failed))
    print(f"  results -> {common.CSV_PATH}\n  table   -> {common.RESULTS/'RESULTS_TABLE.md'}")


if __name__ == "__main__":
    main()
