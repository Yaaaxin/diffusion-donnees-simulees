"""Run the whole experiment without notebook (on a server, a cluster, ...).

Examples :
    python run_experiment.py --quick                     # small test, some minutes on CPU
    python run_experiment.py                             # full experiment (GPU is better)
    python run_experiment.py --cpu                       # lighter version that can run on a CPU
    python run_experiment.py --parts sweep,sdedit --n-list 100,1000,5000 --reps 0,1,2
    python run_experiment.py --parts validation          # choice of training length and sampler on validation
"""

import argparse
import json
import os
import platform

import matplotlib
matplotlib.use("Agg")

import torch

from ddpm_sim import Config, baseline, make_diffusion, plots, reference, sdedit_study, sweep, validation_study


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny settings, only for testing")
    ap.add_argument("--cpu", action="store_true", help="lighter settings that can finish on a CPU")
    ap.add_argument("--parts", default="baseline,sweep,sdedit",
                    help="parts to run, separated by commas (baseline, sweep, sdedit, validation)")
    ap.add_argument("--baseline-data", help="mnist, cifar_auto or disks")
    ap.add_argument("--base-steps", type=int)
    ap.add_argument("--exp-steps", type=int)
    ap.add_argument("--n-list", help="for example 100,500,2000,5000")
    ap.add_argument("--reps", help="for example 0,1")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    cfg = Config.quick() if args.quick else Config.cpu() if args.cpu else Config()
    over = {"out": args.out}
    if args.baseline_data:
        over["baseline_data"] = args.baseline_data
    if args.base_steps:
        over["base_steps"] = args.base_steps
    if args.exp_steps:
        over["exp_steps"] = args.exp_steps
    if args.n_list:
        over["n_list"] = tuple(int(v) for v in args.n_list.split(","))
    if args.reps:
        over["reps"] = tuple(int(v) for v in args.reps.split(","))
    cfg = cfg.with_(**over)
    parts = set(args.parts.split(","))
    os.makedirs(f"{cfg.out}/figures", exist_ok=True)

    hw = torch.cuda.get_device_name(0) if cfg.device == "cuda" else platform.processor() or "CPU"
    print("Hardware :", hw)
    print(cfg)
    log = {}
    if os.path.exists(f"{cfg.out}/log.json"):        # keep what an earlier run (other parts) wrote
        with open(f"{cfg.out}/log.json") as f:
            log = json.load(f)
    log.update({"hardware": hw, "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()}})

    diffusion = make_diffusion(cfg)
    ref = reference(cfg)
    print(ref["table"].round(3))
    plots.plot_reference(ref, f"{cfg.out}/figures/estimator.png")
    log["estimator"] = ref["est_err"]

    if "baseline" in parts:
        base = baseline(cfg, diffusion)
        plots.plot_baseline(base, f"{cfg.out}/figures/baseline_{cfg.baseline_data}.png")
        log["baseline"] = {k: base[k] for k in ["t_train", "t_ddpm", "t_ddim"]}

    if "sweep" in parts or "sdedit" in parts:
        sw = sweep(cfg, diffusion, ref)
        sw["res"].to_csv(f"{cfg.out}/results_N.csv", index=False)
        sw["bias"].to_csv(f"{cfg.out}/bias_N.csv")
        print(sw["bias"].round(3))
        plots.plot_examples(ref, sw, cfg, f"{cfg.out}/figures/examples_N.png")
        plots.plot_bias(sw, ref, cfg, f"{cfg.out}/figures/bias_N.png")
        plots.plot_memorization(sw, ref, cfg, f"{cfg.out}/figures/memorization_joint_law.png")
        log["total_training_time_s"] = float(sw["res"].t_train_s.sum())

        if "sdedit" in parts:
            sd = sdedit_study(cfg, diffusion, sw["models"])
            sd["coverage"].to_csv(f"{cfg.out}/coverage_sdedit.csv", index=False)
            print("t* =", sd["t_star"])
            print(sd["coverage"].round(3))
            plots.plot_sdedit(sd, f"{cfg.out}/figures/sdedit")
            log["t_star"] = sd["t_star"]

    if "validation" in parts:
        vs = validation_study(cfg, diffusion)
        vs["val"].to_csv(f"{cfg.out}/validation.csv", index=False)
        vs["test"].to_csv(f"{cfg.out}/test.csv", index=False)
        plots.plot_validation(vs["val"], vs["ref_val"], f"{cfg.out}/figures/validation.png")
        log["validation"] = {"t_train_s": vs["t_train"], "ref_val": vs["ref_val"], "ref_test": vs["ref_test"]}
        print("Validation :")
        print(vs["val"].round(4).to_string())
        print("Test :")
        print(vs["test"].round(4).to_string())
        print("Reference val :", {k: round(float(v), 4) for k, v in vs["ref_val"].items()})
        print("Reference test :", {k: round(float(v), 4) for k, v in vs["ref_test"].items()})

    with open(f"{cfg.out}/log.json", "w") as f:
        json.dump(log, f, indent=2, default=float)
    print("Results are in", cfg.out)


if __name__ == "__main__":
    main()
