"""Round-2 model extensions. Does not overwrite frozen predictions or the factorial archive.

Written and started before any of these test metrics are read:
  joint   five states, 2017-2021 train and 2022 early stop; held-out state, 2023-2025 test
  gate    learned / fully open / fully shut stress gates on the frozen August split
  nrt     the shared-equation GPP factorial on the non-gap-filled 2017-2022 cube, 2022 test
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_review_revision import boot_diff, se_matrix  # noqa: E402
from scripts.revlib import (  # noqa: E402
    SEEDS,
    _forward,
    base_cfg,
    build_variant,
    make_datasets,
    make_loss,
    per_seed_metrics,
    predict,
)
from scripts.run_factor_tw import CELLS, FactorHead, _install_variants  # noqa: E402
from scripts.run_review_revision import _split  # noqa: E402
from src.data.cube import load_cube  # noqa: E402
from src.evaluate import regression_metrics  # noqa: E402
from src.models.losses import AgriGovLoss  # noqa: E402
from src.models.physics import temperature_suitability  # noqa: E402
from src.train import device, set_seed  # noqa: E402

OUT = ROOT / "results" / "round2"
for folder in (OUT, OUT / "preds", OUT / "logs", OUT / "ckpt"):
    folder.mkdir(parents=True, exist_ok=True)
STATES = ["IA", "IL", "IN", "MN", "NE", "SD"]


class StressGateHead(nn.Module):
    """Per-stage gates on the temperature and moisture responses.

    open  forces both gates to 1 (the response is fully applied)
    shut  forces both gates to 0 (the response is not applied)
    learned leaves the gates in (0, 1)
    The eight gate parameters exist in every mode. Open and shut do not use them.
    """

    def __init__(self, mode: str) -> None:
        super().__init__()
        if mode not in {"learned", "open", "shut"}:
            raise ValueError(mode)
        self.mode = mode
        self.raw_a = nn.Parameter(torch.tensor(1.0))
        self.b = nn.Parameter(torch.tensor(8000.0))
        self.eta = nn.Parameter(torch.tensor(0.0))
        self.gate = nn.Linear(3, 2)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, gpp, et_pet, tmean, stage_mask, **_):
        mask = stage_mask.mean(dim=-1).clamp(0, 1) if stage_mask.ndim == 3 else stage_mask
        f_t = temperature_suitability(tmean)
        ws = et_pet.clamp(0.0, 1.0)
        f_w = 1.0 - torch.sigmoid(self.eta) * (1.0 - ws)
        x = torch.stack([tmean / 10.0, ws, gpp / 10.0], dim=-1)
        g = torch.sigmoid(self.gate(x))
        if self.mode == "open":
            g = torch.ones_like(g)
        elif self.mode == "shut":
            g = torch.zeros_like(g)
        c_star = gpp * (1.0 - g[..., 0] * (1.0 - f_t)) * (1.0 - g[..., 1] * (1.0 - f_w))
        a = F.softplus(self.raw_a) * 12.0
        y = self.b + a * (c_star * mask).sum(dim=1)
        return {
            "y_phys": y,
            "y_potential": self.b + a * (gpp * mask).sum(dim=1),
            "ws": ws,
            "stress": g.mean(dim=1).mean(dim=-1),
            "a": a,
            "b": self.b,
            "gate_mean": g.mean(dim=(0, 1)),
        }

    def range_penalty(self) -> torch.Tensor:
        return self.b.new_zeros(())


def _loss(cfg, mono: float) -> AgriGovLoss:
    return AgriGovLoss(
        lambda_phys=float(cfg.loss.lambda_phys),
        lambda_mono=mono,
        lambda_range=float(cfg.loss.lambda_range),
        lambda_res=float(cfg.loss.lambda_res),
        lambda_unc=float(cfg.loss.lambda_unc),
        huber_delta=400.0,
        warmup_epochs=int(cfg.loss.warmup_epochs),
        gqs_mode="none",
    )


def fit_local(cfg, tr, va, factory, seed: int, tag: str, enable_mono: bool, mono: float):
    set_seed(seed)
    dev = device()
    model = factory().to(dev)
    loss_fn = _loss(cfg, mono)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay))
    best, best_state, bad, hist = float("inf"), None, 0, []
    for epoch in range(1, int(cfg.train.max_epochs) + 1):
        model.train()
        losses = []
        for year in tr.grouped_years():
            batch = tr.make_year_batch(year, dev)
            out = _forward(model, batch, enable_mono=enable_mono)
            ls = loss_fn(out, batch.y, torch.ones_like(batch.gqs), epoch=epoch)
            opt.zero_grad(set_to_none=True)
            ls["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
            opt.step()
            losses.append(float(ls["loss"].detach().cpu()))
        vp = predict(model, va)
        vm = regression_metrics(vp["y_true"], vp["y_pred"])
        hist.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_rmse": vm["rmse"]})
        if vm["rmse"] < best:
            best, bad = vm["rmse"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= int(cfg.train.patience):
                break
    model.load_state_dict(best_state)
    pd.DataFrame(hist).to_csv(OUT / "logs" / f"train_{tag}_seed{seed}.csv", index=False)
    torch.save({"state_dict": model.state_dict(), "seed": seed, "tag": tag}, OUT / "ckpt" / f"{tag}_seed{seed}.pt")
    return model, pd.DataFrame(hist)


def _done(name: str) -> bool:
    path = OUT / "preds" / name
    return path.exists() and path.stat().st_size > 1000


def run_joint(cfg) -> None:
    cube = load_cube("rev_confirm")
    cube = cube[cube["cutoff"].astype(str).eq("08-01")].copy()
    for held in STATES:
        name = f"joint_{held}.csv"
        if _done(name):
            print(f"skip {name}", flush=True)
            continue
        work = cube.copy()
        train_state = work["state_alpha"].ne(held)
        year = work["year"].astype(int)
        work["temporal_split"] = "other"
        work.loc[train_state & year.between(2017, 2021), "temporal_split"] = "train"
        work.loc[train_state & year.eq(2022), "temporal_split"] = "val"
        work.loc[work["state_alpha"].eq(held) & year.isin([2023, 2024, 2025]), "temporal_split"] = "test"
        if work["temporal_split"].eq("test").sum() < 30:
            print(f"skip {held}: too few test rows", flush=True)
            continue
        tr, va, te = make_datasets(work, cfg, "08-01")
        frames = []
        for variant in ("core", "matched_linear", "temporal"):
            for seed in SEEDS:
                t0 = time.time()
                model, hist = fit_local(
                    cfg, tr, va,
                    lambda ds=tr, variant=variant: build_variant(cfg, ds, variant),
                    seed, f"joint_{held}_{variant}", True, float(cfg.loss.lambda_mono),
                )
                pred = predict(model, te)
                pred["model"] = variant
                pred["seed"] = seed
                pred["held_out"] = held
                pred["split"] = "test"
                pred["best_epoch"] = int(hist["val_rmse"].idxmin() + 1)
                frames.append(pred)
                print(f"[joint {held}] {variant} seed={seed} val={hist['val_rmse'].min():.0f} {time.time()-t0:.0f}s", flush=True)
        pd.concat(frames, ignore_index=True).to_csv(OUT / "preds" / name, index=False)


def run_gate(cfg) -> None:
    if _done("gate_frozen.csv"):
        print("skip gate", flush=True)
        return
    samples = _split(load_cube("rev_confirm"), [2017, 2018, 2019, 2020, 2021], [2022], [2023, 2024, 2025])
    tr, va, te = make_datasets(samples, cfg, "08-01")
    frames = []
    for mode in ("shut", "open", "learned"):
        for seed in SEEDS:
            t0 = time.time()

            def factory(mode=mode, ds=tr):
                model = build_variant(cfg, ds, "temporal")
                # temporal builds the encoder without a physics path; put the gate head on a physics model
                model = build_variant(cfg, ds, "core")
                model.physics = StressGateHead(mode)
                return model

            model, hist = fit_local(cfg, tr, va, factory, seed, f"gate_{mode}", False, 0.0)
            n_param = sum(int(p.numel()) for p in model.parameters())
            pred = predict(model, te)
            pred["model"] = f"gate_{mode}"
            pred["seed"] = seed
            pred["split"] = "test"
            pred["n_param"] = n_param
            pred["best_epoch"] = int(hist["val_rmse"].idxmin() + 1)
            if mode == "learned":
                g = model.physics.gate
                with torch.no_grad():
                    pred["gate_bias_t"] = float(g.bias[0].cpu())
                    pred["gate_bias_w"] = float(g.bias[1].cpu())
            frames.append(pred)
            print(f"[gate {mode}] seed={seed} val={hist['val_rmse'].min():.0f} params={n_param} {time.time()-t0:.0f}s", flush=True)
    pd.concat(frames, ignore_index=True).to_csv(OUT / "preds" / "gate_frozen.csv", index=False)


def run_nrt(cfg) -> None:
    if _done("nrt_2022.csv"):
        print("skip nrt", flush=True)
        return
    _install_variants()
    samples = _split(load_cube("nrt"), [2017, 2018, 2019, 2020], [2021], [2022])
    tr, va, te = make_datasets(samples, cfg, "08-01")
    frames = []
    for bits in CELLS:
        variant = f"fx_gpp_{bits}"
        for seed in SEEDS:
            t0 = time.time()

            def factory(variant=variant, ds=tr):
                import scripts.revlib as revlib

                return revlib.build_variant(cfg, ds, variant)

            model, hist = fit_local(cfg, tr, va, factory, seed, f"nrt_{variant}", False, 0.0)
            pred = predict(model, te)
            pred["model"] = variant
            pred["seed"] = seed
            pred["split"] = "test"
            pred["temperature"] = int(bits[0])
            pred["moisture"] = int(bits[1])
            pred["best_epoch"] = int(hist["val_rmse"].idxmin() + 1)
            frames.append(pred)
            print(f"[nrt {variant}] seed={seed} val={hist['val_rmse'].min():.0f} {time.time()-t0:.0f}s", flush=True)
    pd.concat(frames, ignore_index=True).to_csv(OUT / "preds" / "nrt_2022.csv", index=False)


def _county_blocks(part: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    work = part.copy()
    work["county_fips"] = work["county_fips"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
    work["row_id"] = work["county_fips"] + "_" + work["year"].astype(str)
    order = pd.Index(sorted(work["row_id"].unique()))
    renamed = work.drop(columns="county_fips").rename(columns={"row_id": "county_fips"})
    blocks = np.array([row.split("_")[0] for row in order])
    # boot_diff groups by block values; map fips strings to codes
    codes, _ = pd.factorize(blocks)
    return renamed, codes


def _contrast(pred: pd.DataFrame, a: str, b: str, label: str) -> dict:
    renamed, blocks = _county_blocks(pred)
    order = pd.Index(sorted(renamed["county_fips"].unique()))
    se_a = se_matrix(renamed, a, order)
    se_b = se_matrix(renamed, b, order)
    rec = boot_diff(se_a, se_b, blocks=blocks)
    rec["contrast"] = label
    rec["model_a"] = a
    rec["model_b"] = b
    return rec


def summarize() -> None:
    rows = []
    joint_files = sorted((OUT / "preds").glob("joint_*.csv"))
    if joint_files:
        joint = pd.concat([pd.read_csv(p, dtype={"county_fips": str}) for p in joint_files], ignore_index=True)
        tab = per_seed_metrics(joint, ["held_out", "model"])
        tab.to_csv(OUT / "joint_metrics.csv", index=False)
        for held, part in joint.groupby("held_out"):
            for a, b, name in (
                ("core", "temporal", "core_minus_temporal"),
                ("core", "matched_linear", "core_minus_matched"),
            ):
                rec = _contrast(part, a, b, name)
                rec["held_out"] = held
                rows.append(rec)
    gate = OUT / "preds" / "gate_frozen.csv"
    if gate.exists():
        g = pd.read_csv(gate, dtype={"county_fips": str})
        per_seed_metrics(g, ["model"]).to_csv(OUT / "gate_metrics.csv", index=False)
        for a, b, name in (
            ("gate_learned", "gate_shut", "learned_minus_shut"),
            ("gate_learned", "gate_open", "learned_minus_open"),
            ("gate_open", "gate_shut", "open_minus_shut"),
        ):
            rec = _contrast(g, a, b, name)
            rec["held_out"] = "ALL"
            rows.append(rec)
    nrt = OUT / "preds" / "nrt_2022.csv"
    if nrt.exists():
        n = pd.read_csv(nrt, dtype={"county_fips": str})
        per_seed_metrics(n, ["model"]).to_csv(OUT / "nrt_metrics.csv", index=False)
        for a, b, name in (
            ("fx_gpp_10", "fx_gpp_00", "temperature_minus_neither"),
            ("fx_gpp_01", "fx_gpp_00", "moisture_minus_neither"),
            ("fx_gpp_11", "fx_gpp_00", "both_minus_neither"),
        ):
            rec = _contrast(n, a, b, name)
            rec["held_out"] = "NRT2022"
            rows.append(rec)
    if rows:
        pd.DataFrame(rows).to_csv(OUT / "round2_contrasts.csv", index=False)
        print(pd.DataFrame(rows)[["held_out", "contrast", "diff", "ci025", "ci975", "n"]].to_string(index=False), flush=True)


def main() -> int:
    cfg = base_cfg()
    protocol = {
        "name": "round2_extensions",
        "locked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "replaces_frozen_results": False,
        "joint": "train the other five states in 2017-2021, early-stop on their 2022, test the held-out state in 2023-2025; August only; core, matched_linear, temporal",
        "gate": "Y = b + a * sum C*[1-gT(1-fT)][1-gW(1-fW)]; g=1 open, g=0 shut, g=sigmoid(linear) learned; August frozen split",
        "nrt": "GPP factorial on county_year_cutoff_nrt, train 2017-2020, early-stop 2021, test 2022, August",
        "seeds": SEEDS,
        "lambda_mono_joint": float(cfg.loss.lambda_mono),
        "lambda_mono_gate_and_nrt": 0.0,
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    t0 = time.time()
    run_joint(cfg)
    run_gate(cfg)
    run_nrt(cfg)
    summarize()
    protocol["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    protocol["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"elapsed {protocol['runtime_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
