"""Stage 3. Teach the small model. Every named student shares the split, start and training budget."""

from __future__ import annotations

import math
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .config import BACKGROUND, Config, TrainSpec
from .decision import score
from .errors import DistilleryError
from .images import center_square, open_image, to_input
from .label import device_for, load_scores
from .metrics import lowest_threshold
from .prepare import load_manifest
from .store import Stage, digest, file_digest, read_json, require, write_json
from .student import build as build_student
from .student import export_onnx, parameters, quantize_onnx, run, session
from .targets import BACKGROUND_ROW, KEEP, softmax
from .targets import build as build_targets
from .teacher import VIEW


def outputs_for(cfg: Config, recipe: TrainSpec) -> list[str]:
    return [*cfg.class_ids, *([BACKGROUND] if recipe.background == "logit" else [])]


def views(cfg: Config, rows: list[dict], size: int, log=print) -> np.ndarray:
    """Centre squares at a fixed size as uint8, on disk, so epochs do not decode JPEGs again."""
    key = digest([VIEW, size, "bilinear", [r["digest"] for r in rows]])[:24]
    path = cfg.cache / "views" / f"{key}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        a = np.lib.format.open_memmap(tmp, "w+", np.uint8, (len(rows), size, size, 3))

        def one(n):
            a[n] = np.asarray(
                center_square(open_image(rows[n]["file"], cfg.data.max_pixels)).resize(
                    (size, size), Image.Resampling.BILINEAR
                )
            )

        log(f"train: preparing {len(rows)} views at {size}px")
        with ThreadPoolExecutor(min(16, os.cpu_count() or 4)) as pool:
            list(pool.map(one, range(len(rows))))
        a.flush()
        del a
        os.replace(tmp, path)
    return np.load(path, mmap_mode="r")


def training_set(cfg: Config, recipe: TrainSpec, rows: list[dict], raw: np.ndarray) -> dict:
    """Which photos this student sees, and the teacher logits it should imitate."""
    t = build_targets(raw, [r["id"] for r in rows], cfg)
    with_bg = recipe.background == "logit"
    allowed = {KEEP} if recipe.use_filter else {KEEP, "low_match", "low_margin"}
    if with_bg:
        allowed.add(BACKGROUND_ROW)
    pick = np.array([i for i, s in enumerate(t["status"]) if s in allowed], int)
    if recipe.train_fraction < 1:
        # A family is in or out as a whole, and smaller fractions are subsets of larger ones.
        def draw(i):
            return int(digest([cfg.seed, "fraction", rows[i]["family"]])[:12], 16) / 16**12

        pick = np.array([i for i in pick if draw(i) < recipe.train_fraction], int)
    z = t["class_logits"] / cfg.targets.temperature
    if with_bg:
        z = np.concatenate([z, t["background_logit"][:, None] / cfg.targets.temperature], 1)
    return {"pick": pick, "z": z[pick].astype(np.float32), "hard": z[pick].argmax(1)}


def dev_set(cfg: Config, recipe: TrainSpec, rows: list[dict], raw: np.ndarray) -> dict:
    """Dev photos the teacher is clear about. Background is always included, to measure rejection."""
    t = build_targets(raw, [r["id"] for r in rows], cfg)
    pick = np.array([i for i, s in enumerate(t["status"]) if s in (KEEP, BACKGROUND_ROW)], int)
    background = np.array([t["status"][i] == BACKGROUND_ROW for i in pick], bool)
    z = t["class_logits"] / cfg.targets.temperature
    if recipe.background == "logit":
        z = np.concatenate([z, t["background_logit"][:, None] / cfg.targets.temperature], 1)
    truth = np.where(background, -1, t["top"][pick])
    hard = np.where(background, len(cfg.class_ids) if recipe.background == "logit" else -1, t["top"][pick])
    return {"pick": pick, "z": z[pick].astype(np.float32), "hard": hard, "truth": truth}


def right_at_limit(raw: np.ndarray, truth: np.ndarray, outputs: list[str], rule: str, limit: float) -> float | None:
    """What a release is for, measured on dev photos with the teacher's labels: the share of known objects
    recognized and accepted, averaged over classes, while at most `limit` of background photos are awarded
    anything. `truth` is a class index, or -1 for background. None if there is no background to reject."""
    known, unknown = truth >= 0, truth < 0
    if not unknown.any():
        return None
    p = softmax(raw)
    top, s = score(p, outputs, rule)
    veto = np.array([outputs[k] == BACKGROUND for k in p.argmax(1)])
    ok = ~veto & (s >= lowest_threshold(s[unknown & ~veto], int(unknown.sum()), limit))
    return float(np.mean([(ok & (top == truth))[truth == c].mean() for c in np.unique(truth[known])]))


def distill_loss(student, teacher, hard, objective: str, temperature: float, hard_weight: float):
    """T^2 * KL(teacher_T || student_T), optionally mixed with cross-entropy on the teacher's top class.
    T^2 keeps gradient sizes comparable across temperatures."""
    import torch.nn.functional as F

    ce = F.cross_entropy(student, hard)
    if objective == "hard":
        return ce
    kl = (
        F.kl_div(
            F.log_softmax(student / temperature, 1),
            F.log_softmax(teacher / temperature, 1),
            reduction="batchmean",
            log_target=True,
        )
        * temperature**2
    )
    return (1 - hard_weight) * kl + hard_weight * ce


def augment(x, spec, size: int, g):
    """Random crop, flip and colour on the training device. x is uint8 NCHW; returns floats in 0..1."""
    import torch
    import torch.nn.functional as F

    n, dev = len(x), x.device

    def rand(*shape):
        return torch.rand(*shape, generator=g).to(dev)

    x = x.float() / 255
    side = (spec.min_crop + (1 - spec.min_crop) * rand(n)).sqrt()  # min_crop is a share of the area
    cx, cy = ((rand(n) * 2 - 1) * (1 - side) for _ in range(2))
    flip = torch.where(rand(n) < 0.5, -1.0, 1.0) if spec.flip else torch.ones(n, device=dev)
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, 0, 2], theta[:, 1, 2] = side * flip, side, cx, cy
    x = F.grid_sample(
        x,
        F.affine_grid(theta, (n, 3, size, size), align_corners=False),
        mode="bilinear",
        padding_mode="reflection",
        align_corners=False,
    )
    if spec.color:

        def factor():
            return (1 + (rand(n) * 2 - 1) * spec.color).view(n, 1, 1, 1)

        x = x * factor()
        mean = x.mean((1, 2, 3), keepdim=True)
        x = (x - mean) * factor() + mean
        gray = x.mean(1, keepdim=True)
        x = (x - gray) * factor() + gray
        # A mild warm or cool cast, as indoor lighting gives phone photos.
        x = x * (1 + (rand(n, 3) * 2 - 1).view(n, 3, 1, 1) * spec.color * 0.5)
        x = x.clamp(0, 1)
    return x


def fit(
    cfg: Config,
    name: str,
    recipe: TrainSpec,
    folder: Path,
    fingerprint: str,
    data: dict,
    log=print,
    stop_after: int | None = None,
) -> dict:
    """Train one student. Saves full state every epoch, so an interrupted run continues exactly."""
    import torch
    import torch.nn.functional as F

    device, outputs, size = device_for(cfg), outputs_for(cfg, recipe), cfg.student.resolution
    torch.manual_seed(cfg.seed)
    model = build_student(cfg.student, len(outputs)).to(device)
    n = len(data["pick"])
    batch = min(recipe.batch_size, n)
    steps = max(1, n // batch)
    decay = [p for p in model.parameters() if p.ndim > 1]
    rest = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": recipe.weight_decay}, {"params": rest, "weight_decay": 0.0}], lr=recipe.lr
    )
    total, warm = steps * recipe.epochs, max(1, int(steps * recipe.warmup_epochs))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1, (s + 1) / warm)
            * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1, max(0, s - warm) / max(1, total - warm)))))
        ),
    )
    g = torch.Generator().manual_seed(cfg.seed)
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (cfg.student.mean, cfg.student.std))
    z, hard = torch.from_numpy(data["z"]), torch.from_numpy(data["hard"])
    counts = torch.bincount(hard, minlength=len(outputs))
    weights = (1.0 / counts.clamp(min=1).float())[hard] if recipe.balance else torch.ones(n)
    amp = recipe.amp and device == "cuda"
    history, start, best, seconds = [], 0, None, 0.0

    last = folder / "last.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["outputs"] != outputs or state["fingerprint"] != fingerprint:
            raise DistilleryError(
                f"{last} belongs to another configuration or class order. Start over with `distillery train --replace`."
            )
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        g.set_state(state["generator"])
        torch.set_rng_state(state["torch_rng"])
        if device == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        start, history, best, seconds = state["epoch"], state["history"], state["best"], state["seconds"]
        log(f"train[{name}]: continuing after epoch {start}")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    dev_x, dev_z = data["dev_views"], torch.from_numpy(data["dev_z"])
    # Photos this student has no output for (background, without a background output) only count for rejection.
    dev_hard, dev_truth = torch.from_numpy(data["dev_hard"]), data["dev_truth"]
    seen = dev_hard >= 0
    store = torch.from_numpy(np.array(data["views"][np.sort(data["pick"])]))
    where = torch.from_numpy(np.argsort(np.argsort(data["pick"])))
    if device == "cuda" and store.nbytes * 2 < torch.cuda.mem_get_info()[0]:
        store = store.to(device)  # copying photos to the GPU every step is slower than training on them
    for epoch in range(start, recipe.epochs):
        t0 = time.time()
        order = (
            torch.multinomial(weights, steps * batch, replacement=True, generator=g)
            if recipe.balance
            else torch.randperm(n, generator=g)[: steps * batch]
        )
        model.train()
        loss_sum = 0.0
        for s in range(steps):
            idx = order[s * batch : (s + 1) * batch]
            x = store[where[idx].to(store.device)].to(device).permute(0, 3, 1, 2)
            x = (augment(x, recipe.augment, size, g) - mean) / std
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                out = model(x.contiguous(memory_format=torch.channels_last))
            loss = distill_loss(
                out.float(),
                z[idx].to(device),
                hard[idx].to(device),
                recipe.objective,
                recipe.temperature,
                recipe.hard_weight,
            )
            if not torch.isfinite(loss):
                raise DistilleryError(f"training diverged in epoch {epoch + 1}. Try a lower train.lr.")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            loss_sum += loss.item()
        model.eval()
        found = []
        with torch.inference_mode():
            for i in range(0, len(dev_x), 256):
                x = torch.from_numpy(np.array(dev_x[i : i + 256])).to(device).permute(0, 3, 1, 2).float() / 255
                found.append(model((x - mean) / std).float().cpu())
        out = torch.cat(found)
        right = out.argmax(1) == dev_hard
        by_class = [right[dev_hard == c].float().mean().item() for c in range(len(outputs)) if (dev_hard == c).any()]
        goal = right_at_limit(out.numpy(), dev_truth, outputs, cfg.decision.rule, cfg.decision.max_unknown_accept)
        seconds += time.time() - t0
        row = {
            "epoch": epoch + 1,
            "train_loss": round(loss_sum / steps, 5),
            # The same yardstick for every objective, so curves can be compared.
            "dev_cross_entropy": round(F.cross_entropy(out[seen], dev_hard[seen]).item(), 5),
            "dev_kl": round(distill_loss(out[seen], dev_z[seen], dev_hard[seen], "distill", 1.0, 0.0).item(), 5),
            "dev_teacher_agreement": round(right[seen].float().mean().item(), 5),
            "dev_teacher_agreement_macro": round(float(np.mean(by_class)), 5),
            "dev_right_at_limit": None if goal is None else round(goal, 5),
            "lr": opt.param_groups[0]["lr"],
            "seconds": round(time.time() - t0, 2),
        }
        history.append(row)
        rank = [row["dev_teacher_agreement_macro"] if goal is None else goal, -row["dev_cross_entropy"]]
        if best is None or rank > best["rank"]:
            best = {"rank": rank, "epoch": epoch + 1}
            _save(
                {"model": model.state_dict(), "outputs": outputs, "epoch": epoch + 1, "fingerprint": fingerprint},
                folder / "best.pt",
            )
        _save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "generator": g.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
                "epoch": epoch + 1,
                "history": history,
                "best": best,
                "outputs": outputs,
                "fingerprint": fingerprint,
                "seconds": seconds,
            },
            last,
        )
        write_json(folder / "history.json", history)
        if recipe.epochs <= 10 or (epoch + 1) % 5 == 0:
            log(
                f"train[{name}]: epoch {epoch + 1}/{recipe.epochs} loss {row['train_loss']:.3f} "
                f"dev agreement {row['dev_teacher_agreement']:.3f} (macro {row['dev_teacher_agreement_macro']:.3f})"
                + ("" if goal is None else f", right at limit {goal:.3f}")
            )
        if stop_after and epoch + 1 >= stop_after:
            raise KeyboardInterrupt
    return {
        "best_epoch": best["epoch"],
        "outputs": outputs,
        "photos": n,
        "device": device,
        "device_name": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "target_counts": {o: int(c) for o, c in zip(outputs, counts, strict=True)},
        "sampling": "class-balanced with replacement" if recipe.balance else "shuffled",
        "steps_per_epoch": steps,
        "seconds": round(seconds, 1),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1e6) if device == "cuda" else None,
        "parameters": parameters(model),
        "best": history[best["epoch"] - 1],
    }


def _save(state, path: Path) -> None:
    import torch

    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def finalize(cfg: Config, folder: Path, outputs: list[str], rows: list[dict], pick, log) -> dict:
    """Export the best checkpoint and prove the exported file answers the same as PyTorch."""
    import torch

    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model = build_student(cfg.student, len(outputs), pretrained=False)
    model.load_state_dict(state["model"])
    model.eval()
    export_onnx(model, cfg.student, folder / "model.onnx", cfg.export.opset)
    rng = np.random.default_rng(cfg.seed)
    # Only training photos: calibration must not peek at dev or test.
    chosen = rng.permutation(pick)[: max(8, cfg.export.calibration_images if cfg.export.quantize else 8)]
    size = (cfg.student.resolution, cfg.student.mean, cfg.student.std)
    with ThreadPoolExecutor(8) as pool:
        inputs = list(pool.map(lambda i: to_input(open_image(rows[i]["file"], cfg.data.max_pixels), *size), chosen))
    sess = session(folder / "model.onnx")
    with torch.inference_mode():
        gaps = [float(np.abs(run(sess, x) - model(torch.from_numpy(x)).numpy()).max()) for x in inputs[:32]]
    if max(gaps) > 1e-3:
        raise DistilleryError(f"the exported model differs from PyTorch by {max(gaps):.2g}. Not usable.")
    info = {
        "onnx_bytes": (folder / "model.onnx").stat().st_size,
        "opset": cfg.export.opset,
        "largest_difference_from_pytorch": max(gaps),
        "compared_on": len(gaps),
    }
    if cfg.export.quantize:
        quantize_onnx(folder / "model.onnx", folder / "model-int8.onnx", inputs)
        info |= {
            "int8_bytes": (folder / "model-int8.onnx").stat().st_size,
            "calibration_photos": len(inputs),
            "calibration_split": "train",
        }
    log(f"train: exported {folder / 'model.onnx'} ({info['onnx_bytes'] / 1e6:.1f} MB)")
    return info


def train(
    cfg: Config, replace: bool = False, only: list[str] | None = None, log=print, stop_after: int | None = None
) -> dict:
    labelled = require(cfg.run_dir, "label")
    everything, results = load_manifest(cfg), {}
    split = {s: [r for r in everything if r["split"] == s] for s in ("train", "dev")}
    raw = {s: load_scores(cfg, s, split[s]) for s in split}
    size = cfg.student.resolution
    for name, recipe in cfg.recipes.items():
        if only and name not in only:
            continue
        inputs = {
            "label": labelled["fingerprint"],
            "scores": file_digest(cfg.run_dir / "label" / "scores-train.npz"),
            "outputs": outputs_for(cfg, recipe),
            "student": cfg.student.model_dump(mode="json"),
            "recipe": recipe.model_dump(mode="json", exclude={"workers"}),
            "seed": cfg.seed,
            "export": cfg.export.model_dump(mode="json", include={"opset", "quantize", "calibration_images"}),
        }
        stage = Stage(cfg.run_dir, f"train/{name}", inputs)
        if replace:
            stage.set_aside()
        elif stage.finished():
            log(f"train[{name}]: already done ({stage.dir})")
            results[name] = read_json(stage.receipt)["summary"]
            continue
        data = training_set(cfg, recipe, split["train"], raw["train"])
        dev = dev_set(cfg, recipe, split["dev"], raw["dev"])
        present = Counter(data["hard"].tolist())
        empty = [o for i, o in enumerate(inputs["outputs"]) if not present[i]]
        if empty:
            raise DistilleryError(
                f"train[{name}]: no training photos were labelled {', '.join(empty)}. "
                "Look at the label stage's contact sheets, then adjust prompts or filters."
            )
        if not len(dev["pick"]):
            raise DistilleryError("no dev photos survived the target filter")
        folder = stage.begin()
        data["views"] = views(cfg, split["train"], round(size * 8 / 7), log)
        dev_views = views(cfg, split["dev"], size, log)
        data |= {
            "dev_views": np.asarray(dev_views)[dev["pick"]],
            "dev_hard": dev["hard"],
            "dev_z": dev["z"],
            "dev_truth": dev["truth"],
        }
        write_json(folder / "training-ids.json", [split["train"][i]["id"] for i in data["pick"]])
        summary = fit(cfg, name, recipe, folder, stage.fingerprint, data, log, stop_after)
        summary |= {
            "recipe": recipe.model_dump(mode="json"),
            "export": finalize(cfg, folder, inputs["outputs"], split["train"], data["pick"], log),
        }
        (folder / "last.pt").unlink()  # only needed to resume
        stage.finish(summary)
        results[name] = summary
    # Every finished student, including ones trained by an earlier command.
    receipts = {n: cfg.run_dir / "train" / n / "stage.json" for n in cfg.recipes}
    write_json(
        cfg.run_dir / "train" / "comparison.json",
        {n: read_json(p)["summary"] for n, p in receipts.items() if p.exists()},
    )
    return results
