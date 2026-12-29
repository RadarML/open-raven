"""Where is object azimuth lost? Diagnostics of a trained RAVEN on validation frames.

    uv run diagnose.py --run /data0/projects/open-raven/runs/baseline

Two measurements on validation frames with labelled objects, written to
``<run>/diagnostics_val.json`` and printed:

1. **Localisation at the labels.** For every labelled object, the strongest
   cell of a map within 0.3 m of the object's range gives an azimuth, and the
   strongest cell along the object's azimuth gives a range. The maps are the
   model's detection score and, as a reference that needs no learning, the
   power of a classical range-azimuth spectrum from the dataset SDK's
   AWR1843AOP processing (range FFT, Doppler FFT, TDM Doppler correction, angle
   FFT over the three transmitters that span azimuth; power summed over
   Doppler and elevation). The FFT's azimuth axis is used with the sign that
   matches the labels (both are reported). Chance level: the same predictions
   shuffled across objects.
2. **Probes.** In frames with exactly one object, ridge and 15-nearest-neighbour
   regressions predict the object's range and azimuth from the model's
   features at three depths: the pooled receiver features (stage 1, averaged
   over chirps), and the chirp latents (averaged over chirps, and the last
   one). Folds are formed by trace, so no trace is both fitted and scored.
   R^2 <= 0 means a feature predicts no better than the mean.
"""

import argparse
import json
import os

import numpy as np
import torch
import xwr.rsp.numpy

from raven.engine import Experiment, loader, pick_device, prepare
from raven.model import Raven

N_AZIMUTH = 64  # angle FFT size
RANGE_WINDOW = 0.3  # m: cells this close to an object's range count as "at its range"


def fft_power(x: np.ndarray) -> np.ndarray:
    """Range-azimuth power ``(batch, azimuth, range)`` of model inputs
    ``(batch, chirps, 12, samples, 2)`` (TX-major channels, background removed)."""
    rsp = xwr.rsp.numpy.AWR1843AOP(
        window=True, size={"azimuth": N_AZIMUTH}, doppler_correction=True
    )
    c = (x[..., 0] + 1j * x[..., 1]).astype(np.complex64)
    c = c.reshape(*c.shape[:2], 3, 4, c.shape[-1])  # (batch, slow, tx, rx, fast)
    spectrum = rsp.elevation_azimuth(rsp.doppler_correction(rsp.doppler_range(c)))
    return (np.abs(spectrum) ** 2).sum(axis=(1, 2))


def strongest(power: np.ndarray, ranges: np.ndarray, azimuths: np.ndarray, obj, fov: float):
    """Azimuth of the strongest cell at the object's range (within the field of
    view), and range of the strongest cell along its azimuth."""
    r, az = obj
    band = power[np.abs(ranges - r) < RANGE_WINDOW]  # (rows, azimuth)
    band = np.where(np.abs(azimuths) <= fov / 2, band, -np.inf)
    col = power[:, np.argmin(np.abs(azimuths - az))]
    return azimuths[np.unravel_index(band.argmax(), band.shape)[1]], ranges[col.argmax()]


def localisation(pred: np.ndarray, truth: np.ndarray, tolerance: float, rng) -> dict:
    """Median error, share within `tolerance`, and the median error of the
    same predictions shuffled across objects (chance level)."""
    error = np.abs(pred - truth)
    shuffled = [np.median(np.abs(rng.permutation(pred) - truth)) for _ in range(200)]
    return {
        "median_error": float(np.median(error)),
        "within_tolerance": float(np.mean(error < tolerance)),
        "tolerance": tolerance,
        "shuffled_median_error": float(np.median(shuffled)),
    }


def probe(features: np.ndarray, target: np.ndarray, groups: np.ndarray, method: str) -> dict:
    """Cross-validated R^2 and median absolute error of predicting `target`
    ``(n, 2)`` (range, azimuth) from `features`, with folds by `groups`."""
    rng = np.random.default_rng(0)
    traces = rng.permutation(np.unique(groups))
    fold = np.array([{t: i % 8 for i, t in enumerate(traces)}[g] for g in groups])
    pred = np.zeros_like(target)
    for k in range(8):
        test, fit = fold == k, fold != k
        if not test.any():
            continue
        mean, std = features[fit].mean(0), features[fit].std(0) + 1e-9
        a, b = (features[fit] - mean) / std, (features[test] - mean) / std
        if method == "knn":
            nearest = np.argsort(((b[:, None] - a[None]) ** 2).sum(-1), axis=1)[:, :15]
            pred[test] = target[fit][nearest].mean(1)
        else:  # ridge
            centre = target[fit].mean(0)
            w = np.linalg.solve(
                a.T @ a + 10.0 * a.shape[1] * np.eye(a.shape[1]), a.T @ (target[fit] - centre)
            )
            pred[test] = b @ w + centre
    r2 = 1 - ((pred - target) ** 2).sum(0) / ((target - target.mean(0)) ** 2).sum(0)
    error = np.median(np.abs(pred - target), axis=0)
    return {
        "range_r2": float(r2[0]),
        "azimuth_r2": float(r2[1]),
        "range_error_m": float(error[0]),
        "azimuth_error_deg": float(error[1]),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", required=True, help="run directory")
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--frames", type=int, default=800, help="validation frames with objects")
    parser.add_argument("--stride", type=int, default=8, help="validation frame stride")
    args = parser.parse_args()

    experiment = Experiment.load(os.path.join(args.run, "config.yaml"))
    grid, device = experiment.grid, pick_device()
    checkpoint = torch.load(os.path.join(args.run, args.checkpoint), map_location="cpu")
    model = Raven(experiment.model).to(device).eval()
    model.load_state_dict(checkpoint["model"])

    frames = experiment.dataset(experiment.splits["val"], args.stride)
    with_objects = [i for i in range(len(frames)) if len(frames.objects(i))]
    rng = np.random.default_rng(1)
    pick = sorted(rng.choice(with_objects, min(args.frames, len(with_objects)), replace=False))
    batches = loader(torch.utils.data.Subset(frames, pick), 4, 4)

    det_ranges, det_azimuths = grid.centers(grid.det_shape)
    fft_ranges = (np.arange(512) + 0.5) * grid.range_max / 512
    fft_azimuths = np.degrees(
        np.arcsin(np.clip(2 * np.fft.fftshift(np.fft.fftfreq(N_AZIMUTH)), -1, 1))
    )
    objects, found = [], {"model": [], "fft": [], "fft_mirrored": []}
    single = {
        "target": [],
        "trace": [],
        "receiver features": [],
        "latent (mean)": [],
        "latent (last)": [],
    }
    position = 0  # frames are loaded in the order of `pick`
    for batch in batches:
        b = prepare(batch, grid, device)
        features = model.channel_encoder(model.front(b["x"]))
        latents = model.chirp_encoder(model.mixer(features))
        score = torch.sigmoid(model.decode(latents)[latents.shape[1]]["det"][:, 0]).cpu().numpy()
        power = fft_power(b["x"].cpu().numpy())
        for k in range(len(score)):
            labelled = b["objects"][k, : b["n_objects"][k]].cpu().numpy()
            for obj in labelled:
                objects.append(obj)
                found["model"].append(
                    strongest(score[k], det_ranges, det_azimuths, obj, grid.azimuth_fov)
                )
                for name, sign in (("fft", 1), ("fft_mirrored", -1)):
                    found[name].append(
                        strongest(
                            power[k].T, fft_ranges, sign * fft_azimuths, obj, grid.azimuth_fov
                        )
                    )
            if len(labelled) == 1:
                single["target"].append(labelled[0])
                single["trace"].append(frames.index[pick[position], 0])
                single["receiver features"].append(features[k].mean(0).flatten().cpu().numpy())
                single["latent (mean)"].append(latents[k].mean(0).cpu().numpy())
                single["latent (last)"].append(latents[k, -1].cpu().numpy())
            position += 1

    truth = np.array(objects)
    result = {
        "checkpoint": args.checkpoint,
        "step": int(checkpoint["step"]),
        "frames": len(pick),
        "objects": len(truth),
        "single_object_frames": len(single["target"]),
        "localisation": {},
        "probes": {},
    }
    for name, pairs in found.items():
        pairs = np.array(pairs)
        result["localisation"][name] = {
            "azimuth": localisation(pairs[:, 0], truth[:, 1], 10.0, rng),
            "range": localisation(pairs[:, 1], truth[:, 0], 1.0, rng),
        }
    target, traces = np.array(single["target"]), np.array(single["trace"])
    for name in ("receiver features", "latent (mean)", "latent (last)"):
        x = np.array(single[name])
        result["probes"][name] = {m: probe(x, target, traces, m) for m in ("ridge", "knn")}

    with open(os.path.join(args.run, "diagnostics_val.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(f"{len(pick)} validation frames, {len(truth)} objects (checkpoint step {result['step']})")
    for name, scores in result["localisation"].items():
        a, r = scores["azimuth"], scores["range"]
        print(
            f"  {name:13s} azimuth: median error {a['median_error']:5.1f} deg"
            f" (shuffled {a['shuffled_median_error']:5.1f}),"
            f" within 10 deg {a['within_tolerance']:5.1%} | range: median error"
            f" {r['median_error']:4.2f} m (shuffled {r['shuffled_median_error']:4.2f})"
        )
    print(f"probes on {len(target)} single-object frames:")
    for name, scores in result["probes"].items():
        for method, p in scores.items():
            print(
                f"  {name:18s} {method:5s}: range R2 {p['range_r2']:5.2f} |"
                f" azimuth R2 {p['azimuth_r2']:5.2f}"
                f" (median error {p['azimuth_error_deg']:4.1f} deg)"
            )


if __name__ == "__main__":
    main()
