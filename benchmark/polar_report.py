"""Count scalar matrix-product terms and separate startup from steady D12 timings."""
import argparse
import json
from statistics import median
from zipfile import ZipFile


def products():
    # Unit = one 768x768 matrix product. Count all entries of diagonal tiles.
    triangle = 21 / 36
    square = 48 * 5 * (2 * triangle + 1)
    # Each chunk starts with a rectangular Gram and ends with a rectangular
    # transform. Each interior transition adds M*G, (M*G)*M.T and M*acc.
    def rectangular(chunks, mirrored):
        transitions = 5 - chunks
        factor = triangle if mirrored else 1
        return 24 * (4 * chunks * (triangle + 1) + chunks * triangle
                     + transitions * 4 * factor)

    return {name: round((square + rectangular(chunks, mirrored)) * 768**3)
            for name, chunks, mirrored in (("compact", 2, False), ("polar", 1, True))}


def summarize(row, switch):
    split = max(0, switch - row["warmup_steps"])
    samples = row["step_samples_ms"]
    if split >= len(samples):
        raise ValueError("No timed samples after the switch")
    return dict(step_ms=row["step_median_ms"], post_switch_steps=len(samples) - split,
                post_switch_ms=median(samples[split:]),
                before_switch_ms=median(samples[:split]) if split else None,
                muon_ms=row["phases_median_ms"]["optimizer_muon"],
                loss=row["validation_loss"], vram_mib=row["vram"]["peak_active_mib"])


def report(path):
    with ZipFile(path) as archive:
        data = json.loads(archive.read("raw.json"))
    if data["environment"]["ab"] != "polar" or not data["environment"]["complete"] or data["issues"]:
        raise ValueError("Expected a complete, validated --ab polar run")
    runs = data["runs"]
    keys = ("ab/compact_first", "train/d12/float16", "ab/polar_first", "ab/compact_last")
    switch = runs["train/d12/float16/fire_fused"]["native_muon"]["polar_start"]
    return dict(d12_scalar_products_in_gemms_per_update=products(),
                timings={key: summarize(runs[key + "/fire_fused"], switch) for key in keys})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip")
    print(json.dumps(report(parser.parse_args().zip), indent=2))
