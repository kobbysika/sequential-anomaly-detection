import argparse
import csv
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from sequential_anomaly.cli.prepare_data import _write_jsonl
from sequential_anomaly.data.schema import COLUMN_INDEX
from sequential_anomaly.data.sequences import build_windows, group_rows
from sequential_anomaly.data.split import (
    NORMAL_DESTINATION_IPS, NORMAL_SENDER_IPS, VICTIM_IPS,
)
from sequential_anomaly.data.vocabulary import EventVocabulary


def read_flows(paths):
    # Include each original flow once if it qualified for either legacy partition.
    senders = set(NORMAL_SENDER_IPS)
    destinations = set(NORMAL_DESTINATION_IPS + VICTIM_IPS)
    for path in paths:
        print(f"Reading {path}", flush=True)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.reader(stream):
                if not row:
                    continue
                src = row[COLUMN_INDEX["srcip"]]
                dst = row[COLUMN_INDEX["dstip"]]
                if src in senders or dst in destinations:
                    yield row


def split_groups(groups):
    normal = sorted((g for g in groups if not g.is_anomalous), key=lambda g: g.group_id)
    attacks = sorted((g for g in groups if g.is_anomalous), key=lambda g: g.group_id)
    rng = random.Random(42)
    rng.shuffle(normal)
    rng.shuffle(attacks)

    train_end = int(0.70 * len(normal))
    val_end = train_end + int(0.15 * len(normal))
    middle = len(attacks) // 2
    return {
        "train": normal[:train_end],
        "val_normal": normal[train_end:val_end],
        "val_anomalous": attacks[:middle],
        "test_normal": normal[val_end:],
        "test_anomalous": attacks[middle:],
    }


def windows(groups):
    for group in groups:
        yield from build_windows(group, sequence_length=10)


def main():
    parser = argparse.ArgumentParser(description="Prepare group-disjoint UNSW-NB15 data")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("csvs", nargs=4, type=Path)
    args = parser.parse_args()
    paths = [p.resolve(strict=True) for p in args.csvs]
    if len(set(paths)) != 4 or args.output.exists():
        parser.error("Supply four distinct raw files and a new output directory.")

    groups = group_rows(read_flows(paths), window_minutes=15, keyset=0, packet_divisor=100)
    parts = split_groups(groups)

    # Verify every group belongs to exactly one partition before making windows.
    seen = set()
    for name, members in parts.items():
        ids = {g.group_id for g in members}
        if not ids or len(ids) != len(members) or seen.intersection(ids):
            raise ValueError(f"Empty partition or duplicate group ID in {name}")
        seen.update(ids)
    if len(seen) != len(groups):
        raise ValueError("Some groups were lost during assignment.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        out = Path(temp) / "prepared"
        out.mkdir()
        vocab = EventVocabulary.fit(windows(parts["train"]))
        vocab.save(out / "vocabulary.json")

        counts = {}
        with (out / "group_assignments.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["group_id", "partition", "is_anomalous"])
            for name, members in parts.items():
                for group in members:
                    writer.writerow([group.group_id, name, int(group.is_anomalous)])
                encoded = (vocab.encode_window(w) for w in windows(members))
                count = _write_jsonl(out / f"{name}.jsonl", encoded)
                counts[name] = {"groups": len(members), "windows": count}

        report = {"seed": 42, "overlapping_group_ids": 0,
                  "vocabulary_size": len(vocab), "partitions": counts}
        summary = json.dumps(report, indent=2)
        (out / "summary.json").write_text(summary + "\n")
        out.rename(args.output)
        print(summary, flush=True)


if __name__ == "__main__":
    main()