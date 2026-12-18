from pathlib import Path
import sys, hashlib
import cells


def digest(f):
    with open(f, "rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def extract(raw, dest):
    for name, sha in [
        (
            "cell_eocv2.zip",
            "95de03af7d73efdeed97fcd13fbdca2eeabe85b2971b08394b665c8639b3e140",
        ),
        (
            "cell_plsv2.zip",
            "2a67cd36cf012b635754e207b6b665d16efb7b53c943ef7479f4d4caf6a8432b",
        ),
    ]:
        if digest(raw / name) != sha:
            raise ValueError(name)
    cap = cells.build_capacity(raw)
    res, blocks = cells.build_resistance(raw)
    b = cells.attach_capacity_context(res, cap)
    assert len(cap) == 3999 and len(res) == len(b) == 3580 and len(blocks) == 40583
    b["q"] = b.reconstructed_capacity_retention
    b["r"] = b.r10_rel
    b["original"] = b.q.between(0.8254, 1) & b.r.between(1, 1.1238)
    assert b.original.sum() == 1435 and b.cell_key.nunique() == 228
    print(
        len(cap),
        len(blocks),
        len(b),
        b.original.sum(),
        b.cell_key.nunique(),
        b.groupby("cell_key").capacity_context_timestamp_s.nunique().sum(),
    )
    cap.to_csv(dest / "capacity.csv", index=False)
    blocks.to_csv(dest / "blocks.csv", index=False)
    b.to_csv(dest / "battery.csv", index=False)


if __name__ == "__main__":
    extract(*map(Path, sys.argv[1:]))
