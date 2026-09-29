import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from common import cfg


DROP = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT"]
CHUNK_SIZE = 250_000


def process_chunk(chunk):
    """Clean one CSV chunk and return the processed chunk."""
    
    # Remove identifier / ephemeral-port columns
    drop_cols = [x for x in DROP if x in chunk.columns]
    chunk = chunk.drop(columns=drop_cols)

    # Get feature columns
    feats = [x for x in chunk.columns if x not in ("Label", "Attack")]

    # Convert features to numeric float32
    for x in feats:
        chunk[x] = pd.to_numeric(chunk[x], errors="coerce").astype("float32")

    # Replace infinity with NaN
    chunk[feats] = chunk[feats].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove invalid rows
    chunk = chunk.dropna()

    # Label must be integer
    chunk["Label"] = pd.to_numeric(
        chunk["Label"],
        errors="coerce"
    )

    chunk = chunk.dropna(subset=["Label"])
    chunk["Label"] = chunk["Label"].astype("int8")

    return chunk


def load_and_sample(path, cap_attack, cap_benign, seed):
    """
    Read a potentially large CSV in chunks and keep only the
    required number of rows from each Attack class.
    """

    path = Path(path)

    # Parquet is small enough to load directly
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
        return process_chunk(df)

    # Store sampled rows for each attack class
    samples = {}

    total_rows = 0
    valid_rows = 0

    print(f"Reading: {path}")
    print(f"Chunk size: {CHUNK_SIZE:,}")

    reader = pd.read_csv(
        path,
        chunksize=CHUNK_SIZE,
        low_memory=False
    )

    for chunk_no, chunk in enumerate(reader, start=1):

        total_rows += len(chunk)

        chunk = process_chunk(chunk)

        valid_rows += len(chunk)

        if len(chunk) == 0:
            continue

        # Process each Attack category separately
        for attack_name, group in chunk.groupby("Attack"):

            if str(attack_name).lower() == "benign":
                cap = cap_benign
            else:
                cap = cap_attack

            if attack_name not in samples:
                samples[attack_name] = []

            current_count = sum(len(x) for x in samples[attack_name])

            remaining = cap - current_count

            if remaining <= 0:
                continue

            # Randomly sample only what we still need
            n = min(len(group), remaining)

            sampled = group.sample(
                n=n,
                random_state=seed + chunk_no
            )

            samples[attack_name].append(sampled)

        if chunk_no % 10 == 0:
            current_total = sum(
                len(x)
                for groups in samples.values()
                for x in groups
            )

            print(
                f"Chunk {chunk_no}: "
                f"read={total_rows:,}, "
                f"valid={valid_rows:,}, "
                f"kept={current_total:,}"
            )

    # Combine sampled data
    parts = []

    for attack_name, groups in samples.items():

        if not groups:
            continue

        group = pd.concat(groups, ignore_index=True)

        if str(attack_name).lower() == "benign":
            cap = cap_benign
        else:
            cap = cap_attack

        # Final safety cap
        if len(group) > cap:
            group = group.sample(
                n=cap,
                random_state=seed
            )

        if len(group) < 10:
            print(
                f"[WARN] dropping tiny class "
                f"'{attack_name}' ({len(group)} rows)"
            )
            continue

        parts.append(group)

    if not parts:
        raise RuntimeError("No valid data was collected.")

    df = pd.concat(parts, ignore_index=True)

    # Remove duplicate rows after sampling
    before = len(df)
    df = df.drop_duplicates()
    print(f"Dropped duplicates: {before - len(df):,}")

    # Shuffle
    df = df.sample(
        frac=1,
        random_state=seed
    ).reset_index(drop=True)

    print("\nFinal class distribution:")
    print(df["Attack"].value_counts())

    print(f"\nFinal dataset shape: {df.shape}")

    return df


def main(name):

    if len(sys.argv) != 2:
        print("Usage: python src\\prepare.py unsw")
        print("   or: python src\\prepare.py cic18")
        sys.exit(1)

    c = cfg()
    seed = c["seed"]

    if name not in c["datasets"]:
        raise ValueError(
            f"Unknown dataset '{name}'. "
            f"Available: {list(c['datasets'].keys())}"
        )

    path = c["datasets"][name]["path"]

    df = load_and_sample(
        path=path,
        cap_attack=c["cap_attack"],
        cap_benign=c["cap_benign"],
        seed=seed
    )

    # Make sure both required columns exist
    assert "Attack" in df.columns
    assert "Label" in df.columns

    # Check that both classes exist
    if df["Label"].nunique() < 2:
        raise RuntimeError(
            "Dataset does not contain both benign and attack labels."
        )

    # Stratified train/test split
    train_df, test_df = train_test_split(
        df,
        test_size=c["test_size"],
        stratify=df["Attack"],
        random_state=seed
    )

    # Create output directory
    output_dir = Path("data/processed")
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    train_path = output_dir / f"{name}_train.parquet"
    test_path = output_dir / f"{name}_test.parquet"

    # Save
    train_df.to_parquet(
        train_path,
        index=False
    )

    test_df.to_parquet(
        test_path,
        index=False
    )

    print("\n================================")
    print("Preparation complete")
    print("================================")
    print(f"Dataset : {name}")
    print(f"Train   : {len(train_df):,}")
    print(f"Test    : {len(test_df):,}")
    print(f"Train file: {train_path}")
    print(f"Test file : {test_path}")


if __name__ == "__main__":
    main(sys.argv[1])