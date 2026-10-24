#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import numpy as np
from nptdms import TdmsFile


def tdms_to_npz(input_path: Path, output_path: Path) -> None:
    tdms_file = TdmsFile.read(input_path)
    arrays = {}
    metadata = {}

    for group in tdms_file.groups():
        for channel in group.channels():
            key = f"{group.name}/{channel.name}".replace("/", "__")
            arrays[key] = np.asarray(channel[:])
            metadata[key] = {
                "group": group.name,
                "channel": channel.name,
                "properties": {
                    str(name): str(value)
                    for name, value in channel.properties.items()
                },
            }

    arrays["__metadata__"] = np.array(json.dumps(metadata), dtype=object)
    np.savez_compressed(output_path, **arrays)

    print(f"Converted {input_path} to {output_path}")
    print(f"Saved {len(arrays) - 1} channels.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a TDMS file to a compressed NPZ file."
    )
    parser.add_argument("input", type=Path, help="Input TDMS file")
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        help="Output NPZ file; defaults to the input name with .npz extension",
    )
    args = parser.parse_args()

    output_path = args.output or args.input.with_suffix(".npz")
    tdms_to_npz(args.input, output_path)


if __name__ == "__main__":
    main()