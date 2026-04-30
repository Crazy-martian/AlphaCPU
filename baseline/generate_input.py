#!/usr/bin/env python3
import argparse
import random
import sys


def write_matrix_csv(path, rows, cols):
    with open(path, "w") as f:
        for i in range(rows):
            row_vals = [random.uniform(-1.0, 1.0) for _ in range(cols)]
            f.write(",".join(f"{v:.6f}" for v in row_vals))
            if i + 1 < rows:
                f.write("\n")


def main():
    parser = argparse.ArgumentParser(
        description="Generate random matrix CSV inputs for AlphaCPU."
    )
    parser.add_argument("M", type=int, help="Rows of matrix A (multiple of 128)")
    parser.add_argument("N", type=int, help="Cols of A / rows of B (multiple of 128)")
    parser.add_argument("K", type=int, help="Cols of matrix B (multiple of 128)")
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="matrix",
        help='Output filename prefix (default: "matrix")',
    )
    args = parser.parse_args()

    for name, val in [("M", args.M), ("N", args.N), ("K", args.K)]:
        if val <= 0 or val % 128 != 0:
            print(f"Error: {name} must be a positive multiple of 128, got {val}")
            sys.exit(1)

    random.seed(args.seed)

    a_path = f"{args.prefix}_A_{args.M}x{args.N}.csv"
    b_path = f"{args.prefix}_B_{args.N}x{args.K}.csv"

    print(f"Generating A ({args.M}x{args.N}) -> {a_path}")
    write_matrix_csv(a_path, args.M, args.N)

    print(f"Generating B ({args.N}x{args.K}) -> {b_path}")
    write_matrix_csv(b_path, args.N, args.K)

    print("Done.")
    print(f"\nRun AlphaCPU with:")
    print(f"  ./alphaCPU {a_path} {args.M} {args.N} {args.K}")


if __name__ == "__main__":
    main()
