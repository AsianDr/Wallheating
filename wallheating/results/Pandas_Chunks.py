import sys
import pandas as pd

def main():
    path = sys.argv[1]
    chunk_size = int(sys.argv[2])

    total = 0.0

    for chunk in pd.read_csv(path, chunksize=chunk_size):
        # Filter precipitation rows
        precip = chunk[chunk["parameterId"] == "precip_past1h"]
        total += precip["value"].sum()

    print(total)

if __name__ == "__main__":
    main()