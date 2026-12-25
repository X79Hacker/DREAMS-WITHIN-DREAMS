import pandas as pd
from pathlib import Path

root = Path(r"C:\DWD_Physical")

for dataset in ["raw", "board"]:
    df = pd.read_csv(
        root / f"scores_trial05_{dataset}" / "scores.csv"
    )

    print("\n" + "=" * 85)
    print("DATASET:", dataset.upper())
    print("Total records:", len(df))
    print("Budget violations:", (df.bytes > df.budget).sum())
    print("=" * 85)

    summary = df.groupby(["budget", "method"]).agg(
        F1=("F1", "mean"),
        HR=("history_recall", "mean"),
        Bytes=("bytes", "mean"),
        Latency_ms=("ms", "mean"),
        HR_samples=("history_recall", "count")
    )

    print(summary.round(4).to_string())

    hr = summary["HR"].unstack()
    f1 = summary["F1"].unstack()

    print("\nHISTORICAL RECALL IMPROVEMENT (pp)")
    print(hr.sub(hr["quadratic"], axis=0).round(4).to_string())

    print("\nF1 IMPROVEMENT (pp)")
    print(f1.sub(f1["quadratic"], axis=0).round(4).to_string())

    print("\nBEST METHOD BY HISTORICAL RECALL")
    for budget, row in hr.iterrows():
        best = row.max()
        winners = row.index[row == best].tolist()
        print(budget, "B:", ", ".join(winners),
              "| HR:", round(best, 4))

    summary.to_csv(root / f"trial05_{dataset}_summary.csv")

