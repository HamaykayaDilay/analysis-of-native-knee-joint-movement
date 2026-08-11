import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def analyze(df: pd.DataFrame, results_path: Path, save=True):
    # drop rows with nan
    df = df.dropna()

    # set index
    df = df.set_index("flexion-angle")

    group_cols = ["flexion-angle", "status", "checkup"]
    result_cols = ["axial-rotation", "lateral-deepest-point", "medial-deepest-point", "lateral-frontal-point",
                   "medial-frontal-point"]

    # compute means
    df_mean = (
        df.groupby(group_cols)[
            [
                "axial-rotation",
                "lateral-deepest-point",
                "medial-deepest-point",
                "medial-frontal-point",
                "lateral-frontal-point",
            ]
        ]
        .mean()
        .reset_index()
        .rename(columns={
            col: f"{col}-mean" for col in result_cols
        })
    )

    df_mean = df_mean.set_index("flexion-angle")

    df_std = (
        df.groupby(group_cols)[
            [
                "axial-rotation",
                "lateral-deepest-point",

                "medial-deepest-point",
                "medial-frontal-point",
                "lateral-frontal-point",
            ]
        ]
        .std()
        .reset_index()
        .rename(columns={
            col: f"{col}-std" for col in result_cols
        })
    )
    df_std = df_std.set_index("flexion-angle")

    # combine mean and std data into single df - this produces for each result col in df_mean/std two result cols: cols-mean and cols-std
    df_combined = df_mean.merge(
        df_std,
        on=group_cols
    )

    df_combined["sample-size"] = (
        df.groupby(group_cols)
        .size()
        .to_numpy()
    )

    global_sample_size = df_combined['sample-size'].max()

    # merge df to have mean and std in single column for each result col

    # add all columns of df_mean to df_merged but the ones for result_cols +"-mean"
    mean_cols = [f"{col}-mean" for col in result_cols]

    other_cols = [
        col for col in df_mean.columns
        if col not in mean_cols
    ]

    df_merged = df_mean[other_cols].copy()

    for stem in result_cols:
        column_name_mean = stem + "-mean"
        column_name_std = stem + "-std"

        mean_str = df_mean[column_name_mean].map(lambda x: f"{x:.2f}")
        std_str = df_std[column_name_std].map(lambda x: f"{x:.2f}")

        df_merged[stem] = mean_str + " ± " + std_str

    df_merged.index = df_mean.index.copy()

    # pivotize df_combined so that the values of rows state, version, repetition become  rows instead
    df_combined_pivot = df_combined.pivot(columns=['status', 'checkup'],
                                          values=['axial-rotation-mean', 'axial-rotation-std',
                                                  'lateral-deepest-point-mean',
                                                  'lateral-deepest-point-std', 'medial-deepest-point-mean',
                                                  'medial-deepest-point-std', 'medial-frontal-point-mean',
                                                  'medial-frontal-point-std', 'lateral-frontal-point-mean',
                                                  'lateral-frontal-point-std'])

    # rename result columns for readability
    df_combined_pivot.columns = [f"{value}-{status}-{checkup}" for value, status, checkup in df_combined_pivot.columns]
    df_combined_pivot.to_csv(
        "df_combined_pivot.csv",
        index=True,
    )

    # save to .pickle to save datastructure
    if save: df_combined_pivot.to_csv(results_path / "df_cobmined_pivot.csv")

    # pivotize df_merged so that the values of rows state, version, repetition become  rows instead
    df_merged_pivot = df_merged.pivot(columns=['status', 'checkup'],
                                      values=result_cols)

    # rename result columns for readability
    df_merged_pivot.columns = [f"{value}-{status}-{checkup}" for value, status, checkup in df_merged_pivot.columns]

    # save to csv for interop with latex
    if save: df_merged_pivot.to_csv(results_path / "df_merged_pivot.csv")

    return df_combined_pivot, df_merged_pivot, global_sample_size


def column_to_human(column: str):
    human = column.replace("-", " ")

    return human


def plot_motion(df: pd.DataFrame, motion: str, path: Path, save: bool = True, show: bool = False, markersize: int = 4,
                markevery: int = 1):
    # normalize
    df = df - df.loc[0]

    # only look for flexion angle <=80 (because of volatility afterward, prob because of too few data points)
    df = df[df.index <= 80]

    # find all columns in dataframe that start with motion
    motion_cols = df.columns[df.columns.str.startswith(motion)]

    # remove any row that contains a NaN to get meaningful statistic
    df_motion = df[motion_cols].dropna()

    healthy_mean_cols = [col for col in motion_cols
                         if col.split("-")[-3] == "mean"
                         and col.split("-")[-2] == "H"]
    # reorder for plot label
    healthy_mean_cols[0], healthy_mean_cols[-1] = healthy_mean_cols[-1], healthy_mean_cols[0]

    injured_mean_cols = [col for col in motion_cols
                         if col.split("-")[-3] == "mean"
                         and col.split("-")[-2] == "I"]
    # reorder for plot label
    injured_mean_cols[0], injured_mean_cols[-1] = injured_mean_cols[-1], injured_mean_cols[0]

    # define colors
    colors_healthy = [
        "#0072B2",  # blue
        "#D55E00",  # vermillion
        "#009E73",  # green
    ]
    colors_injured = [
        "#CC79A7",  # purple/pink
        "#E69F00",  # orange
        "#56B4E9",  # light blue
    ]

    label_motion = motion.replace("-", " ").title()

    label_title_vec = motion.split("-")
    label_title_vec_captialized = [elem.capitalize() for elem in label_title_vec]
    label_title = " ".join(label_title_vec_captialized)

    # plot
    fig, ax = plt.subplots()

    # Healthy mean: circle markers
    for col, color in zip(healthy_mean_cols, colors_healthy):
        version = col.split("-")[-1]
        ax.plot(df_motion.index, df_motion[col], marker="o", markersize=markersize, markevery=markevery,
                label=f"Healthy {version}", linestyle="-", color=color)

        ax.fill_between(
            df_motion.index,
            df_motion[col] - df_motion[col.replace("mean", "std")],
            df_motion[col] + df_motion[col.replace("mean", "std")],
            color=color,
            alpha=0.2,
        )

    # Injured mean: triangle markers
    for col, color in zip(injured_mean_cols, colors_injured):
        version = col.split("-")[-1]
        ax.plot(df_motion.index, df_motion[col], marker="x", markersize=markersize, markevery=markevery,
                label=f"Injured {version}", linestyle="-", color=color)

        ax.fill_between(
            df_motion.index,
            df_motion[col] - df_motion[col.replace("mean", "std")],
            df_motion[col] + df_motion[col.replace("mean", "std")],
            color=color,
            alpha=0.2,
        )

    plt.title(f"Normalized Mean ± Std of {label_title}")
    ax.set_xlabel("Flexion Angle [°]")
    ax.set_ylabel(f"{label_motion} [mm]")
    ax.legend()

    if save: plt.savefig(path / f"{motion}.svg")
    if show: plt.show()
