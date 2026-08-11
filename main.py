import pandas as pd
from pathlib import Path

from utils.pipeline import Pipeline
from utils import global_analysis as ga

source_dir = Path('/home/dhamaykaya/repositories/unnecessary_folders/source/AllMotionFiles_New/')

subject_dirs = {
    d for d in source_dir.iterdir()
    if d.is_dir() and d.stem.isdigit()
}
subject_dirs = sorted([dir for dir in subject_dirs])

analyses = []

df = pd.DataFrame()

for dir in subject_dirs:
    patient_id = dir.stem
    print(f'Start Analysis for patient {patient_id}')

    analysis = Pipeline(dir)

    analysis.load()
    analysis.preprocess()
    analysis.transform_to_tibial_system()
    analysis.transform_to_reference_tibial_system()
    analysis.correct_translations()
    analysis.smooth_tait_bryan()
    analysis.plot_smoothing_comparison()
    analysis.start_motioncycle_at_zero()
    analysis.compute_extremal_points()
    analysis.fit_logspiral()
    analysis.plot_logspiral()
    analysis.compute_pivots()
    analysis.plot_pivots()
    analysis.plot_comparisons(checkup_1='Pr', status_1='H', checkup_2='Pr', status_2='I')
    analysis.plot_comparisons(checkup_1='Pr', status_1='I', checkup_2='1Fu', status_2='I')
    analysis.plot_comparisons(checkup_1='Pr', status_1='I', checkup_2='2Fu', status_2='I')
    analysis.plot_comparisons(checkup_1='2Fu', status_1='H', checkup_2='2Fu', status_2='I')
    # analysis.save_csv()

    # build dataframe for global analysis
    df_patient = analysis.get_patiend_df()
    df_patient['patient'] = analysis.patient_id
    df = pd.concat([df, df_patient], ignore_index=True)

    analyses.append(analysis)

print(type(df.index))
print(df.index.is_unique)
print(df.index)
# drop bad data
df = df.drop(df[(df["patient"] == "05") & (df["status"] == "H")].index)
df = df.drop(
    df[(df["patient"] == "05") & (df["checkup"] == "1Fu") & (df["repetition"] == 3) & (df["status"] == "I")].index)
df = df.drop(
    df[(df["patient"] == "18") & (df["checkup"] == "Pr") & (df["status"] == "H") & (df["repetition"] == 3)].index)

results_path = Path('target/results')
results_path.mkdir(parents=True, exist_ok=True)

# uncomment to read/write csv
# df.to_csv(results_path /'results_global_raw.csv')
# df = pd.read_csv(results_path /'results_global_raw.csv')

df_plotting, _, sample_size = ga.analyze(df, results_path)
print(f'sample size is {sample_size}')

plots_path = Path('target/plots/global')
plots_path.mkdir(parents=True, exist_ok=True)

ga.plot_motion(df_plotting, "axial-rotation", plots_path)
ga.plot_motion(df_plotting, "lateral-deepest-point", plots_path)
ga.plot_motion(df_plotting, "medial-deepest-point", plots_path)
ga.plot_motion(df_plotting, "lateral-frontal-point", plots_path)
ga.plot_motion(df_plotting, "medial-frontal-point", plots_path)

print("Analysis done.")
