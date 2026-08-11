import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

import utils.load as load
import utils.process as process
from utils.datastructures import BoneMotion, KneeMotion, Sample, RawData, Results, ProcessedData, Config
import utils.analyze as analyze


class Pipeline:
    def __init__(self, directory):
        self.directory = Path(directory)

        self.patient_id = self.directory.stem
        self._plots_path = Path('target/plots') / self.patient_id

        # define colors
        self._colors_healthy = [
            "#0072B2",  # blue
            "#D55E00",  # vermillion
            "#009E73",  # green
        ]
        self._colors_injured = [
            "#CC79A7",  # purple/pink
            "#E69F00",  # orange
            "#56B4E9",  # light blue
        ]

        self._colors_healthy_injured = {
            'H': self._colors_healthy,
            'I': self._colors_injured
        }

        self._colors_lateral_medial = {
            'lateral': 'b',
            'medial': 'r'
        }

        self._markers = {
            'H': 'o',
            'I': 'x'
        }

        self._checkup = {
            'Pr': 'Pre-operative',
            '1Fu': '1st Follow-up',
            '2Fu': '2nd Follow-up'
        }

        self._status = {
            'H': 'Healthy',
            'I': 'Injured'
        }

        # set plotting parameters
        prm = {
            'font.size': 16,
            'legend.fontsize': 14,
            'axes.labelsize': 16,
            'axes.titlesize': 20,
            'xtick.labelsize': 16,
            'ytick.labelsize': 16,
        }
        plt.rcParams.update(prm)

    def load(self):
        print("Start loading...")
        # load motion data of patient
        filedirs = load.get_motion_dirs(self.directory)

        # load reference tibia
        reftibia_left_path = self.directory / "Shapesleft" / "Trans.dat"
        reftibia_right_path = self.directory / "Shapesright" / "Trans.dat"

        reftibia_left_rotation, refitiba_left_translation = load.load_dat_file(reftibia_left_path)
        reftibia_right_rotation, refitiba_right_translation = load.load_dat_file(reftibia_right_path)

        self.reftibia_left = BoneMotion(np.expand_dims(reftibia_left_rotation[:100], axis=0),
                                        np.expand_dims(refitiba_left_translation[:100], axis=0),
                                        bone='Crus')

        self.reftibia_right = BoneMotion(np.expand_dims(reftibia_right_rotation[:100], axis=0),
                                         np.expand_dims(refitiba_right_translation[:100], axis=0),
                                         bone='Crus')

        # load surf files
        self.femur_surf_left = load.load_surf_file(self.directory / "Shapesleft" / "FemurTrans.surf")
        self.femur_surf_right = load.load_surf_file(self.directory / "Shapesright" / "FemurTrans.surf")

        self.tibia_surf_left = load.load_surf_file(self.directory / "Shapesleft" / "TibiaTrans.surf")
        self.tibia_surf_right = load.load_surf_file(self.directory / "Shapesright" / "TibiaTrans.surf")

        self.samples = []

        for dir in filedirs:
            # load motion files
            motion_files = load.get_motion_files(dir)

            rotations_tibia, translations_tibia = load.load_motion_file(motion_files[0])
            metadata_tibia = load.metadata_from_path(motion_files[0])

            assert metadata_tibia[
                       'bone'] == 'Crus', f'ERROR. Expected bone Crus, but got {metadata_tibia["bone"]}. Check ordering of files'
            tibia_motion = BoneMotion(rotations_tibia[:100], translations_tibia[:100], metadata_tibia['bone'])
            metadata_tibia.pop('bone')

            rotations_femur, translations_femur = load.load_motion_file(motion_files[1])
            metadata_femur = load.metadata_from_path(motion_files[1])

            assert metadata_femur[
                       'bone'] == 'Femur', f'ERROR. Expected bone Femur, but got {metadata_femur["bone"]}. Check ordering of files'
            femur_motion = BoneMotion(rotations_femur[:100], translations_femur[:100], metadata_femur['bone'])
            metadata_femur.pop('bone')

            # load config if it exists
            try:
                _, x, y, _, _ = load.load_config(dir / "config.dat")
                config = Config(x, y)
            except Exception:
                config = Config()

            assert metadata_tibia == metadata_femur, f'ERROR: Expected matching metadata, but got for tibia: {metadata_tibia} and for femur: {metadata_femur}'
            knee_motion = KneeMotion(tibia_motion, femur_motion, config)

            # construct Sample object
            raw_data = RawData(knee_motion,
                               self.reftibia_left if metadata_tibia['side'] == 'left' else self.reftibia_right,
                               self.femur_surf_left if metadata_femur['side'] == 'left' else self.femur_surf_right,
                               self.tibia_surf_left if metadata_tibia['side'] == 'left' else self.tibia_surf_right)
            processed_data = ProcessedData()
            results = Results()
            sample = Sample(raw_data, processed_data, results, **metadata_tibia)

            self.samples.append(sample)

            # sort samples
            checkup_order = {
                "Pr": 0,
                "1Fu": 1,
                "2Fu": 2,
            }

            self.samples.sort(
                key=lambda l: (
                    l.metadata['status'],
                    checkup_order[l.metadata['checkup']],
                    l.metadata['repetition']
                ))
            print(f"Motion files with metadata {metadata_femur}: loaded")

        print("Loading successfull!")

    def preprocess(self):
        print("Start preprocessing..."
              )
        for sample in self.samples:
            sample.processed_data.knee_motion_orthogonalized = process.orthogonalize_rotations_knee(
                sample.raw_data.knee_motion)
            sample.processed_data.reference_tibia = process.orthogonalize_rotations(
                sample.raw_data.reference_tibia)
            print(f"Sample {sample.metadata}: preprocessed")

        print("Preprocessing successfull!")

    def transform_to_tibial_system(self):
        print("Start transforming to tibial system...")

        for sample in self.samples:
            sample.processed_data.femur_motion = process.transform_bone_to_tibial_system(
                sample.processed_data.knee_motion_orthogonalized)

            # tibia no longer meaningful after transformation
            sample.processed_data.femur_motion.tibia = None
            print(f"Sample {sample.metadata}: transformed to tibial system")

        print("Transform to tibial system successfull!")

    def transform_to_reference_tibial_system(self):
        print("Start transforming to reference tibial system...")

        for sample in self.samples:
            femur = process.transform_bone_to_tibia_reference(sample.processed_data.reference_tibia,
                                                              sample.processed_data.femur_motion)

            sample.processed_data.femur_motion = process.orthogonalize_rotations(femur)

            print(f"Sample {sample.metadata}: transformed to reference tibial system")

        print("Transform to reference tibial system successfull!")

    def correct_translations(self):
        print("Start correcting translations..")

        for sample in self.samples:
            sample.processed_data.femur_motion.translations[:, 0] = sample.raw_data.knee_motion.config.x
            sample.processed_data.femur_motion.translations[:, 1] += sample.raw_data.knee_motion.config.y
            print(
                f"Sample {sample.metadata}: corrected translation by setting x-coordinate to {sample.raw_data.knee_motion.config.x} and adding {sample.raw_data.knee_motion.config.y} to y-coordinate")

        print("Correction of translations successfull!")

    def smooth_tait_bryan(self):
        print("Start smoothing via Tait-Bryan...")

        for sample in self.samples:
            print(F'{sample.metadata=}')

            (sample.processed_data.femur_motion, sample.results.angles,
             sample.processed_data.angles_raw, sample.processed_data.translations_raw,
             sample.processed_data.flexion_original,
             sample.processed_data.flexion_grid) = process.tait_bryan_smoothing(
                sample.processed_data.femur_motion)

            print(f"Sample {sample.metadata} smoothed via Tait-Bryan")

        print("Smoothing via Tait-Bryan successfull!")

    def plot_smoothing_comparison(self, save=True, show=False):

        """Plot raw and smoothed rotations and translations."""
        print("Start plotting smoothing comparisons...")
        for sample in self.samples:

            angles = sample.processed_data.angles_raw
            angles_smoothed = sample.results.angles

            translations = sample.processed_data.translations_raw
            translations_smoothed = sample.processed_data.femur_motion.translations
            flexion_original = sample.processed_data.flexion_original
            flexion_grid = sample.processed_data.flexion_grid

            fig, axes = plt.subplots(2, 3, figsize=(14, 8))

            fig.subplots_adjust(
                hspace=0.4,
                wspace=0.3,
            )

            axes[0, 0].plot(
                angles_smoothed[:, 0],
                flexion_grid - angles_smoothed[:, 0],
                linewidth=2,
                label="smoothed"
            )
            axes[0, 0].plot(
                angles[:, 0],
                flexion_original - angles[:, 0],
                linewidth=2,
                label="raw"
            )
            axes[0, 0].axhline(0, linewidth=2)
            axes[0, 0].set_xlabel("flexion angle")
            axes[0, 0].set_ylabel("Diff. raw-smoothed flex")
            axes[0, 0].set_title("Flexext, raw vs. smoothed", fontsize=14)
            axes[0,0].legend()

            rotation_titles = [
                "Rot. around transf. y-axis, raw vs. sm.",
                "Rot. around transf. z-axis, raw vs. sm.",
            ]

            rotation_labels = [
                "int. rotation",
                "ab-/adduction",
            ]

            for column, angle_index in enumerate((1, 2), start=1):
                ax = axes[0, column]

                ax.plot(
                    flexion_grid,
                    angles_smoothed[:, angle_index],
                    linewidth=2,
                    label="smoothed",
                )

                ax.plot(
                    angles[:, 0],
                    angles[:, angle_index],
                    linewidth=2,
                    label="raw",
                )

                ax.set_xlabel("flexion angle")
                ax.set_ylabel(rotation_labels[column - 1])
                ax.set_title(rotation_titles[column - 1], fontsize=14)
                ax.legend()

            translation_labels = [
                "x translation",
                "y translation",
                "z translation",
            ]

            for column in range(3):
                ax = axes[1, column]

                ax.plot(
                    flexion_grid,
                    translations_smoothed[:, column],
                    linewidth=2,
                    label="smoothed",
                )

                ax.plot(
                    angles[:, 0],
                    translations[:, column],
                    linewidth=2,
                    label="raw",
                )

                ax.set_xlabel("flexion angle")
                ax.set_ylabel(translation_labels[column])
                ax.set_title(
                    f"{translation_labels[column]}, raw vs. smoothed",
                    fontsize=14
                )
                ax.legend()

            fig.suptitle(", ".join(f"{k}={v}" for k, v in sample.metadata.items()), fontsize=16)

            if save:
                filepath = self._plots_path / 'smoothing_comparison'
                filename = filepath / f'smoothng_compariosn_{"_".join(f"{v}" for k, v in sample.metadata.items())}.svg'
                filepath.mkdir(parents=True, exist_ok=True)
                plt.savefig(filename, bbox_inches="tight")
                print(f"Sample {sample.metadata}: smoothing comparison plotted and saved to {filename}")

            if show: fig.show()
            print(f"Sample {sample.metadata}: smoothing comparisons plotted")

        print("Plotting of smoothing comparisons successfull!")

    def start_motioncycle_at_zero(self):
        """
        cuts off all values associated with a negative Euler angle
        """

        print("Start cutting motion cycle for start at zero...")

        for sample in self.samples:
            first_non_negative_idx = np.argmax(sample.results.angles[:, 0] >= 0)

            sample.processed_data.femur_motion.rotations = sample.processed_data.femur_motion.rotations[
                                                           first_non_negative_idx:]
            sample.processed_data.femur_motion.translations = sample.processed_data.femur_motion.translations[
                                                              first_non_negative_idx:]
            sample.results.angles = sample.results.angles[first_non_negative_idx:]

            print(f"Sample {sample.metadata}: cut motion cycle for start at zero")

        print("Cutting motion cycle for start at zero successfull!")

    def compute_extremal_points(self):
        print("Start computing extremal points...")

        for sample in self.samples:
            deepest_femur_points = process.lowest_bone_points(sample.raw_data.femur_surf,
                                                              sample.processed_data.femur_motion)
            frontal_femur_points = process.frontal_bone_points(sample.raw_data.femur_surf,
                                                               sample.processed_data.femur_motion, sample.side)

            # smooth
            x_vals = sample.results.angles[:, 0]

            sample.results.deepest_femur_points_femoral_system_left = self._smooth_extremal_points(
                deepest_femur_points["left"], x_vals)
            sample.results.deepest_femur_points_femoral_system_right = self._smooth_extremal_points(
                deepest_femur_points["right"], x_vals)
            sample.results.frontal_femur_points_femoral_system_left = self._smooth_extremal_points(
                frontal_femur_points["left"], x_vals)
            sample.results.frontal_femur_points_femoral_system_right = self._smooth_extremal_points(
                frontal_femur_points["right"], x_vals)

            # transform to tibial coords
            rotations = sample.processed_data.femur_motion.rotations
            translations = sample.processed_data.femur_motion.translations

            sample.results.deepest_femur_points_tibial_system_left = np.array(
                [rotation @ vec + translation for rotation, vec, translation in
                 zip(rotations, sample.results.deepest_femur_points_femoral_system_left, translations)])
            sample.results.deepest_femur_points_tibial_system_right = np.array(
                [rotation @ vec + translation for rotation, vec, translation in
                 zip(rotations, sample.results.deepest_femur_points_femoral_system_right, translations)])
            sample.results.frontal_femur_points_tibial_system_left = np.array(
                [rotation @ vec + translation for rotation, vec, translation in
                 zip(rotations, sample.results.frontal_femur_points_femoral_system_left, translations)])
            sample.results.frontal_femur_points_tibial_system_right = np.array(
                [rotation @ vec + translation for rotation, vec, translation in
                 zip(rotations, sample.results.frontal_femur_points_femoral_system_right, translations)])

            print(f"Sample {sample.metadata}: deepest and frontal points computed")

        print("Computing extremal points successfull!")

    @staticmethod
    def _smooth_extremal_points(extremal_points: np.array, x_vals: np.array) -> np.array:

        spline = process.robust_splinefit3d(x_vals, extremal_points, 4)
        extremal_points_smoothed = spline(x_vals).T

        return extremal_points_smoothed

    def fit_logspiral(self):
        print("Start fitting logarithmic spirals...")

        for sample in self.samples:
            sample.results.logspiral_left = analyze.fit_to_logspiral(
                sample.results.deepest_femur_points_femoral_system_left[:, 1:])
            sample.results.logspiral_right = analyze.fit_to_logspiral(
                sample.results.deepest_femur_points_femoral_system_right[:, 1:])
            print(f"Sample {sample.metadata}: logarithmic spirals fitted")

        print("Fitting to logarithmic spirals successfull!")

    def plot_logspiral(self, save=True, show=False):
        print("Start plotting logarithmic spirals...")
        for sample in self.samples:
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.set_aspect('equal', adjustable='box')
            # Left spiral
            lateral_medial = sample.get_lateral_medial('left')
            x_spiral, y_spiral = self._spiral_for_plot(sample.results.logspiral_left)
            center = sample.results.logspiral_left["center"]

            # Plot points and spiral
            ax.plot(y_spiral, x_spiral, color=self._colors_lateral_medial[lateral_medial],
                    label=f'best log. spiral fit {lateral_medial}')
            ax.plot(sample.results.deepest_femur_points_femoral_system_left[:, 2],
                    sample.results.deepest_femur_points_femoral_system_left[:, 1],
                    label=f'lowest femoral points {lateral_medial}', color=self._colors_lateral_medial[lateral_medial],
                    marker='o', linestyle='None')
            ax.plot(center[1], center[0], color=self._colors_lateral_medial[lateral_medial],
                    label=f'spiral center {lateral_medial}', marker='x', linestyle='None')

            # Right spiral
            lateral_medial = sample.get_lateral_medial('right')
            x_spiral, y_spiral = self._spiral_for_plot(sample.results.logspiral_right)
            center = sample.results.logspiral_right["center"]

            # Plot points and spiral
            ax.plot(y_spiral, x_spiral, color=self._colors_lateral_medial[lateral_medial],
                    label=f'best log. spiral fit {lateral_medial}')
            ax.plot(sample.results.deepest_femur_points_femoral_system_right[:, 2],
                    sample.results.deepest_femur_points_femoral_system_right[:, 1],
                    label=f'lowest femoral points {lateral_medial}', color=self._colors_lateral_medial[lateral_medial],
                    marker='o', linestyle='None')
            ax.plot(center[1], center[0], color=self._colors_lateral_medial[lateral_medial],
                    label=f'spiral center {lateral_medial}', marker='x', linestyle='None')

            ax.set_xlabel('z (anterior-posterior) [mm]', fontsize=10)
            ax.set_ylabel('y (proximal-distal) [mm]', fontsize=10)

            # Set axis limits
            ax.set_xlim(-30, 30)
            ax.set_ylim(-20, 40)

            ax.grid(True)

            fig.legend(
                loc="upper left",
                bbox_to_anchor=(0.1, 0.02),  # x, y, width, height (axes coords)
                ncol=2,  # adjust as needed
                fontsize=10,
                frameon=True,
            )
            # fig.subplots_adjust(bottom=0.25)

            suptitle = ", ".join(f"{k}={v}" for k, v in sample.metadata.items())
            fig.suptitle(f'Logarithmic spiral fitted to lowest points')
            plt.title(suptitle, fontsize=10)
            if save:
                filepath = self._plots_path / 'logspirals'
                filename = filepath / f'logspiral_{"_".join(f"{v}" for k, v in sample.metadata.items())}.svg'
                filepath.mkdir(parents=True, exist_ok=True)
                plt.savefig(filename, bbox_inches="tight")
                print(f"Sample {sample.metadata}: logarithmic spiral plotted and saved to {filename}")
            if show: plt.show()

            print(f"Sample {sample.metadata}: logarithmic spiral plotted")

        print("Plotting of logarithmic spirals successfull!")

    @staticmethod
    def _spiral_for_plot(fit: dict, radius_fraction=0.01, n_points=1000) -> (np.ndarray, np.ndarray):

        a = fit["a"]
        b = fit["b"]
        center = fit["center"]
        phi_fit = fit["phi"]

        # radius
        r_fit = a * np.exp(b * phi_fit)

        # get close to log center
        r_end = radius_fraction * r_fit.min()

        # find respective angle
        phi_end = np.log(r_end / a) / b

        if b > 0:
            phi = np.linspace(phi_end, phi_fit.max() + 0.1, n_points)
        else:
            phi = np.linspace(phi_fit.min() - 0.1, phi_end, n_points)

        r = a * np.exp(b * phi)

        x = center[0] + r * np.cos(phi)
        y = center[1] + r * np.sin(phi)

        return x, y

    def compute_pivots(self):
        print("Start computing pivots...")
        for sample in self.samples:
            sample.results.pivots = analyze.determine_pivot(sample)
            print(f"Sample {sample.metadata}: pivots computed")

        print("Computing pivots successfull!")

    def plot_pivots(self, save=True, show=False):
        print("Start plotting pivots...")
        for sample in self.samples:

            side = sample.side
            lateral_medial_left = sample.get_lateral_medial('left')
            lateral_medial_right = sample.get_lateral_medial('right')

            a = sample.results.pivots['a']
            b = sample.results.pivots['b']
            angles = sample.results.pivots['angles']
            pivot_x = sample.results.pivots['pivot_x']
            pivot_z = sample.results.pivots['pivot_z']
            pivot_labels = sample.results.pivots['pivot_labels']

            deepest_points_left = sample.results.deepest_femur_points_tibial_system_left
            deepest_points_right = sample.results.deepest_femur_points_tibial_system_right

            degrees = np.degrees(np.arctan(-a))

            if side == 'left':
                x = np.array([50, -40])
            else:
                x = np.array([40, -50])

            fig, ax = plt.subplots(figsize=(20, 14))
            ax.plot(0, 0, 'w', label=' Flex   Rot')

            # plot lines
            for i in range(a.shape[0]):
                z = a[i] * x + b[i]
                label = f'{int(angles[i, 0]):3d}  {degrees[i]:6.2f}'
                ax.plot(x, z, linewidth=1, label=label)
                ax.set_xlim([-55, 55])
                ax.set_ylim([-30, 40])

            # Plot femur trajectories
            ax.plot(deepest_points_left[:, 0],
                    deepest_points_left[:, 2], color=self._colors_lateral_medial[lateral_medial_left],
                    linewidth=2, label=f'LFP {lateral_medial_left}.')
            # add arrowhead
            ax.annotate(
                "",
                xy=(deepest_points_left[-1, 0], deepest_points_left[-1, 2]),
                xytext=(deepest_points_left[-2, 0], deepest_points_left[-2, 2]),
                arrowprops=dict(arrowstyle="->", color=self._colors_lateral_medial[lateral_medial_left], lw=2)
            )

            ax.plot(deepest_points_right[:, 0],
                    deepest_points_right[:, 2],
                    color=self._colors_lateral_medial[lateral_medial_right], linewidth=2,
                    label=f'LFP med. {lateral_medial_right}')
            ax.annotate(
                "",
                xy=(deepest_points_right[-1, 0], deepest_points_right[-1, 2]),
                xytext=(deepest_points_right[-2, 0], deepest_points_right[-2, 2]),
                arrowprops=dict(arrowstyle="->", color=self._colors_lateral_medial[lateral_medial_right], lw=2)
            )

            # plot initial points
            ax.scatter(deepest_points_left[0, 0],
                       deepest_points_left[0, 2], s=100,
                       color=self._colors_lateral_medial[lateral_medial_left], marker='o', label='_nolegend_')
            ax.scatter(deepest_points_right[0, 0],
                       deepest_points_right[0, 2], s=100,
                       color=self._colors_lateral_medial[lateral_medial_right], marker='o', label='_nolegend_')

            # plot tibia contour
            contour_x, contour_y = analyze.tibia_contour(sample.raw_data.tibia_surf)

            ax.plot(contour_x, contour_y, color='black', linewidth=2)
            plt.fill_between(contour_x, contour_y, color='blue', alpha=0.2)
            plt.axis('equal')

            # plot pivot points
            for i in range(len(pivot_x)):
                ax.text(pivot_x[i] - 1.8, pivot_z[i] + 1, pivot_labels[i])

            ax.scatter(pivot_x, pivot_z, s=50, c='black')
            ax.axhline(0, color='k', linestyle='--')
            ax.axvline(0, color='k', linestyle='--')

            if side == 'left':
                label_x_axis = ' lateral                       x (lateral-medial axis) [mm]                     medial '
            else:
                label_x_axis = ' medial                       x (medial-lateral axis) [mm]                      lateral '

            ax.set_xlabel(label_x_axis, fontsize=20)
            ax.set_ylabel('z (anterior-posterior axis) (mm)', fontsize=20)

            handles, labels = ax.get_legend_handles_labels()

            fig.legend(
                handles,
                labels,
                loc="center right",
                bbox_to_anchor=(0.98, 0.5),
                fontsize=12,
            )

            ax.set_xlim(50, -50)

            subtitle = ", ".join(f"{k}={v}" for k, v in sample.metadata.items())

            fig.text(
                0.5, 0.94,  # x, y in figure coordinates
                subtitle,
                ha="center",
                fontsize=10,
            )

            plt.subplots_adjust(right=0.80)

            if save:
                filepath = self._plots_path / 'pivots'
                filename = filepath / f'pivots_{"_".join(f"{v}" for k, v in sample.metadata.items())}.svg'
                filepath.mkdir(parents=True, exist_ok=True)
                plt.savefig(filename, bbox_inches="tight")
                print(f"Sample {sample.metadata}: pivots plotted and saved to {filename}")
            if show:
                plt.show()
                print(f"Sample {sample.metadata}: pivots plotted")

        print("Plotting of pivots successfull!")

    def plot_comparisons(self, checkup_1, status_1, checkup_2, status_2, save=True, show=False):
        print("Start plotting comparisons...")

        fig_rotation, ax_rotation = plt.subplots(figsize=(10, 8))
        fig_lateral_deepest, ax_lateral_deepest = plt.subplots(figsize=(10, 8))
        fig_medial_deepest, ax_medial_deepest = plt.subplots(figsize=(10, 8))
        fig_lateral_frontal, ax_lateral_frontal = plt.subplots(figsize=(10, 8))
        fig_medial_frontal, ax_medial_frontal = plt.subplots(figsize=(10, 8))

        for sample in self.samples:

            metadata = sample.metadata
            checkup = metadata['checkup']
            status = metadata['status']
            repetition = metadata['repetition']

            data = sample.get_results_for_cross_sample_plotting()
            flexion_range = data['flexion-angle'] - data['flexion-angle'][0]

            # normalize data
            data['axial-rotation'] = data['axial-rotation'] - data['axial-rotation'][0]
            data['lateral-deepest-point'] = data['lateral-deepest-point'] - data['lateral-deepest-point'][0]
            data['medial-deepest-point'] = data['medial-deepest-point'] - data['medial-deepest-point'][0]
            data['lateral-frontal-point'] = data['lateral-frontal-point'] - data['lateral-frontal-point'][0]
            data['medial-frontal-point'] = data['medial-frontal-point'] - data['medial-frontal-point'][0]

            if metadata['checkup'] == checkup_1 and metadata['status'] == status_1:
                ax_rotation.plot(flexion_range, data['axial-rotation'],
                                 label=f'{self._status[status]} {self._checkup[checkup]} Repetition {repetition}',
                                 marker=self._markers[status],
                                 color=self._colors_healthy_injured['H'][repetition - 1])
                ax_lateral_deepest.plot(flexion_range, data['lateral-deepest-point'],
                                        label=f'{self._status[status]} {self._checkup[checkup]} Repetition {repetition}',
                                        marker=self._markers[status],
                                        color=self._colors_healthy_injured['H'][repetition - 1])
                ax_medial_deepest.plot(flexion_range, data['medial-deepest-point'],
                                       label=f'{self._status[status]} {self._checkup[checkup]} Repetition {repetition}',
                                       marker=self._markers[status],
                                       color=self._colors_healthy_injured['H'][repetition - 1])
                ax_lateral_frontal.plot(flexion_range, data['lateral-frontal-point'],
                                        label=f'{self._status[status]} {self._checkup[checkup]} Repetition {repetition}',
                                        marker=self._markers[status],
                                        color=self._colors_healthy_injured['H'][repetition - 1])
                ax_medial_frontal.plot(flexion_range, data['medial-frontal-point'],
                                       label=f'{self._status[status]} {self._checkup[checkup]} Repetition {repetition}',
                                       marker=self._markers[status],
                                       color=self._colors_healthy_injured['H'][repetition - 1])

            if metadata['checkup'] == checkup_2 and metadata['status'] == status_2:
                ax_rotation.plot(flexion_range, data['axial-rotation'],
                                 label=f'{self._status[status]} {self._checkup[checkup]} Repetition {repetition}',
                                 marker=self._markers[status],
                                 color=self._colors_healthy_injured['I'][repetition - 1])
                ax_lateral_deepest.plot(flexion_range, data['lateral-deepest-point'],
                                        label=f'{self._status[status]} {self._checkup[checkup]} Repetition {repetition}',
                                        marker=self._markers[status],
                                        color=self._colors_healthy_injured['I'][repetition - 1])
                ax_medial_deepest.plot(flexion_range, data['medial-deepest-point'],
                                       label=f'{self._status[status]} {self._checkup[checkup]} Repetition {repetition}',
                                       marker=self._markers[status],
                                       color=self._colors_healthy_injured['I'][repetition - 1])
                ax_lateral_frontal.plot(flexion_range, data['lateral-frontal-point'],
                                        label=f'{self._status[status]} {self._checkup[checkup]} Repetition {repetition}',
                                        marker=self._markers[status],
                                        color=self._colors_healthy_injured['I'][repetition - 1])
                ax_medial_frontal.plot(flexion_range, data['medial-frontal-point'],
                                       label=f'{self._status[status]} {self._checkup[checkup]} Repetition {repetition}',
                                       marker=self._markers[status],
                                       color=self._colors_healthy_injured['I'][repetition - 1])

            print(
                f"Sample {sample.metadata}: processed for comparison plotting healthy {checkup_1} vs. injured {checkup_2}")

        ax_rotation.set_xlabel('Flexion Angle [°]', fontsize=20)
        ax_rotation.set_ylabel('Internal Rotation <- Axial Rotation [mm] -> External Rotation', fontsize=20)
        ax_rotation.set_title(f'Axial Rotation of Patient {self.patient_id}')

        ax_lateral_deepest.set_xlabel('Flexion Angle [°]', fontsize=20)
        ax_lateral_deepest.set_ylabel('Lateral Deepest Points [mm]', fontsize=20)
        ax_lateral_deepest.set_title(f'Lateral Deepest Points of Patient {self.patient_id}')

        ax_medial_deepest.set_xlabel('Flexion Angle [°]', fontsize=20)
        ax_medial_deepest.set_ylabel('Medial Deepest Points [mm]', fontsize=20)
        ax_medial_deepest.set_title(f'Medial Deepest Points of Patient {self.patient_id}')

        ax_lateral_frontal.set_xlabel('Flexion Angle [°]', fontsize=20)
        ax_lateral_frontal.set_ylabel('Lateral Frontal Points [mm]', fontsize=20)
        ax_lateral_frontal.set_title(f'Lateral Frontal Points of Patient {self.patient_id}')

        ax_medial_frontal.set_xlabel('Flexion Angle [°]', fontsize=20)
        ax_medial_frontal.set_ylabel('Medial Frontal Points [mm]', fontsize=20)
        ax_medial_frontal.set_title(f'Medial Frontal Points of Patient {self.patient_id}')

        figures = [
            (fig_rotation, ax_rotation, 'Axial Rotation', 'Internal ← Axial Rotation [mm] → External'),
            (fig_lateral_deepest, ax_lateral_deepest, 'Lateral Deepest Points', 'Lateral Deepest Points [mm]'),
            (fig_medial_deepest, ax_medial_deepest, 'Medial Deepest Points', 'Medial Deepest Points [mm]'),
            (fig_lateral_frontal, ax_lateral_frontal, 'Lateral Frontal Points', 'Lateral Frontal Points [mm]'),
            (fig_medial_frontal, ax_medial_frontal, 'Medial Frontal Points', 'Medial Frontal Points [mm]'),
        ]

        for fig, ax, title, ylabel in figures:
            ax.set_xlabel('Flexion Angle [°]', fontsize=20)
            ax.set_ylabel(ylabel, fontsize=20)
            ax.set_title(f'{title} of Patient {self.patient_id}')
            ax.grid(True)

            handles, labels = ax.get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, -0.02),
                ncol=2,
                frameon=True,
            )

            fig.subplots_adjust(bottom=0.20)

        if show:
            plt.show()

        if save:
            saving_path = self._plots_path / 'comparisons' / f'{status_1}_{checkup_1}-vs-{status_2}_{checkup_2}'
            saving_path.mkdir(parents=True, exist_ok=True)

            filename = saving_path / f'axial-rotation_patient-{checkup_1}-vs-{checkup_2}-{self.samples[0].metadata["patient"]}.svg'
            fig_rotation.savefig(filename, bbox_inches="tight")

            filename = saving_path / f'lateral-deepest-point-patient-{checkup_1}-vs-{checkup_2}-{self.samples[0].metadata["patient"]}.svg'
            fig_lateral_deepest.savefig(filename, bbox_inches="tight")

            filename = saving_path / f'medial-deepest-point-patient-{checkup_1}-vs-{checkup_2}-{self.samples[0].metadata["patient"]}.svg'
            fig_medial_deepest.savefig(filename, bbox_inches="tight")

            filename = saving_path / f'lateral-frontal-point-patient-{checkup_1}-vs-{checkup_2}-{self.samples[0].metadata["patient"]}.svg'
            fig_lateral_frontal.savefig(filename, bbox_inches="tight")

            filename = saving_path / f'medial-frontal-point-patient-{checkup_1}-vs-{checkup_2}-{self.samples[0].metadata["patient"]}.svg'
            fig_medial_frontal.savefig(filename, bbox_inches="tight")

        print("Plotting of comparisons successfull!")

    def save_csv(self):
        filepath = Path('target') / 'results' / self.patient_id
        filepath.mkdir(parents=True, exist_ok=True)

        for sample in self.samples:
            results = sample.results_to_df()

            results.to_csv(filepath / f'{self.samples[0].metadata["patient"]}_results.csv')

    def get_patiend_df(self):
        dfs = []

        for sample in self.samples:
            result = sample.get_results_for_cross_sample_plotting()
            df_sample = pd.DataFrame(result)
            df_sample['checkup'] = sample.checkup
            df_sample['side'] = sample.side
            df_sample['repetition'] = sample.repetition
            df_sample['status'] = sample.status

            dfs.append(df_sample)

        df = pd.concat(dfs, ignore_index=True)
        return df
