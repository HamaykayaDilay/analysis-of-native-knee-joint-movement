import numpy as np
import pandas as pd
from dataclasses import dataclass

@dataclass
class BoneMotion:
    """
    Class that contains a knee movement series in form of rotation and translation as well as metadata side, status (healthy or injured), repetition and the checkup in which the data were recorded
    """
    rotations: np.ndarray
    translations: np.ndarray
    bone: str

    @property
    def n_frames(self):
        return self.rotations.shape[0]

    def __post_init__(self):
        if self.rotations.shape[0] != self.translations.shape[0]:
            raise ValueError("Rotations and translations have different numbers of frames.")

        if self.rotations.shape[1:] != (3, 3):
            raise ValueError("Rotations do not have proper shape.")

        if self.translations.shape[1:] != (3,):
            raise ValueError("Translations do not have proper shape.")


@dataclass
class Config:
    x: float = .0
    y: float = .0


@dataclass
class KneeMotion:
    tibia: BoneMotion
    femur: BoneMotion

    config: Config

    @property
    def n_frames(self):
        return self.tibia.n_frames

    def __post_init__(self):
        if self.tibia.n_frames != self.femur.n_frames:
            raise ValueError("Femur and tibia have different numbers of frames.")

        if self.tibia.bone == self.femur.bone:
            raise ValueError("Femur and tibia have same bone type, but need to be different")


@dataclass
class RawData:
    knee_motion: KneeMotion
    reference_tibia: BoneMotion
    femur_surf: np.ndarray
    tibia_surf: np.ndarray


@dataclass
class ProcessedData:
    femur_motion: BoneMotion | None = None
    knee_motion_orthogonalized: KneeMotion | None = None
    reference_tibia: BoneMotion | None = None

    angles_raw: np.ndarray | None = None
    translations_raw: np.ndarray | None = None
    flexion_original: np.ndarray | None = None
    flexion_grid: np.ndarray | None = None


@dataclass
class Results:
    angles: np.ndarray | None = None

    deepest_femur_points_femoral_system_left: np.ndarray | None = None
    deepest_femur_points_femoral_system_right: np.ndarray | None = None
    frontal_femur_points_femoral_system_left: np.ndarray | None = None
    frontal_femur_points_femoral_system_right: np.ndarray | None = None

    deepest_femur_points_tibial_system_left: np.ndarray | None = None
    deepest_femur_points_tibial_system_right: np.ndarray | None = None
    frontal_femur_points_tibial_system_left: np.ndarray | None = None
    frontal_femur_points_tibial_system_right: np.ndarray | None = None

    logspiral_left: dict | None = None
    logspiral_right: dict | None = None

    pivots: dict | None = None


@dataclass
class Sample:
    raw_data: RawData
    processed_data: ProcessedData
    results: Results

    side: str
    status: str | None = None
    repetition: int | None = None
    checkup: str | None = None
    patient: str | None = None

    @property
    def metadata(self) -> dict:
        return {"side": self.side, "status": self.status, "repetition": self.repetition, "checkup": self.checkup,
                "patient": self.patient}

    @property
    def metadata_txt(self):
        return self.patient + '_' + self.side + '_' + self.status + '_' + self.checkup + '_' + str(self.repetition)

    def get_lateral_medial(self, side: str) -> str:
        assert self.side in {'left', 'right'}, 'Value Error: self.side needs to be "left" or "right"'
        assert side in {'left', 'right'}, 'Value Error: side needs to be "left" or "right"'
        if self.side == side:
            return 'lateral'
        else:
            return 'medial'

    def get_results_for_cross_sample_plotting(self):

        # mirror axial rotation for left knees to have same orientation like right knees
        if self.side == 'left':
            mirror_factor = -1
        else:
            mirror_factor = 1

        result_dict = {
            'flexion-angle': self.results.angles[:, 0],
            'axial-rotation': mirror_factor * self.results.angles[:, 1],

            self.get_lateral_medial('left') + '-deepest-point': self.results.deepest_femur_points_tibial_system_left[
                                                                :, 2],

            self.get_lateral_medial('right') + '-deepest-point':
                self.results.deepest_femur_points_tibial_system_right[:, 2],

            self.get_lateral_medial('left') + '-frontal-point': self.results.frontal_femur_points_tibial_system_left[
                                                                :, 2],

            self.get_lateral_medial(
                'right') + '-frontal-point': self.results.frontal_femur_points_tibial_system_right[:, 2]
        }

        return result_dict

    def results_to_df(self):
        results_flexion = {
            'angles_x': self.results.angles[:, 0],
            'angles_y': self.results.angles[:, 1],
            'angles_z': self.results.angles[:, 0],

            self.get_lateral_medial('left') + '-deepest-point_sx': self.results.deepest_femur_points_tibial_system_left[
                                                                   :, 0],
            self.get_lateral_medial('left') + '-deepest-points_y': self.results.deepest_femur_points_tibial_system_left[
                                                                   :, 1],
            self.get_lateral_medial('left') + '-deepest-points_z': self.results.deepest_femur_points_tibial_system_left[
                                                                   :, 2],

            self.get_lateral_medial('right') + '-deepest-points_x':
                self.results.deepest_femur_points_tibial_system_right[:, 0],
            self.get_lateral_medial('right') + '-deepest-points_y':
                self.results.deepest_femur_points_tibial_system_right[:, 1],
            self.get_lateral_medial('right') + '-deepest-points_z':
                self.results.deepest_femur_points_tibial_system_right[:, 2],

            self.get_lateral_medial('left') + '-frontal-points_x': self.results.frontal_femur_points_tibial_system_left[
                                                                   :, 0],
            self.get_lateral_medial('left') + '-frontal-points_y': self.results.frontal_femur_points_tibial_system_left[
                                                                   :, 1],
            self.get_lateral_medial('left') + '-frontal-points_z': self.results.frontal_femur_points_tibial_system_left[
                                                                   :, 2],

            self.get_lateral_medial(
                'right') + '-frontal-points_x': self.results.frontal_femur_points_tibial_system_right[:, 0],
            self.get_lateral_medial(
                'right') + '-frontal-points_y': self.results.frontal_femur_points_tibial_system_right[:, 1],
            self.get_lateral_medial(
                'right') + '-frontal-points_z': self.results.frontal_femur_points_tibial_system_right[:, 2]
        }

        df_flexion = pd.DataFrame(results_flexion)

        return df_flexion
