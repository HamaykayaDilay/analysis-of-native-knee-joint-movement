import numpy as np
from utils.datastructures import BoneMotion, KneeMotion
from scipy.interpolate import splrep, LSQUnivariateSpline, BSpline, PchipInterpolator
from scipy.spatial.transform import Rotation
from csaps import csaps


def transform_bone_to_tibial_system(knee: KneeMotion) -> BoneMotion:
    """Express femoral motion in the tibial coordinate system."""
    femur_translation_transformed = []
    femur_rotation_transformed = []

    for frame in range(knee.n_frames):
        femur_translation_transformed.append(
            knee.tibia.rotations[frame].T
            @ (
                    knee.femur.translations[frame]
                    - knee.tibia.translations[frame]
            )
        )

        femur_rotation_transformed.append(
            knee.tibia.rotations[frame].T
            @ knee.femur.rotations[frame]
        )

    femur_transformed = BoneMotion(np.array(femur_rotation_transformed), np.array(femur_translation_transformed),
                                   knee.femur.bone)

    return femur_transformed


def transform_bone_to_tibia_reference(reftibia: BoneMotion, bone: BoneMotion) -> BoneMotion:
    """Transform femoral motion to the tibia reference geometry."""

    reftibia_rotation = reftibia.rotations[0]
    reftibia_translation = reftibia.translations[0]

    femur_rotations = bone.rotations
    femur_translations = bone.translations

    femur_transformed_rotations = []
    femur_transformed_translations = []

    for frame in range(bone.n_frames):
        femur_transformed_rotations.append(
            reftibia_rotation
            @ femur_rotations[frame]
            @ reftibia_rotation.T
        )

        femur_transformed_translations.append(
            -femur_transformed_rotations[frame] @ reftibia_translation
            + reftibia_rotation @ femur_translations[frame]
            + reftibia_translation
        )

    femur_transformed = BoneMotion(np.array(femur_transformed_rotations), np.array(femur_transformed_translations),
                                   bone.bone)

    return femur_transformed


def nearest_rotation_matrix(matrix):
    """Return the nearest proper rotation matrix using SVD."""
    u, _, vt = np.linalg.svd(matrix)
    rotation = u @ vt

    # Prevent reflections with determinant -1
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt

    return rotation


def orthogonalize_rotations(bone_motion: BoneMotion, max_error=1e-3):
    """Validate and orthogonalize transformed femur matrices."""

    matrices = bone_motion.rotations
    corrected_rotations = []
    for frame in range(matrices.shape[0]):
        corrected_rotations.append(nearest_rotation_matrix(matrices[frame]))

    bone_motion_orth = BoneMotion(np.array(corrected_rotations), bone_motion.translations, bone_motion.bone)
    return bone_motion_orth


def orthogonalize_rotations_knee(knee_motion: KneeMotion, max_error=1e-3):
    tibia = orthogonalize_rotations(knee_motion.tibia, max_error)
    femur = orthogonalize_rotations(knee_motion.femur, max_error)

    knee_motion_orth = KneeMotion(tibia, femur, knee_motion.config)

    return knee_motion_orth


def lowest_bone_points(surf: np.ndarray, bone_motion: BoneMotion) -> dict:
    # Split femur into left and right
    condylar_vertices = surf[:, surf[1] <= 30]
    vertices_left = condylar_vertices[:, condylar_vertices[0] > 0]
    vertices_right = condylar_vertices[:, condylar_vertices[0] <= 0]

    vertices_temp = [rotation[1, :] @ vertices_left + translation[1] for rotation, translation in
                     zip(bone_motion.rotations, bone_motion.translations)]
    lowest_idx = [np.argmin(vertices) for vertices in vertices_temp]
    # deduplicate
    # lowest_idx = list(dict.fromkeys(lowest_idx))
    lowest_points_left = [vertices_left[:, idx] for idx in lowest_idx]

    vertices_temp = [rotation[1, :] @ vertices_right + translation[1] for rotation, translation in
                     zip(bone_motion.rotations, bone_motion.translations)]
    lowest_idx = [np.argmin(vertices) for vertices in vertices_temp]
    # deduplicate
    # lowest_idx = list(dict.fromkeys(lowest_idx))
    lowest_points_right = [vertices_right[:, idx] for idx in lowest_idx]

    return {'left': np.array(lowest_points_left), 'right': np.array(lowest_points_right)}


def frontal_bone_points(surf: np.ndarray, bone_motion: BoneMotion, side: str) -> dict:
    # Split femur into left and right
    vertices_left = surf[:, surf[0] > 0]
    vertices_right = surf[:, surf[0] <= 0]

    # transform vertices
    vertices_left_transformed = [rotation @ vertices_left + translation[:, None] for rotation, translation in
                                 zip(bone_motion.rotations, bone_motion.translations)]

    # case side == left

    if side == 'left':
        frontal_idx = []

        vertices_left_transformed = [rotation @ vertices_left + translation[:, None] for rotation, translation in
                                     zip(bone_motion.rotations, bone_motion.translations)]

        for frame in vertices_left_transformed:
            mask = frame[0] > 20
            idx = np.where(mask)[0][np.argmax(frame[2, mask])]
            frontal_idx.append(idx)

        frontal_points_left = np.array([vertices_left[:, id] for id in frontal_idx])

        vertices_right_transformed = [rotation[2, :] @ vertices_right + translation[2] for rotation, translation in
                                      zip(bone_motion.rotations, bone_motion.translations)]
        frontal_idx = [np.argmax(frame) for frame in vertices_right_transformed]
        frontal_points_right = np.array([vertices_right[:, id] for id in frontal_idx])

    if side == 'right':
        frontal_idx = []

        vertices_right_transformed = [rotation @ vertices_right + translation[:, None] for rotation, translation in
                                      zip(bone_motion.rotations, bone_motion.translations)]

        for frame in vertices_right_transformed:
            mask = frame[0] < -20
            idx = np.where(mask)[0][np.argmax(frame[2, mask])]
            frontal_idx.append(idx)

        frontal_points_right = np.array([vertices_right[:, id] for id in frontal_idx])

        vertices_left_transformed = [rotation[2, :] @ vertices_left + translation[2] for rotation, translation in
                                     zip(bone_motion.rotations, bone_motion.translations)]

        frontal_idx = [np.argmax(point) for point in vertices_left_transformed]

        frontal_points_left = np.array([vertices_left[:, id] for id in frontal_idx])

    return {'left': frontal_points_left, 'right': frontal_points_right}


# tukey weights prevent outliers to have too much influence on spline regression
def tukey_weights(residuals):
    c = 4.685 * np.median(np.abs(residuals))
    r = np.abs(residuals)
    w = np.zeros_like(r)
    mask = r < c
    t = r[mask] / c
    w[mask] = (1 - t ** 2) ** 2
    return w


def robust_splinefit(x, y, n_breaks, iterations=5):
    # least-square cubic b-spline 1-dimensional
    # determine internal knots:
    knots = np.quantile(x, np.linspace(0, 1, n_breaks + 1))[1:-1]

    # initialize weights:
    w = np.ones_like(y)
    for i in range(iterations):
        # fit spline
        spline = LSQUnivariateSpline(x, y, knots, w=w)

        # compute residuals
        residuals = y - spline(x)

        # compute weights
        w = tukey_weights(residuals)

    return spline


def robust_splinefit3d(x, y, n_breaks):
    # extend robust_splinefit to 3D component-wise
    spline_list = []

    for i in range(3):
        spline = robust_splinefit(x, y[:, i], n_breaks)
        spline_list.append(spline)

    return lambda lam: np.array([spline_list[0](lam), spline_list[1](lam), spline_list[2](lam)])


def periodic_fit(t, y):
    """
    Fit a periodic B-spline to data.
    """

    idx = np.argsort(t)
    t = t[idx]
    y = y[idx]

    # Fit cubic spline (k=3)
    tck = splrep(t, y, k=3, s=0.005 * len(t), per=True)

    spl = BSpline(*tck)
    return spl


def tait_bryan_from_matrix(rotation_matrices: np.ndarray):
    # transpose for passive rotation
    rotations = Rotation.from_matrix(rotation_matrices.transpose(0, 2, 1))
    angles = rotations.as_euler('XYZ', degrees=True)

    # unwrap to avoid jumps
    angles = np.rad2deg(
        np.unwrap(
            np.deg2rad(angles),
            axis=0
        )
    )

    return angles


def matrix_from_tait_bryan(angles):
    return Rotation.from_euler('XYZ', angles, degrees=True).as_matrix().transpose(0, 2, 1)


def sort_by_flexion2(angles: np.ndarray, translation: np.ndarray):
    """Sort angles and translations by increasing flexion."""
    indices = np.argsort(angles[:, 0])

    return angles[indices], translation[indices]


def calculate_motion_parameter2(angles: np.ndarray, translations: np.ndarray):
    motion = np.column_stack((angles, translations))

    distances = np.linalg.norm(
        np.diff(motion, axis=0),
        axis=1,
    )

    return np.concatenate((
        [0],
        np.cumsum(distances),
    ))


def tait_bryan_smoothing(bone_motion: BoneMotion):
    rotations = bone_motion.rotations
    translations = bone_motion.translations
    n_frames = bone_motion.n_frames

    angles_raw = tait_bryan_from_matrix(rotations)
    angles_by_flex, translations_by_flex = sort_by_flexion2(angles_raw, translations)

    motion_param = calculate_motion_parameter2(angles_by_flex, translations_by_flex)
    smoothing_param = 0.5 / n_frames ** 2

    min_angle = int(np.ceil(angles_by_flex[0, 0]))
    max_angle = int(np.floor(angles_by_flex[-1, 0]))
    flexion_grid = np.arange(min_angle, max_angle + 1)

    inverse_mapping = PchipInterpolator(angles_by_flex[:, 0], motion_param)
    positions = inverse_mapping(flexion_grid)

    smooth_csaps = lambda values: csaps(motion_param, values, positions, smooth=smoothing_param)

    translations_smoothed = np.vstack((
        smooth_csaps(translations_by_flex[:, 0]),
        smooth_csaps(translations_by_flex[:, 1]),
        smooth_csaps(translations_by_flex[:, 2])
    )).T

    angles_smoothed = np.vstack((
        flexion_grid,
        smooth_csaps(angles_by_flex[:, 1]),
        smooth_csaps(angles_by_flex[:, 2])
    )).T

    rotations_smoothed = matrix_from_tait_bryan(angles_smoothed)

    bone_motion_smoothed = BoneMotion(rotations_smoothed, translations_smoothed, bone_motion.bone)

    flex_original = csaps(
        motion_param,
        angles_by_flex[:, 0],
        motion_param,
        smooth=smoothing_param,
    )

    return bone_motion_smoothed, angles_smoothed, angles_by_flex, translations_by_flex, flex_original, flexion_grid
