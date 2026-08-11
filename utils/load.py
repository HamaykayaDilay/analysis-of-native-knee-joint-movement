import numpy as np
from pathlib import Path

"""functions that concern loads from disk"""


def get_motion_dirs(project_dir: Path) -> set[Path]:
    motion_dirs = {
        d for d in project_dir.iterdir()
        if d.is_dir() and any(d.glob("*.motion"))
    }

    motion_dirs_filtered = [dir for dir in motion_dirs if
                            dir.stem.startswith("DFGKJL")]

    return motion_dirs_filtered


def get_motion_files(dir: Path):
    """load motion files, with tibia first and femur second"""
    motion_files = sorted(dir.glob("*.motion"), key=lambda p: p.stem.split("_")[-1])

    return motion_files


def extract_rotation_matrix(values: np.array) -> np.array:
    """Extract a 3x3 rotation matrix from one motion-data row."""
    return np.column_stack(
        (
            values[0:3],
            values[4:7],
            values[8:11],
        )
    )


def load_motion_file(
        filepath: Path,
        max_frames=1000,
):
    """Load rotation matrices and translation vectors from one motion file."""

    rotations = []
    translations = []

    with filepath.open("r") as file:
        next(file)

        for frame, line in enumerate(file):
            if frame >= max_frames:
                return frame

            values = np.fromstring(line.strip()[1:-2], sep=" ")

            rotations.append(extract_rotation_matrix(values))
            translations.append(values[12:15])

        rotation_matrices = np.stack(rotations, axis=0)
        translation_vectors = np.stack(translations, axis=0)

    return rotation_matrices, translation_vectors


def load_dat_file(filepath: Path):
    with filepath.open("r") as file:
        translation = np.fromstring(file.readline(), sep=" ")

        next(file)

        rotation = np.array(
            [
                np.fromstring(file.readline(), sep=" ")
                for _ in range(3)
            ]
        )

    return rotation, translation


def metadata_from_path(path: Path) -> dict:
    parent_stem_vec = path.parent.stem.split("_")
    parent_stem_vec = [item for item in parent_stem_vec if item not in ('DFGKJL', 'Po', 'mot', 'FlexExt', 'old')]
    stem_vec = path.stem.split(("_"))

    metadata = {"patient": parent_stem_vec[0], "bone": stem_vec[-1], "side": parent_stem_vec[2],
                "status": parent_stem_vec[4], "checkup": parent_stem_vec[1], "repetition": int(parent_stem_vec[3])}

    return metadata


def load_surf_file(path: Path) -> np.array:
    with open(path, 'r') as file:
        # Find the "Vertices" line within 30 lines
        for _ in range(30):
            ll = file.readline().strip()
            if len(ll) >= 8 and ll.startswith("Vertices"):
                break

        n_vert = int(ll[8:].strip())
        # print(f"\nNumber of femoral vertices : {n_vert}")

        return np.loadtxt(file, max_rows=n_vert).T


def load_config(path: Path):
    with open(path, 'r') as f:
        data = [line.strip() for line in f.readlines()]
        if len(data) < 4:
            raise ValueError("Insufficient data in config file.")

        iopt = int(data[0])
        x = float(data[1])
        y = float(data[2])
        iang = int(data[3])
        n_frames = int(data[4]) if len(data) > 4 else 0

        return iopt, x, y, iang, n_frames
