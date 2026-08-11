import numpy as np
import alphashape
import scipy.optimize as opt
from scipy.interpolate import splrep, BSpline

from utils.datastructures import Sample


def fit_to_logspiral(data):

    x = data[:, 0]
    y = data[:, 1]

    center0 = data.mean(axis=0)

    # Optimize for center
    res = opt.minimize(
        objective_center,
        center0,
        args=(x, y),
        method="Powell",
    )

    center = res.x

    # optimize for a, b
    a, b, rms = fit_parameters(center, x, y)

    phi = np.unwrap(np.arctan2(y - center[1], x - center[0]))
    r = a * np.exp(b * phi)

    fitted = np.column_stack((
        center[0] + r * np.cos(phi),
        center[1] + r * np.sin(phi),
    ))

    return {
        "center": center,
        "a": a,
        "b": b,
        "phi": phi,
        "radius": r,
        "fit": fitted,
        "rms": rms,
    }


def fit_parameters(center, x, y):
    dx = x - center[0]
    dy = y - center[1]

    phi = np.unwrap(np.arctan2(dy, dx))
    r = np.hypot(dx, dy)

    b, loga = np.polyfit(phi, np.log(r), 1)

    a = np.exp(loga)

    rms = np.sqrt(np.sum((r - a * np.exp(b * phi)) ** 2))

    return a, b, rms


def objective_center(center, x, y):
    _, _, rms = fit_parameters(center, x, y)
    return rms


def determine_pivot(sample: Sample) -> dict:
    """
    Determine pivot points and plot projected trajectories in x-z plane
    """
    angles = sample.results.angles
    # only values for angles in 5 steps
    mask = (angles[:, 0] % 5 == 0)
    angles_x = angles[mask][:, 0]

    deepest_femur_points_left = sample.results.deepest_femur_points_tibial_system_left
    deepest_femur_points_right = sample.results.deepest_femur_points_tibial_system_right
    n_frames = sample.raw_data.knee_motion.n_frames

    # allocate arrays
    pivot_x = np.zeros(n_frames)
    pivot_z = np.zeros(n_frames)
    pivot_labels = np.empty(50, dtype=object)
    lines_a = np.zeros(n_frames)
    lines_b = np.zeros(n_frames)

    x_left = deepest_femur_points_left[:, 0]
    z_left = deepest_femur_points_left[:, 2]
    x_right = deepest_femur_points_right[:, 0]
    z_right = deepest_femur_points_right[:, 2]

    a = (z_left - z_right) / (x_left - x_right + 1e-12)  # avoid div by 0
    b = z_left - a * x_left

    a = a[mask]
    b = b[mask]

    k = 0

    for i in range(len(angles_x)):
        lines_a[k] = a[i]
        lines_b[k] = b[i]

        if k > 0:
            pivot_x[k] = (b_prev - b[i]) / (a[i] - a_prev + 1e-12)
            pivot_z[k] = a[i] * pivot_x[k] + b[i]
            if k + 1 < angles_x.shape[0]:
                pivot_labels[k] = f'{int(angles_x[k])} - {int(angles_x[k + 1])}'

        b_prev = b[i]
        a_prev = a[i]
        k += 1

    # Filtering
    pivot_x = pivot_x[:k]
    pivot_z = pivot_z[:k]
    lines_a = lines_a[:k]
    lines_b = lines_b[:k]
    pivot_labels = pivot_labels[:k]
    valid_idx = (pivot_x > -40) & (pivot_x < 40) & (pivot_x != 0)
    pivot_x = pivot_x[valid_idx]
    pivot_z = pivot_z[valid_idx]
    pivot_labels = pivot_labels[valid_idx]

    return {'pivot_x': pivot_x, 'pivot_z': pivot_z, 'pivot_labels': pivot_labels, 'a': lines_a, 'b': lines_b,
            'angles': angles}


def tibia_contour(surf):
    """
    Extract tibia contour and plot a smoothed spline boundary.
    """

    surf_x = surf[0, :]
    surf_z = surf[2, :]
    x = []
    z = []
    for i in range(surf.shape[1]):
        if surf[1, i] > -20:
            x.append(surf_x[i])
            z.append(surf_z[i])
    x = np.array(x)
    z = np.array(z)

    points = np.column_stack((x, z))

    alpha = 0.1  # adjust like shrinkFactor
    shape = alphashape.alphashape(points, alpha)

    boundary_coords = np.array(shape.exterior.coords)

    b = []
    for bx, bz in boundary_coords:
        idx = np.where((x == bx) & (z == bz))[0]
        if len(idx):
            b.append(idx[0])
    b = np.array(b)

    # --- Ensure closed loop ---
    if b[0] != b[-1]:
        b = np.append(b, b[0])

    cx = x[b]
    cz = z[b]

    # Compute cumulative distance along the boundary
    diff_cx = np.diff(cx)
    diff_cz = np.diff(cz)
    t = np.insert(np.cumsum(np.sqrt(diff_cx ** 2 + diff_cz ** 2)), 0, 0)

    # Remove last duplicated point for periodic spline
    cx = cx[:-1]
    cz = cz[:-1]
    t = t[:-1]

    idx = np.argsort(t)
    t_sorted = t[idx]
    cx_sorted = cx[idx]
    cz_sorted = cz[idx]

    t0 = np.min(t_sorted)
    tee = t_sorted[-1] - t_sorted[0]
    # Fit periodic splines
    px = periodic_fit(t_sorted, cx_sorted)
    pz = periodic_fit(t_sorted, cz_sorted)

    # Evaluate
    xx_s = (t_sorted - t0) % tee + t0
    xx_w = (xx_s - t0) % tee + t0

    ppx = px(xx_w)
    ppz = pz(xx_w)
    # Reverse parameter direction if needed
    ppx = ppx[::-1]
    ppz = ppz[::-1]

    return ppx, ppz


def periodic_fit(t, y):
    """
    Fit a periodic B-spline to data.
    """

    idx = np.argsort(t)
    t = t[idx]
    y = y[idx]

    # Fit cubic spline (k=3)
    tck = splrep(t, y, k=3, s=0.001 * len(t), per=True)

    spl = BSpline(*tck)
    return spl
