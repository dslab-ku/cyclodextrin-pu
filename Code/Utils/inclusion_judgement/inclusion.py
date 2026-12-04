from rdkit import Chem
import numpy as np

# sdf_host: Host SDF (include 1 canonicalized conformation)
# pdbqt_guest: Guest PDBQT (include all binding modes)


def geometric_info(sdf_host, pdbqt_guest):

    # --- atomic points of host ---
    mol_host = Chem.SDMolSupplier(sdf_host, removeHs=True)[0]
    conf_host = mol_host.GetConformer()
    
    points_host = conf_host.GetPositions()

    # --- atomic points of guest ---
    points_guest = []
    current_mode = []

    with open(pdbqt_guest, 'r') as f:

        for line in f:

            if line.startswith('MODEL'):
                current_mode = []

            elif line.startswith('ATOM'):

                # --- Exclude H atoms ---
                atom_name = line[12:16].strip()

                if atom_name.upper().startswith('H'):
                    continue

                # --- x, y, z ---
                current_mode.append([
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54])
                ])

            elif line.startswith('ENDMDL'):

                if current_mode:
                    points_guest.append(
                        np.asarray(current_mode, dtype=float)
                    )

                current_mode = []

    # --- atomic projection on the XY plane ---
    xy_points_host = points_host[:, :2]
    xy_points_guest = [point[:, :2] for point in points_guest]

    # --- radial distribution on the XY plane ---
    dists_host = np.linalg.norm(xy_points_host, axis=1)
    dists_guest = [np.linalg.norm(point, axis=1) for point in xy_points_guest]

    r_min = dists_host.min()
    r_max = dists_host.max()

    inner_ratios = []
    annular_ratios = []
    outer_ratios = []

    for dists in dists_guest:
        n = len(dists)

        inner_ratios.append((dists < r_min).sum() / n)
        annular_ratios.append(((dists >= r_min) & (dists <= r_max)).sum() / n)
        outer_ratios.append((dists > r_max).sum() / n)

    # --- atomic distribution along the inclusion axis ---
    z_points_host = points_host[:, 2]
    z_points_guest = [point[:, 2] for point in points_guest]

    z_max = z_points_host.max()
    z_min = z_points_host.min()

    z_inner_ratios = []
    z_lower_outer_ratios = []
    z_upper_outer_ratios = []

    for points in z_points_guest:
        n = len(points)

        z_inner_ratios.append(
            ((points >= z_min) & (points <= z_max)).sum() / n
        )
        z_lower_outer_ratios.append(
            (points < z_min).sum() / n
        )
        z_upper_outer_ratios.append(
            (points > z_max).sum() / n
        )

    return {
        'inner_ratios': inner_ratios,
        'annular_ratios': annular_ratios,
        'outer_ratios': outer_ratios,
        'z_inner_ratios': z_inner_ratios,
        'z_lower_outer_ratios': z_lower_outer_ratios,
        'z_upper_outer_ratios': z_upper_outer_ratios
    }


# pdbqt file: Vina's output PDBQT file


def extract_vina_scores(pdbqt_file):
    scores = []

    with open(pdbqt_file, 'r') as f:
        mode = None

        for line in f:
            if line.startswith('MODEL'):
                mode = int(line.split()[1])

            elif line.startswith('REMARK VINA RESULT:'):
                score = float(line.split()[3])
                scores.append((mode, score))

    return scores