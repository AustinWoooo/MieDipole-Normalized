import numpy as np


def VacuumElectricField(k0, donor_position, acceptor_position, donor_orientation):
    k0 = np.complex128(k0)
    donor = np.asarray(donor_position, dtype=float).reshape(3)
    acceptor = np.asarray(acceptor_position, dtype=float).reshape(3)
    mu_d = np.asarray(donor_orientation, dtype=np.complex128).reshape(3)
    displacement = acceptor - donor
    distance = float(np.linalg.norm(displacement))
    if distance == 0.0:
        raise ZeroDivisionError("vacuum two-point Green tensor is singular at coincident points")

    direction = displacement / distance
    phase = np.exp(1j * k0 * distance) / distance
    radial = phase * (distance**-2 - 1j * k0 / distance)
    transverse = phase * (k0**2 + 1j * k0 / distance - distance**-2)
    projection = np.dot(direction, mu_d)
    field = transverse * mu_d + (2.0 * radial - transverse) * projection * direction
    return field.reshape(3, 1)
