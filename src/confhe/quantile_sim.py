import numpy as np

MINIMAX_STAGES = (
    (5.850014201644, -33.793220790755, 62.177186293749, -34.175513349625),
    (5.458081930850, -27.858572891361, 49.296288721634, -26.582217703552),
    (3.796769115223, -10.296335023755, 13.726569664230, -6.314163541115),
    (2.289785561355, -2.506330862300, 1.643733426061, -0.427192843483),
    (1.875, -1.25, .375, 0.),
)


def sign7(x, coefficients):
    """Odd polynomial evaluated with multiplicative depth at most three."""
    x = np.asarray(x, dtype=np.float64)
    x2 = x * x
    x3 = x * x2
    x4 = x2 * x2
    a, b, c, d = coefficients
    return (a*x + b*x3 + c*x*x4 + d*x3*x4) / 1.000001


def rotate_add_sum(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if not len(values):
        raise ValueError("Expected at least one value")
    slots = 1 << (len(values) - 1).bit_length()
    packed = np.zeros(slots, dtype=np.float64)
    packed[:len(values)] = values
    rotations = 0
    offset = 1
    while offset < slots:
        packed += np.roll(packed, -offset)
        rotations += 1
        offset *= 2
    return float(packed[0]), rotations
