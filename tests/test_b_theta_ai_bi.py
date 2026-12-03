"""
Tests for `calculate_ai_bi_from_axis` of the `quasistatic_2d_ion` wakefield
model, which calculates the a_i and b_i coefficients that give the azimuthal
magnetic field b_theta = a_i * r + b_i / r at the center of each plasma
particle.

The result is compared against the same recurrence written as a single linear
system and solved with `numpy.linalg.solve`.
"""

import numpy as np

from wake_t.physics_models.plasma_wakefields.qs_rz_baxevanis_ion.b_theta import (
    calculate_ABC,
    calculate_ai_bi_from_axis,
    calculate_KU,
)


def b_theta_from_axis(r, q, w, w_center, A, B, C):
    """Calculate a_0 and b_theta at the particle centers with Wake-T."""
    n_part = r.shape[0]
    K = np.zeros(n_part)
    U = np.zeros(n_part)
    T = np.zeros(n_part)
    P = np.zeros(n_part)
    a = np.zeros(n_part)
    b = np.zeros(n_part)
    a_0 = np.zeros(1)
    calculate_KU(r, q, w, A, K, U)
    calculate_ai_bi_from_axis(r, q, w, w_center, A, B, C, K, U, T, P, a_0, a, b)
    return a_0[0], a * r + b / r


def b_theta_linalg(r, q, w, w_center, A, B, C):
    """Calculate a_0 and b_theta at the particle centers with numpy.linalg.

    The unknowns are a_0 and, for each particle i, the values of a and b at
    its center (charge q * w_center[i]) and after the full particle (charge
    q * w[i]). Both are obtained with one step of the recurrence from the
    values after the full particle i-1 (or from a = a_0, b = 0 on axis).
    The last equation imposes a = 0 at the center of the last particle.
    """
    n_part = r.shape[0]
    n_unknowns = 4 * n_part + 1
    M = np.zeros((n_unknowns, n_unknowns))
    rhs = np.zeros(n_unknowns)
    row = 0
    for i in range(n_part):
        if i == 0:
            j_a_im1, j_b_im1 = 0, None
        else:
            j_a_im1, j_b_im1 = 4 * i - 1, 4 * i
        for j_a, q_i in ((4 * i + 1, q * w_center[i]), (4 * i + 3, q * w[i])):
            l_i = 1.0 + 0.5 * q_i * A[i] * r[i]
            m_i = 0.5 * q_i * A[i] / r[i]
            n_i = -0.5 * q_i * A[i] * r[i] ** 3
            o_i = 1.0 - 0.5 * q_i * A[i] * r[i]
            s_a = 0.5 * q_i * B[i] + 0.25 * q_i**2 * A[i] * C[i]
            s_b = r[i] * (
                q_i * C[i]
                - 0.5 * q_i * B[i] * r[i]
                - 0.25 * q_i**2 * A[i] * C[i] * r[i]
            )
            for j, c_a, c_b, s in ((j_a, l_i, m_i, s_a), (j_a + 1, n_i, o_i, s_b)):
                M[row, j] = 1.0
                M[row, j_a_im1] -= c_a
                if j_b_im1 is not None:
                    M[row, j_b_im1] -= c_b
                rhs[row] = s
                row += 1
    M[row, 4 * n_part - 3] = 1.0
    x = np.linalg.solve(M, rhs)
    return x[0], x[1::4] * r + x[2::4] / r


def uniform_plasma_column(n_part, r_max, L):
    """Generate the inputs for a uniform plasma column with smooth profiles
    of width L (normalized units)."""
    dr_p = r_max / n_part
    r = np.linspace(dr_p / 2, r_max - dr_p / 2, n_part)
    w = dr_p * r
    w_center = w / 2 - dr_p**2 / 8
    e = np.exp(-((r / L) ** 2))
    psi = -0.3 * e
    dr_psi = 0.6 * r / L**2 * e
    dxi_psi = 0.05 * e
    pr = 0.1 * (r / L) * e
    gamma = (1 + pr**2 + (1 + psi) ** 2) / (2 * (1 + psi))
    b_t_0 = 0.5 * (r / L) * e
    nabla_a2 = np.zeros(n_part)
    A = np.zeros(n_part)
    B = np.zeros(n_part)
    C = np.zeros(n_part)
    calculate_ABC(r, pr, gamma, psi, dr_psi, dxi_psi, b_t_0, nabla_a2, A, B, C)
    return r, 1.0, w, w_center, A, B, C


def check_against_linalg(inputs, rtol):
    a_0, b_theta = b_theta_from_axis(*inputs)
    a_0_ref, b_theta_ref = b_theta_linalg(*inputs)
    error = np.max(np.abs(b_theta - b_theta_ref)) / np.max(np.abs(b_theta_ref))
    assert error < rtol
    np.testing.assert_allclose(a_0, a_0_ref, rtol=1e-12)


def test_ai_bi_with_restart():
    """
    First 10 particles of one slice of a laser-driven simulation
    (issue #215). The precision test restarts the calculation once. Before
    the fix, the restart happened at particle 8 and b_theta at particles 8
    and 9 was wrong by about 1e-3 because the restart started from the values
    at the center of particle 7 instead of the values after the full particle.

    Measured error with respect to numpy.linalg.solve: 1.1e-9.
    """
    r = np.array(
        [
            0.0018101252701824833,
            0.25680265220179077,
            0.4896922401881393,
            0.6134979924775539,
            0.6576489686436449,
            0.8454238079816268,
            1.020823638124812,
            1.1368541818965956,
            1.3178796759306466,
            1.432033401469014,
        ]
    )
    w = np.array(
        [
            0.17263000187569497,
            0.181482822484705,
            0.16377718126668497,
            0.004426410304504999,
            0.19033564309371495,
            0.19918846370272494,
            0.15492436065767498,
            0.20804128431173496,
            0.21689410492074496,
            0.013279230913514998,
        ]
    )
    w_center = np.array(
        [
            0.08520839836172123,
            0.08963480866622624,
            0.08078198805721623,
            0.0011066025761262497,
            0.09406121897073122,
            0.09848762927523622,
            0.07635557775271123,
            0.10291403957974123,
            0.10734044988424622,
            0.005533012880631249,
        ]
    )
    A = np.array(
        [
            55244.79528973079,
            389.4040779665382,
            11.688190682993978,
            6.326805110358535,
            5.44289979940571,
            3.050840969425148,
            2.050401642784386,
            1.659850484645971,
            1.2497815525238922,
            1.0699456229466093,
        ]
    )
    B = np.array(
        [
            -16573438.586919224,
            -34768.665103932064,
            -82.76133686847736,
            -5.75411372251957,
            -15.441450198638778,
            -3.3563944370752097,
            -0.8773961626024054,
            -0.8685678587934618,
            -0.30994476704461155,
            -0.22320545863231966,
        ]
    )
    C = np.array(
        [
            -54692.34733683348,
            -385.5100371868728,
            -30.020792349403486,
            -2.9819298784703783,
            -8.468547794039377,
            -3.056018151057966,
            -1.4353949369462629,
            -1.0036252211732362,
            -0.5410559794786839,
            0.07118584388554261,
        ]
    )
    check_against_linalg((r, 1.0, w, w_center, A, B, C), rtol=1e-7)


def test_ai_bi_without_restart():
    """
    Small plasma column (r_max = 10) where the precision test never
    restarts the calculation.

    Measured error with respect to numpy.linalg.solve: 8.4e-12.
    """
    check_against_linalg(uniform_plasma_column(60, 10.0, 5.0), rtol=1e-9)


def test_ai_bi_with_several_restarts():
    """
    Wide and dense plasma column (r_max = 50) where the precision test
    restarts the calculation twice. The remaining error is due to the
    precision lost before a restart is triggered.

    Measured error with respect to numpy.linalg.solve: 3.9e-6.
    """
    check_against_linalg(uniform_plasma_column(40, 50.0, 12.5), rtol=1e-4)
