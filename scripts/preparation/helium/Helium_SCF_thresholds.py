
import numpy as np
from scipy.linalg import eigh_tridiagonal
import matplotlib.pyplot as plt


def main():
    r_max = 12.0                        # Sets max r-value in bohr
    N = 239                             # Amount of inner gridpoints
    Z = 2                               # Atomic number for He

    # Set parameters
    alpha = 0.3                 # 0 < a <= 1
    max_iterations = 100
    max_energy_change = 1E-8
    max_dens_des = 1E-6

    # Set threshold-values in logspace (-10 = 1E-10)
    max_energy_change_values = np.logspace(-10, -4, 100)
    max_dens_des_values = np.logspace(-6, -4, 100)

    # Result holders
    max_energy_change_results_hj = np.zeros_like(max_energy_change_values)
    max_energy_change_results_ej = np.zeros_like(max_energy_change_values)
    max_dens_des_results_hj = np.zeros_like(max_dens_des_values)
    max_dens_des_results_ej = np.zeros_like(max_dens_des_values)

    # Ensure the one threshold does not influence the other
    max_energy_change = np.inf
    max_dens_des = np.inf

    for i, max_energy_change in enumerate(max_energy_change_values):
        max_energy_change_results_hj[i] = SCF_energy_difference(
            r_max, N, Z, alpha, max_iterations, max_energy_change, max_dens_des)[0]
        max_energy_change_results_ej[i] = SCF_energy_difference(
            r_max, N, Z, alpha, max_iterations, max_energy_change, max_dens_des)[1]

    # Ensure the one threshold does not influence the other
    max_energy_change = np.inf
    max_dens_des = np.inf

    for i, max_dens_des in enumerate(max_dens_des_values):
        max_dens_des_results_hj[i] = SCF_energy_difference(
            r_max, N, Z, alpha, max_iterations, max_energy_change, max_dens_des)[0]
        max_dens_des_results_ej[i] = SCF_energy_difference(
            r_max, N, Z, alpha, max_iterations, max_energy_change, max_dens_des)[1]

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))

    ax[0, 0].plot(max_energy_change_values,
                  max_energy_change_results_hj, label="2h + J")
    ax[0, 0].plot(max_energy_change_values,
                  max_energy_change_results_ej, label="2e - J")
    ax[0, 1].plot(max_dens_des_values,
                  max_dens_des_results_hj, label="2h + J")
    ax[0, 1].plot(max_dens_des_values,
                  max_dens_des_results_ej, label="2e - J")

    ax[1, 0].plot(max_energy_change_values, np.abs(
        max_energy_change_results_hj - max_energy_change_results_ej))
    ax[1, 1].plot(max_dens_des_values, np.abs(
        max_dens_des_results_hj - max_dens_des_results_ej))

    for a in ax[0]:
        a.set_xscale('log')
        a.legend()

    for a in ax[1]:
        a.set_ylabel("|(2h + J) - (2ε - J)| (Ht)")
        a.set_xlabel("Threshold value")
        a.set_xscale('log')

    ax[0, 0].set_title("Stopping on |ΔE| only")
    ax[0, 1].set_title("Stopping on d_k only")

    fig.tight_layout()
    fig.savefig("figures/helium/helium_threshold_dependence.png", dpi=300)
    plt.show()


def normalize(u, dr):
    """
    Returns u normalized so that dr * sum(u**2) = 1,
    assuming u = 0 at both boundaries.
    """
    return u / np.sqrt(dr * np.sum(u**2))


def SCF_energy_difference(r_max, N, Z, alpha, max_iterations, max_energy_change, max_dens_des):
    """
    Performs SCF procedure
    returns energy difference between 2e - J and 2h + J
    """

    # Define grid
    r = np.linspace(0.0, r_max, N + 2)  # Create each r-value
    dr = r[1] - r[0]                    # Spacing between r
    r_inner = r[1:-1]                   # Interior points

    # Initial Normalized wavefunction and density matrix
    u_0_unnormalized = r_inner * np.exp(-2*r_inner)
    u_0_normalized = normalize(u_0_unnormalized, dr)
    p_0 = u_0_normalized**2

    # Constructing constant core hamiltonian
    diag = np.full(N, 1 / dr**2) - Z / r_inner
    offdiag = np.full(N - 1, - 1 / (2*dr**2))

    # Construct Coulomb kernel (kernal only)
    K = 1.0 / np.maximum(r_inner[:, None], r_inner[None, :])

    # Set initial values
    p_r = p_0
    energy = [np.inf, np.inf]

    # SCF with nonconstant terms
    for iteration in range(1, max_iterations+1):
        vj_input = dr * (K @ p_r)
        e, x = eigh_tridiagonal(
            diag + vj_input, offdiag, select="i", select_range=(0, 0))
        epsilon = e[0]
        u_out = x[:, 0] / np.sqrt(dr)
        p_out = u_out**2

        # Calculate discrepancy
        density_discrepancy = dr * np.sum(np.abs(p_out - p_r))

        # Compute new vj
        vj_out = dr * (K @ p_out)

        # Determine h and j on a grid
        h = dr * (np.dot(diag, p_out)
                  + 2 * np.dot(offdiag * u_out[:-1], u_out[1:]))
        J = dr * np.dot(p_out, vj_out)
        E_2hj = 2 * h + J

        # Calculate new density matrix as linear combination
        p_new = (1-alpha) * p_r + alpha * p_out
        p_r = p_new

        # Store energy and compute energy change
        energy[1] = E_2hj
        energy_change = np.abs(energy[1] - energy[0])
        energy[0] = E_2hj

        # Compute if converge meets criteria
        if energy_change < max_energy_change and density_discrepancy < max_dens_des:
            break
    else:
        raise RuntimeError(
            f'SCF did not converge after {max_iterations} iterations: '
            f'|Delta E|={energy_change:.3e} Ht, d_k={density_discrepancy:.3e}.'
        )

    return E_2hj, 2*epsilon - J


if __name__ == "__main__":
    main()
