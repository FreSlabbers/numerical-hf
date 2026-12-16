
import numpy as np
from scipy.linalg import eigh_tridiagonal


def main():
    r_max = 12.0                        # Sets max r-value in bohr
    N = 239                             # Amount of inner gridpoints
    Z = 2                               # Atomic number for He

    # Set parameters
    alpha = 0.3                 # 0 < a <= 1
    max_iterations = 100
    max_energy_change = 1E-8
    max_dens_des = 1E-6

    # Set parameters for convergence tabel
    r_max_values = [10, 15, 20]
    dr_values = [0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125]

    if not 0 < alpha <= 1:
        raise ValueError("Density mixing requires 0 < alpha <= 1 to be valid.")

    dr_ = r_max / (N + 1)
    E = [np.inf, np.inf]             # For energy change computation

    print("-------------------------Convergence table------------------------------")
    print(f"Alpha: {alpha}\nMax Iterations: {max_iterations}\nDelta_E Threshold: {max_energy_change} Ht\nDensity Threshold: {max_dens_des} Ht\n")

    print(
        f"----------------------Change r_max (dr = {dr_:.3f})-------------------------")
    print("r_max\tN\tdr\tSCF_It.\t | E_tot (Ht)\tE_orb (Ht)\tNorm_error")

    for r_max_value in r_max_values:
        N_i = round(r_max_value / dr_) - 1
        results = SCF_errors(r_max_value, N_i, Z, alpha, max_iterations,
                             max_energy_change, max_dens_des)

        E[1] = results[4]

        print(f"{results[0]}\t{results[1]}\t{results[2]:.4f}\t{results[3]}\t | "
              f"{results[4]:.6f}\t{results[5]:.6f}\t{results[6]:.2e}")
        print(f"\t\t\tChange   | {np.abs(E[1] - E[0]):.2e}")

        E[0] = results[4]

    print("----------------------------------------------------------------------\n")

    E = [np.inf, np.inf]              # For energy change computation

    print(
        f"----------------------Change dr (r_max = {r_max:.3f})----------------------")
    print("r_max\tN\tdr\tSCF_It.\t | E_tot (Ht)\tE_orb (Ht)\tNorm_error")

    for dr_value in dr_values:
        N_i = round(r_max / dr_value) - 1
        results = SCF_errors(r_max, N_i, Z, alpha, max_iterations,
                             max_energy_change, max_dens_des)
        E[1] = results[4]

        print(f"{results[0]}\t{results[1]}\t{results[2]:.4f}\t{results[3]}\t | "
              f"{results[4]:.6f}\t{results[5]:.6f}\t{results[6]:.2e}")
        print(f"\t\t\tChange   | {np.abs(E[1] - E[0]):.2e}")

        E[0] = results[4]

    print("--------------------------------------------------------------------\n")


def SCF_errors(r_max, N, Z, alpha, max_iterations, max_energy_change, max_dens_des):
    """
    Performs SCF and returns errors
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
        E = 2 * h + J

        # Calculate new density matrix as linear combination
        p_new = (1-alpha) * p_r + alpha * p_out
        p_r = p_new

        # Store energy and compute energy change
        energy[1] = E
        energy_change = np.abs(energy[1] - energy[0])
        energy[0] = E

        # Compute if converge meets criteria
        if energy_change < max_energy_change and density_discrepancy < max_dens_des:
            break
    else:
        raise RuntimeError(
            f'SCF did not converge after {max_iterations} iterations: '
            f'|Delta E|={energy_change:.3e} Ht, d_k={density_discrepancy:.3e}.'
        )

    return r_max, N, dr, iteration, E, epsilon, np.abs(dr * np.sum(p_out) - 1)


def normalize(u, dr):
    """
    Returns u normalized so that dr * sum(u**2) = 1,
    assuming u = 0 at both boundaries.
    """
    return u / np.sqrt(dr * np.sum(u**2))


if __name__ == "__main__":
    main()
