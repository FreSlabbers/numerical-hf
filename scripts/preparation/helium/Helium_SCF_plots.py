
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

    # Get results
    functions = SCF_functions(
        r_max, N, Z, alpha, max_iterations, max_energy_change, max_dens_des)
    hydrogen_results = hydrogen(r_max, N)

    fig, ax = plt.subplots(1, 3, figsize=(12, 8))

    ax[0].plot(functions[0], functions[1], label="He")
    ax[0].plot(functions[0], hydrogen_results[0], label="H")
    ax[1].plot(functions[0], functions[2], label="He")
    ax[1].plot(functions[0], hydrogen_results[1], label="H")
    ax[2].plot(functions[0], functions[3], label="He")

    ax[0].set_xlim(0, 9)
    ax[1].set_xlim(0, 7)
    ax[2].set_xlim(0, 3)

    ax[0].set_xlabel("r")
    ax[1].set_xlabel("r")
    ax[2].set_xlabel("r")
    ax[0].set_ylabel("u_r")
    ax[1].set_ylabel("p_r")
    ax[2].set_ylabel("Effective potential * r")

    ax[0].legend()
    ax[1].legend()
    ax[2].legend()

    ax[0].set_title("1s Radial Functions")
    ax[1].set_title("Probability density")
    ax[2].set_title("Effective potential * radius")

    fig.tight_layout()
    fig.savefig("figures/helium/helium_density_potential_plots.png", dpi=300)
    plt.show()


def SCF_functions(r_max, N, Z, alpha, max_iterations, max_energy_change, max_dens_des):
    """
    Returns the relevant functions after performing SCF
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
        if u_out[np.argmax(np.abs(u_out))] < 0:
            u_out = -u_out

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

    return r_inner, u_out, p_out, r_inner*(-Z/r_inner + vj_input)


def normalize(u, dr):
    """
    Returns u normalized so that dr * sum(u**2) = 1,
    assuming u = 0 at both boundaries.
    """
    return u / np.sqrt(dr * np.sum(u**2))


def hydrogen(r_max, N):
    """"
    Constructs and return the wavefunction and density of H
    """
    r = np.linspace(0.0, r_max, N + 2)  # Create each r-value
    dr = r[1] - r[0]                    # Spacing between r

    r_inner = r[1:-1]                   # Interior points

    Z = 1

    diag = 1 / (dr)**2 - Z/r_inner
    offdiag = np.full(N - 1, - 1 / (2*dr**2))

    energies, vectors = eigh_tridiagonal(
        diag, offdiag, select="i", select_range=(0, 0))

    epsilon = energies[0]       # Finding 1s state
    x = vectors[:, 0]           # Extracting eigenvectors for 1s state

    u = x / np.sqrt(dr)         # Normalization
    if u[np.argmax(np.abs(u))] < 0:
        u_out = -u

    u_inner = np.zeros(N+2)
    u_inner = u

    return u_inner, u_inner**2


if __name__ == "__main__":
    main()
