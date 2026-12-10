
import numpy as np
from scipy.linalg import eigh_tridiagonal
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    r_max = 12.0                        # Sets max r-value in bohr
    N = 239                             # Amount of inner gridpoints
    Z = 2                               # Atomic number for He

    # Set parameters
    alpha = 0.3                 # 0 < a <= 1
    max_iterations = 35
    max_energy_change = 1E-8
    max_dens_des = 1E-6

    # Performs SCF with set parameters:
    # SCF(r_max, N, Z, alpha, max_iterations, max_energy_change, max_dens_des)

    # Set alpha-values
    alphas = [0.3, 0.7, 1.0]

    results = {alpha: SCF_different_alpha(
        r_max, N, Z, alpha, max_iterations, max_energy_change, max_dens_des) for alpha in alphas}

    for alpha, res in results.items():
        status = "converged" if res["converged"] else "NOT converged"
        print(f"alpha={alpha:g}: {status} after {len(res['energy'])} "
              f"iterations, E={res['energy'][-1]:.8f} Ht")

    # (key, y-label, title, y-scale)
    plots = [
        ("energy", "Total energy (Ht)", "Total energy", "linear"),
        ("discrepancy", "Density discrepancy $d_k$",
         "Density discrepancy", "log"),
        ("epsilon", r"Orbital energy $\epsilon$ (Ht)",
         "Orbital energy", "linear"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(9, 11), sharex=True)

    for ax, (key, ylabel, title, yscale) in zip(axes, plots):
        for alpha, res in results.items():
            iterations = np.arange(1, len(res[key]) + 1)
            ax.plot(iterations, res[key], marker="o", markersize=3,
                    label=rf"$\alpha$ = {alpha:g}")
        ax.set(ylabel=ylabel, yscale=yscale, title=title)
        ax.grid(True, alpha=0.3)

    axes[1].axhline(max_dens_des, color="black", linestyle="--",
                    label=f"Criterion = {max_dens_des:.0e}")

    axes[0].legend()
    axes[-1].set_xlabel("Iteration")
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.tight_layout()
    fig.savefig(
        "figures/helium/helium_SCF_alpha_convergence.png", dpi=300)
    plt.show()
    plt.close(fig)


def SCF_different_alpha(r_max, N, Z, alpha, max_iterations, max_energy_change, max_dens_des):
    """
    Runs the He SCF loop and returns the history of each quantity.
    """

    if not 0 < alpha <= 1:
        raise ValueError("Density mixing requires 0 < alpha <= 1.")

    r = np.linspace(0.0, r_max, N + 2)
    dr = r[1] - r[0]
    r_inner = r[1:-1]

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
    history = {"energy": [], "discrepancy": [], "epsilon": [],
               "converged": False}
    energy = [np.inf, np.inf]
    p_r = p_0

    for iteration in range(max_iterations):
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

        # Store values in history
        history["energy"].append(E)
        history["discrepancy"].append(density_discrepancy)
        history["epsilon"].append(epsilon)

        # Compute if converge meets criteria
        if energy_change < max_energy_change and density_discrepancy < max_dens_des:
            history["converged"] = True
            break

    return history


def normalize(u, dr):
    """
    Returns u normalized so that dr * sum(u**2) = 1,
    assuming u = 0 at both boundaries.
    """
    return u / np.sqrt(dr * np.sum(u**2))


def SCF(r_max, N, Z, alpha, max_iterations, max_energy_change, max_dens_des):
    """
    Performs SCF procedure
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

    print(
        f'Helium SCF: R={r_max:g} bohr, N={N}, dr={dr:.6f} bohr, alpha={alpha:g}')
    print(' Iter.       E_HF (Ht)      |Delta E| (Ht)       d_k')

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

        print(
            f'{iteration:5d} {E:17.10f} {energy_change:17.3e} {density_discrepancy:11.3e}')

        # Compute if converge meets criteria
        if energy_change < max_energy_change and density_discrepancy < max_dens_des:
            break
    else:
        raise RuntimeError(
            f'SCF did not converge after {max_iterations} iterations: '
            f'|Delta E|={energy_change:.3e} Ht, d_k={density_discrepancy:.3e}.'
        )

    print(
        f'\nConverged after {iteration} iterations:')
    print(f"Orbital energy = {epsilon:.10f} Ht")
    print(f'Total energy: {E:.10f} Eh')
    print(f'Output orbital norm: {dr * np.sum(p_out):.12f}')


if __name__ == "__main__":
    main()
