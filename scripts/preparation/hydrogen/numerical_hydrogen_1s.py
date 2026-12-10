
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.integrate import trapezoid
import matplotlib.pyplot as plt


def main():
    r_max = 12.0                        # Sets max r-value in bohr
    N = 239                             # Amount of inner gridpoints

    # Run the below function call to numerically compute H 1s from the the constructed wavefunction
    # constructed_wavefunction(r_max, N, output=True)

    # Run the below function call to numerically compute H 1s from the the exact wavefunction
    # exact_wavefunction(r_max, N, output=True)

    dr_values = [0.1, 0.05, 0.025, 0.0125]
    r_max_values = [8.0, 8.5, 9.0, 9.5, 10, 11, 12, 14, 16]

    # Run the below function call to check numerical convergence using the specified dr and r_max values
    convergence(r_max, dr_values, r_max_values)


def constructed_wavefunction(r_max, N, output=False):
    """"
    Construct wavefunction and return H 1s energy
    Output boolean determines whether plots and values are printed
    """
    r = np.linspace(0.0, r_max, N + 2)  # Create each r-value
    dr = r[1] - r[0]                    # Spacing between r

    r_inner = r[1:-1]                   # Interior points

    # Exact H 1s orbital (for comparison only)
    u_H = 2.0 * r * np.exp(-r)

    Z = 1

    diag = 1 / (dr)**2 - Z/r_inner
    offdiag = np.full(N - 1, - 1 / (2*dr**2))

    assert len(r_inner) == N
    assert len(diag) == N
    assert len(offdiag) == N - 1

    energies, vectors = eigh_tridiagonal(
        diag, offdiag, select="i", select_range=(0, 0))

    epsilon = energies[0]       # Finding 1s state
    x = vectors[:, 0]           # Extracting eigenvectors for 1s state

    u = x / np.sqrt(dr)         # Normalization

    u_inner = np.zeros(N+2)
    u_inner = u

    # Energy buildup
    Tmat = (np.diag(np.full(N, 1.0 / dr**2))
            + np.diag(offdiag, k=1) + np.diag(offdiag, k=-1))
    Vmat = np.diag(-Z / r_inner)
    norm = dr * np.einsum('i,i->', u_inner, u_inner)
    T_grid = dr * np.einsum('i,ij,j->', u_inner, Tmat, u_inner)
    V_grid = dr * np.einsum('i,ij,j->', u_inner, Vmat, u_inner)

    if output:
        print("------Constructed Wavefunction------")
        print("Normalization: ", round(norm, 4))
        print("Kinetic energy: ", round(T_grid, 4), " Ht")
        print("Potential energy: ", round(V_grid, 4), " Ht")
        print("Total energy (T + V): ", round(V_grid + T_grid, 4), " Ht")
        print("")

        # Plotting
        plt.figure()
        plt.plot(r_inner, u_inner, label='Numerical')
        plt.plot(r, u_H, '--', label='Exact')
        plt.xlabel('r (bohr)')
        plt.ylabel('u(r)')
        plt.legend()
        plt.savefig(
            "figures/hydrogen/hydrogen_1s_constructed_wavefunction.png", dpi=300)
        plt.show()
        plt.close()

    return epsilon, dr, T_grid, V_grid


def exact_wavefunction(r_max, N, output=False):
    """
    Uses exact wavefunction to compute and return H 1s energy
    Output boolean determines whether plots and values are printed
    """
    r = np.linspace(0.0, r_max, N + 2)  # Create each r-value
    dr = r[1] - r[0]                    # Spacing between r

    u_H = 2.0 * r * np.exp(-r)          # Function for u_H
    p_H = u_H**2                        # Probability density u_H

    # Normalization
    norm_H = trapezoid(u_H**2, x=r)

    # Potential energy
    pot_energy = np.zeros_like(r)
    pot_energy[0] = 0
    pot_energy[1:] = -u_H[1:]**2 / r[1:]
    pot_energy_tot = trapezoid(pot_energy, r)

    # Kinetic energy
    kin_energy = np.zeros_like(r)
    u_drdr = np.zeros_like(r)
    u_drdr[1:-1] = (u_H[:-2] - 2*u_H[1:-1] + u_H[2:]) / dr**2
    kin_energy = u_H*-0.5*u_drdr
    kin_energy_tot = trapezoid(kin_energy, r)

    # Total energy
    energy_tot = kin_energy_tot + pot_energy_tot

    # Error with analytical derivative
    analytical_u_drdr = (2*r - 4)*np.exp(-r)
    error = u_drdr[1:-1] - analytical_u_drdr[1:-1]

    if output:
        print("------Exact Wavefunction------")
        print("Normalization: ", round(norm_H, 4))
        print("Potential energy: ", round(pot_energy_tot, 4), " Ht")
        print("Kinetic energy: ", round(kin_energy_tot, 4), " Ht")
        print("Total energy H 1s: ", round(energy_tot, 4), " Ht")
        print("Max error in derivatives: ", round(
            np.max(np.abs(error)), 4), " Ht")
        print("")

        # Plotting
        fig, ax = plt.subplots(2, 1)

        ax[0].plot(r, u_H)
        ax[0].set_xlabel("r (bohr)")
        ax[0].set_ylabel(r"$u_H(r)$")
        ax[0].set_title("Hartree potential")

        ax[1].plot(r, p_H)
        ax[1].set_xlabel("r (bohr)")
        ax[1].set_ylabel(r"$p_H(r)$")
        ax[1].set_title("Probability density")

        fig.suptitle("Hydrogen atom")

        fig.tight_layout()
        fig.savefig(
            "figures/hydrogen/hydrogen_exact_1s_wavefunction.png", dpi=300)
        plt.show()
        plt.close(fig)

    return energy_tot, dr, kin_energy_tot, pot_energy_tot


def convergence(r_max, dr_values, r_max_values):
    """
    Computes convergence at varying r_max and dr
    """

    N_values = [round(r_max / dr_value) - 1 for dr_value in dr_values]

    dr_energies = np.zeros(len(dr_values))
    dr_error = np.zeros(len(dr_values))

    print("---Table: varying dr---")

    for i, N_value in enumerate(N_values):
        e_i, dr_i, T_i, V_i = constructed_wavefunction(r_max, N_value)

        dr_energies[i] = e_i
        dr_error[i] = np.abs(dr_energies[i] + 0.5)
        TVe = T_i + V_i - e_i
        print(
            f"N: {N_value}, dr: {dr_i}, E: {round(e_i, 4)} Ht, error: {round(dr_error[i], 5)} Ht, T+V-e: {np.abs(round(TVe, 10))} Ht")

    slope, intercept = np.polyfit(np.log(dr_values),
                                  np.log(dr_error), 1)

    print(f"Observed convergence order in dr = {slope:.1f}    (Should be 2)\n")

    print("---Table: varying r_max (dr = 0.05)---")

    r_max_results = np.zeros(len(r_max_values))

    for i, r_max_value in enumerate(r_max_values):
        N_i = round(r_max_value / 0.05) - 1
        e_i, dr_i, T_i, V_i = constructed_wavefunction(r_max_value, N_i)

        r_max_results[i] = e_i
        TVe = T_i + V_i - e_i

        print(
            f"R_max: {r_max_value}, E: {round(e_i, 4)} Ht, error: {round(np.abs(e_i + 0.5), 5)} Ht, T+V-e: {np.abs(round(TVe, 10))} Ht")

    print("")

    fig, ax = plt.subplots(2, 1)

    ax[0].plot(dr_values, dr_energies)
    ax[0].set_xlabel("dr [bohr]")
    ax[0].set_ylabel("Energy [Ht]")
    ax[0].set_title("Energies with varying dr")

    ax[1].plot(r_max_values, r_max_results+0.5)
    ax[1].set_xlabel("r_max [bohr]")
    ax[1].set_ylabel("Energy [Ht]")
    ax[1].set_title("Error in energy with varying r_max (dr = 0.05)")

    fig.suptitle("Convergence")

    fig.tight_layout()
    fig.savefig("figures/hydrogen/hydrogen_1s_convergence.png", dpi=300)
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
