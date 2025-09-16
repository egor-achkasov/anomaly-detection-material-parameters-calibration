# flake8: noqa: E501  # Ignore long lines

# Implementation following the
# "Learning Radio Environments by Differentiable Ray Tracing"
# 2024 NVIDIA paper
# http://dx.doi.org/10.1109/TMLCN.2024.3474639

# What this script does:
# - Loads the scene and measurements
# - Merges seconds and milliseconds (thus getting a total milliseconds dimension, further referred to as "samples")
# - Traces paths for each sample (picking random g_num_samples samples) with sionna rt Candidatecalculator and ImageMethod, generating a dataset of g_num_samples PathBuffers
# - Trains the scene material parameters according to Algorithm 1 in the paper
# - Saves the losses and the trainable parameters (omega) to files (losses.npy and omegas.npy)

from load_data import load_measurements

import numpy as np
import sionna.rt as srt

from typing import Tuple, List
from sys import stdout
import os

# Config
# Dataset
g_cfg_load_only_round = 11  # Set to None to load all rounds
g_cfg_num_samples = 10  # Number of samples to use from the dataset. Picked randomly.
g_cfg_batch_size = 3  # Number of samples in each batch (B)
# Fit
g_cfg_seed = 42  # Random seed for reproducibility
g_cfg_num_embeddings = 2  # L in the paper
g_cfg_learning_rate = 0.01  # beta in the paper
g_cfg_decay = 0.001  # delta in the paper
g_cfg_max_iterations = 5  # max number of iterations for the optimization
g_cfg_convergence_threshold = 1e-6
g_cfg_eps = 1e-6  # For numerical gradient calculation
g_cfg_keep_material_params = False  # If True, start fitting from the current material parameters
# RF
g_cfg_central_frequency = 3.75e9  # Set into scene.frequency
g_cfg_subcarrier_spacing = 100e6  # Delta_f in the paper
g_cfg_sampling_rate = 1. / 1000.
# Spacial
g_cfg_rx_locations = [
    [4, 5, 2.2],
    [4, 5, 2.2],
    [20.5, 8, 3],
    [20.5, 8, 3],
    [22, 0.5, 2.85],
    [22, 0.5, 2.85]
]
g_cfg_rx_orientations = [
    [0, 0, -np.pi/2],
    [0, 0, 0],
    [0, 0, -np.pi/2],
    [0, 0, 0],
    [0, 0, np.pi/2],
    [0, 0, 0]
]
g_cfg_tx_position_initial = np.array([5.5, 5, 0.5])  # Initial TX position
g_cfg_tx_velocity = np.array([0.0005, 0, 0])  # meters per millisecond
# Sionna
g_cfg_max_depth = 3
g_cfg_trace_paths_num_samples = 1000  # Number of samples to trace paths for
g_cfg_synthetic_array = False
g_cfg_los = True
g_cfg_specular_reflection = True
g_cfg_diffuse_reflection = True
g_cfg_refraction = True
# Output
g_cfg_record_loss = True
g_cfg_record_omegas = True

# Globals
g_scene: srt.Scene
g_losses: List[float]  # Losses history per iteration. Saved as a numpy array.
g_omega: np.ndarray  # Shape (2 * 4 * num_materials * num_embeddings) (2 - v/w, 4 - cond/perm/scat/xpd)
                     # Note that the array is flattened,
                     # so the first 4*num_materials*num_embeddings elements are v, and the rest are w
                     # Before saving, it is reshaped to (2, 4, num_materials, num_embeddings)
g_cirs: np.ndarray  # The dataset of channel impulse responses (CIRs) loaded from the measurements.
                    # Shape (num_samples, num_aps, num_rfs, num_subcarriers)
g_trainable_materials: List[srt.RadioMaterial] = []  # List of trainable materials in the scene
g_paths_buffers: List[Tuple]  # List of g_scene.trace_paths outputs for each sample,
                              # Each element is a tuple of 8: 4 srt.Paths and 4 srt.PathsTmpData
                              # Use each entry as: g_scene.compute_fields(*elem, ...)
                              # (length g_num_samples)
g_indices: np.ndarray  # Indices of the samples in the g_paths_buffers. Shape (g_num_samples,)
g_tx_poss: List[np.ndarray]  # List of TX positions for each sample (length g_num_samples)
g_bandwidth: float  # Bandwidth of the signal (W in the paper)


def calc_material_parameters(
    w: np.ndarray,
    v: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the material parameters from the read-out vectors and embeddings.

    Args:
        w: The embeddings (shape: (4, num_materials, num_embeddings)).
        v: The read-out vectors (shape: (4, num_materials, num_embeddings)).

    Returns:
        Tuple containing:
            - cond: Conductivity of the materials.
            - perm: Relative permittivity of the materials.
            - scat: Scattering coefficient of the materials.
            - xpd: XPD coefficient of the materials.
    """
    dot = np.sum(v * w, axis=-1)
    cond = np.exp(dot[0])
    perm = np.exp(dot[1]) + 1.

    def sigmoid(x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-x))
    scat = sigmoid(dot[2])
    xpd = sigmoid(dot[3])

    return cond, perm, scat, xpd


def calc_omega(
    cond: np.ndarray,
    perm: np.ndarray,
    scat: np.ndarray,
    xpd: np.ndarray,
) -> np.ndarray:
    """Calculate the omega vector from the material parameters.

    Args:
        cond: Conductivity of the materials.
        perm: Relative permittivity of the materials.
        scat: Scattering coefficient of the materials.
        xpd: XPD coefficient of the materials.

    Returns:
        The omega vector (shape: (2 * 4 * num_materials * num_embeddings,)).
    """
    num_materials = len(cond)

    dot = np.empty((4, num_materials), dtype=np.float32)
    dot[0] = np.log(cond)
    dot[1] = np.log(perm - 1.)

    def invert_sigmoid(x: np.ndarray) -> np.ndarray:
        return -np.log(1 / x - 1)
    dot[2] = invert_sigmoid(scat)
    dot[3] = invert_sigmoid(xpd)
    
    w = np.random.uniform(-1, 1, (4, num_materials, g_cfg_num_embeddings)).astype(np.float32)
    v = dot[:, :, np.newaxis] / w


    return np.concatenate([v.flatten(), w.flatten()])


def set_omega() -> None:
    """Set the trainable parameters in the scene from omega."""
    v = g_omega[:4 * len(g_trainable_materials) * g_cfg_num_embeddings].reshape(
        (4, len(g_trainable_materials), g_cfg_num_embeddings)
    )
    w = g_omega[4 * len(g_trainable_materials) * g_cfg_num_embeddings:].reshape(
        (4, len(g_trainable_materials), g_cfg_num_embeddings)
    )
    cond, perm, scat, xpd = calc_material_parameters(w, v)
    for idx, mat in enumerate(g_trainable_materials):
        g_scene._radio_materials[mat.name].conductivity = cond[idx]
        g_scene._radio_materials[mat.name].relative_permittivity = perm[idx]
        g_scene._radio_materials[mat.name].scattering_coefficient = scat[idx]
        g_scene._radio_materials[mat.name].xpd_coefficient = xpd[idx]


g_p_hat = np.empty((g_cfg_batch_size,), dtype=np.float32)
g_tau_hat = np.empty((g_cfg_batch_size,), dtype=np.float32)
g_alpha = 6e-9  # Initial α_i
def objective(batch_indices) -> float:
    """Compute the objective function for the optimization.
    Returns the average loss over the batch as in (38) of the paper.
    """
    set_omega()

    # Compute predicted CIR
    for i, ind in enumerate(batch_indices):
        a, tau = g_scene.compute_fields(
            *g_paths_buffers[ind],
            check_scene=False,
            scat_random_phases=False,
            testing=False,
        ).cir(
            los=g_cfg_los,
            reflection=g_cfg_specular_reflection,
            diffraction=g_cfg_refraction,
            scattering=g_cfg_diffuse_reflection,
            ris=False,
            cluster_ris_paths=False,
            num_paths=None,
        )
        a = a.numpy()
        tau = tau.numpy()
        a = a[~np.isnan(a)]
        tau = tau[tau != -1]
        g_p_hat[i] = np.sum(np.abs(a) ** 2)
        g_tau_hat[i] = np.mean(tau)

    # Scale the batch: h_b ← √α_i * h_b
    batch = g_cirs[batch_indices]
    p = np.sum(np.abs(batch) ** 2, axis=(0, 1, 2))
    alpha_hat = np.sum(p[:, None] * g_p_hat) / (np.sum(g_p_hat**2) + 1e-8)
    alpha = float(g_cfg_decay * g_alpha + (1 - g_cfg_decay) * alpha_hat)
    batch *= np.sqrt(alpha)
    p = np.sum(np.abs(batch) ** 2, axis=(0, 1, 2))

    # Approximate tau_RMS as in (40, 41)
    total_channel_gain = np.sum(p)
    p_scaled = p / (total_channel_gain + 1e-8)
    ls = np.arange(batch.shape[2]) - batch.shape[2] // 2  # Subcarrier indices
    tau_overline = np.sum(ls[:, None] * p_scaled)
    tau_rms = (ls - tau_overline) / g_bandwidth
    tau_rms = np.sqrt(np.sum((tau_rms ** 2)[:, None] * p_scaled))

    # Compute sample loss L_b as in (38)
    def smape(x, y):
        return np.abs(x - y) / (np.abs(x) + np.abs(y) + 1e-8)
    losses = np.mean(smape(p[:, None], g_p_hat), axis=0) + smape(tau_rms, g_tau_hat)

    # Average loss over the batch: L = (1/B) * sum(L_b)
    return float(np.mean(losses))


if __name__ == "__main__":
    # Initialization
    # Scene
    print("Loading scene...")
    g_scene = srt.load_scene(
        os.path.join(
            os.path.dirname(__file__),
            "scene",
            "scene.xml")
    )
    g_scene.frequency = g_cfg_central_frequency
    g_scene.tx_array = srt.PlanarArray(
        num_rows=1,
        num_cols=1,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="dipole",
        polarization="V",
    )
    g_scene.rx_array = srt.PlanarArray(
        num_rows=1,
        num_cols=1,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="dipole",
        polarization="VH",
    )
    for rx_idx, rx_loc in enumerate(g_cfg_rx_locations):
        rx = srt.Receiver(
            name=f"rx{rx_idx}",
            position=rx_loc,
            orientation=g_cfg_rx_orientations[rx_idx],
        )
        g_scene.add(rx)
    tx = srt.Transmitter(
        name="tx",
        position=g_cfg_tx_position_initial,
    )
    g_scene.add(tx)

    # Make trainable materials
    for mat in g_scene.radio_materials.values():
        if not mat.is_used:
            continue
        # Create new trainable material
        if g_cfg_keep_material_params:
            # Start from the current material parameters
            new_mat = srt.RadioMaterial(
                mat.name + "_train",
                relative_permittivity=mat.relative_permittivity,
                conductivity=mat.conductivity,
                scattering_coefficient=mat.scattering_coefficient,
                xpd_coefficient=mat.xpd_coefficient
            )
        else:
            new_mat = srt.RadioMaterial(mat.name + "_train",
                                        relative_permittivity=3.0,
                                        conductivity=0.1)
        g_scene.add(new_mat)
        g_trainable_materials.append(new_mat)

    # Assign trainable materials to the corresponding objects
    for obj in g_scene.objects.values():
        obj.radio_material = obj.radio_material.name + "_train"

    # Load the measurements
    print("Loading measurements...")
    data_dirpath = os.path.join(
        os.path.dirname(__file__),
        "..", "data"
    )
    g_cirs = load_measurements(data_dirpath, g_cfg_load_only_round)[0]
    g_bandwidth = g_cirs.shape[-2] * g_cfg_subcarrier_spacing  # W in the paper
    g_cirs = g_cirs[0].reshape(
        (g_cirs.shape[1],
         g_cirs.shape[2],
         g_cirs.shape[4],
         g_cirs.shape[3] * g_cirs.shape[5],)
    )  # Reshape to (num_aps, num_rfs, num_subcarriers, num_samples)
    # Transpose to (num_samples, num_aps, num_rfs, num_subcarriers)
    g_cirs = np.transpose(g_cirs, (3, 0, 1, 2))

    # Trace paths
    g_paths_buffers = []  # Initialize the paths buffers list
    g_indices = np.random.randint(g_cirs.shape[0], size=g_cfg_num_samples)
    for j, i in enumerate(g_indices):  # For each sample
        stdout.write(f"\rTracing paths for sample {j}/{g_cfg_num_samples} ({i})...")
        stdout.flush()

        tx_pos = g_cfg_tx_position_initial + i * g_cfg_tx_velocity
        g_scene._transmitters['tx'].position = tx_pos

        g_paths_buffers.append(g_scene.trace_paths(
            max_depth=g_cfg_max_depth,
            num_samples=g_cfg_trace_paths_num_samples,
            los=g_cfg_los,
            reflection=g_cfg_specular_reflection,
            diffraction=g_cfg_refraction,
            scattering=g_cfg_diffuse_reflection,
            ris=False,
            edge_diffraction=False,
            check_scene=False,
        ))
    print()
    g_cirs = g_cirs[g_indices]

    # Fit the scene
    prev_loss = np.inf  # Initialize previous loss for convergence check
    omega_size = 2 * 4 * len(g_trainable_materials) * g_cfg_num_embeddings
    g_omega = np.random.uniform(-1, 1, omega_size).astype(np.float32)
    omega_grad = np.empty_like(g_omega)

    # Adam optimizer parameters
    m = np.zeros_like(g_omega)
    v = np.zeros_like(g_omega)
    beta1 = 0.9  # Exponential decay rate for first moment
    beta2 = 0.999  # Exponential decay rate for second moment
    eps = 1e-8  # Small constant for numerical stability

    loss_history = []
    omega_history = []
    for i in range(g_cfg_max_iterations):
        print(f"Iteration {i + 1}/{g_cfg_max_iterations}...")
        
        # Draw a random batch
        batch_indices = np.random.choice(
            g_cfg_num_samples,
            g_cfg_batch_size,
            replace=False,
        )

        # Loss
        curr_loss = objective(batch_indices)
        print(f"Current loss: {curr_loss:.6f}")

        # Compute gradient
        for j in range(g_omega.size):
            stdout.write(f"\rCalculating gradient for parameter {j + 1}/{g_omega.size}...")
            stdout.flush()
            g_omega[j] += g_cfg_eps
            fun_plus = objective(batch_indices)
            g_omega[j] -= 2 * g_cfg_eps
            fun_minus = objective(batch_indices)
            g_omega[j] += g_cfg_eps
            omega_grad[j] = (fun_plus - fun_minus) / (2 * g_cfg_eps)

        # Adam optimization step
        m = beta1 * m + (1 - beta1) * omega_grad
        v = beta2 * v + (1 - beta2) * (omega_grad ** 2)
        m_hat = m / (1 - beta1 ** (i + 1))  # Bias correction
        v_hat = v / (1 - beta2 ** (i + 1))  # Bias correction
        g_omega = g_omega - g_cfg_learning_rate * m_hat / (np.sqrt(v_hat) + eps)

        # Update the scene parameters with the new omega
        set_omega()

        # Record the loss and omega
        if g_cfg_record_loss:
            loss_history.append(curr_loss)
        if g_cfg_record_omegas:
            omega_history.append(np.copy(g_omega))

        # Check convergence: Stop if change in loss is below threshold
        if abs(prev_loss - curr_loss) < g_cfg_convergence_threshold:
            stdout.write(f"Converged at iteration {i}\n")
            break
        prev_loss = curr_loss

        msg = f"Iteration {i}, Loss: {curr_loss:.6f}\n"
        for mat in g_trainable_materials:
            mat_params = g_scene.get(mat.name)
            msg += (f"{mat.name}: "
                    f"Cond: {mat_params.conductivity.numpy():.6f}, "
                    f"Perm: {mat_params.relative_permittivity.numpy():.6f}, "
                    f"Scat: {mat_params.scattering_coefficient.numpy():.6f}, "
                    f"XPD: {mat_params.xpd_coefficient.numpy():.6f}\n")
        print(msg)

    # Final update to scene parameters
    set_omega()
    print("Training completed")

    # Save the losses and omegas
    losses = np.asarray(loss_history)
    omegas = np.asarray(omega_history)
    if g_cfg_record_loss:
        np.save("losses.npy", losses)
        print("Saved losses to losses.npy: ", losses.shape)
    if g_cfg_record_omegas:
        omegas = omegas.reshape(
            (-1, 2, 4, len(g_trainable_materials), g_cfg_num_embeddings)
        )
        np.save("omegas.npy", omegas)
        print("Saved omegas to omegas.npy: ", omegas.shape)
