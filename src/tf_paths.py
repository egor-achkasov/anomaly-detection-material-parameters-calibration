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

from measurements import load as measurements_load

import numpy as np
import tensorflow as tf
import sionna.rt as srt
from sionna.constants import PI

from typing import Tuple, List
import os

# Config
# Dataset
g_cfg_meas_round = 11  # Measurements round to load
g_cfg_num_samples = 10  # Number of samples to use from the dataset. Picked randomly.
g_cfg_batch_size = 3  # Number of samples in each batch (B)
# Fit
g_cfg_num_embeddings = 2  # L in the paper
g_cfg_learning_rate = 0.01  # beta in the paper
g_cfg_decay = tf.Variable(0.001, dtype=tf.float32)  # delta in the paper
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
    [0, 0, -PI/2],
    [0, 0, 0],
    [0, 0, -PI/2],
    [0, 0, 0],
    [0, 0, PI/2],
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
g_trainable_materials: List[srt.RadioMaterial] = []  # List of trainable materials in the scene
g_bandwidth: float  # Bandwidth of the signal (W in the paper)


@tf.function
def calc_material_parameters(omega: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
    """Calculate the material parameters from the read-out vectors and embeddings.

    Args:
        omega: Read-out and embeddings tensor. Shape (2, 4, num_materials, num_embeddings)

    Returns:
        Tuple containing:
            - cond: Conductivity of the materials.
            - perm: Relative permittivity of the materials.
            - scat: Scattering coefficient of the materials.
            - xpd: XPD coefficient of the materials.
    """
    dot = tf.reduce_sum(omega[0] * omega[1], axis=-1)
    cond = tf.exp(dot[0])
    perm = tf.exp(dot[1]) + 1.
    scat = tf.sigmoid(dot[2])
    xpd = tf.sigmoid(dot[3])
    return cond, perm, scat, xpd


@tf.function
def calc_omega(
    cond: tf.Tensor,
    perm: tf.Tensor,
    scat: tf.Tensor,
    xpd: tf.Tensor,
) -> tf.Tensor:
    """Calculate the omega vector from the material parameters.

    Args:
        cond: Conductivity of the materials.
        perm: Relative permittivity of the materials.
        scat: Scattering coefficient of the materials.
        xpd: XPD coefficient of the materials.

    Returns:
        The omega vector (shape: (2, 4, num_materials, num_embeddings,)).
    """
    num_materials = tf.shape(cond)[0]
    dot0 = tf.math.log(cond)
    dot1 = tf.math.log(perm - 1.)
    dot2 = -tf.math.log(1 / scat - 1)
    dot3 = -tf.math.log(1 / xpd - 1)
    dot = tf.stack([dot0, dot1, dot2, dot3], axis=0)
    w = tf.random.uniform((4, num_materials, g_cfg_num_embeddings), minval=-1, maxval=1, dtype=tf.float32)
    v = dot[:, :, tf.newaxis] / w
    return tf.stack([v, w], axis=0)


@tf.function
def set_omega(omega: tf.Tensor) -> None:
    """Set the trainable parameters in the scene from omega."""
    cond, perm, scat, xpd = calc_material_parameters(omega)
    for idx, mat in enumerate(g_trainable_materials):
        g_scene._radio_materials[mat.name].conductivity = tf.gather(cond, idx)
        g_scene._radio_materials[mat.name].relative_permittivity = tf.gather(perm, idx)
        g_scene._radio_materials[mat.name].scattering_coefficient = tf.gather(scat, idx)
        g_scene._radio_materials[mat.name].xpd_coefficient = tf.gather(xpd, idx)


g_alpha = tf.Variable(6e-9, dtype=tf.float32)  # Initial α_i
@tf.function
def objective(cirs_batch, batch_indices, omega, paths_buffers) -> tf.Variable:
    """Compute the objective function for the optimization.
    Returns the average loss over the batch as in (38) of the paper.
    """
    set_omega(omega)
    p_hat = tf.TensorArray(dtype=tf.float32, size=tf.shape(batch_indices)[0])
    tau_hat = tf.TensorArray(dtype=tf.float32, size=tf.shape(batch_indices)[0])
    for i in tf.range(tf.shape(batch_indices)[0]):
        ind = batch_indices[i]
        def get_a_tau(index):
            return g_scene.compute_fields(
                *paths_buffers[int(index)],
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
        a, tau = tf.py_function(
            get_a_tau, 
            [ind], 
            Tout=[tf.complex64, tf.float32]
        )
        # Record
        p_val = tf.reduce_sum(tf.abs(a) ** 2)
        tau_val = tf.reduce_mean(tau)
        p_hat = p_hat.write(i, p_val)
        tau_hat = tau_hat.write(i, tau_val)
    p_hat = p_hat.stack()
    tau_hat = tau_hat.stack()

    # Scale the batch: h_b ← √α_i * h_b
    p = tf.reduce_sum(tf.abs(cirs_batch) ** 2, axis=(0, 1, 2))
    alpha_hat = tf.reduce_sum(p[..., tf.newaxis] * p_hat) / (tf.reduce_sum(p_hat ** 2) + 1e-8)
    alpha = g_cfg_decay * g_alpha + (1 - g_cfg_decay) * alpha_hat
    alpha = tf.cast(alpha, tf.complex64)
    cirs_scaled = tf.sqrt(alpha) * cirs_batch
    p = tf.reduce_sum(tf.abs(cirs_scaled) ** 2, axis=(0, 1, 2))

    # Approximate tau_RMS as in (40, 41)
    total_channel_gain = tf.reduce_sum(p)
    p = p / (total_channel_gain + 1e-8)
    ls = np.arange(512) - 512 // 2 # Subcarrier indices
    tau_overline = tf.reduce_sum(ls[:, None] * p, axis=0)
    tau_rms = (ls - tau_overline) / g_bandwidth
    tau_rms = tf.sqrt(tf.reduce_sum((tau_rms ** 2)[:, None] * p))

    # Compute sample loss L_b as in (38)
    def smape(x, y):
        return tf.abs(x - y) / (tf.abs(x) + tf.abs(y) + 1e-8)
    losses = tf.reduce_mean(smape(p[..., tf.newaxis], p_hat), axis=0) + smape(tau_rms, tau_hat)
    # Average loss over the batch: L = (1/B) * sum(L_b)
    return tf.reduce_mean(losses)


if __name__ == "__main__":
    # Initialization
    # Scene
    print("Loading scene... ", end='', flush=True)
    g_scene = srt.load_scene(
        os.path.join(
            os.path.dirname(__file__),
            "..",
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
    print("Done")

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
    print("Loading measurements... ", end='', flush=True)
    data_dirpath = os.path.join(
        os.path.dirname(__file__),
        "..", "..", "data"
    )
    # [num_aps, num_rfs, num_seconds, num_subcarriers, 1000]
    cirs = measurements_load(data_dirpath, g_cfg_meas_round)
    # Cast to complex64
    cirs = cirs.astype(np.complex64)
    # Move num_seconds to 0 and 1000 to 1
    # [num_seconds, 1000, num_aps, num_rfs, num_subcarriers]
    cirs = cirs.transpose((2, 4, 0, 1, 3))
    # Unite num_seconds and 1000
    # [num_seconds * 1000, num_aps, num_rfs, num_subcarriers]
    cirs = cirs.reshape((cirs.shape[0] * cirs.shape[1], cirs.shape[2], cirs.shape[3], cirs.shape[4]))
    g_bandwidth = cirs.shape[-2] * g_cfg_subcarrier_spacing  # W in the paper
    print("Done")

    # Make the dataset
    # Contains:
    # - CIRs (shape (num_samples, num_aps, num_rfs, num_subcarriers))
    # - paths indices (shape (num_samples,))
    indices = np.random.randint(0, cirs.shape[0], (g_cfg_num_samples,))
    dataset = tf.data.Dataset.from_tensor_slices((cirs[indices], np.arange(g_cfg_num_samples)))
    assert dataset.cardinality() == g_cfg_num_samples

    # Trace paths
    print("Tracing paths... ", end="", flush=True)
    paths_buffers = []  # Initialize the paths buffers list
    tx_poss = g_cfg_tx_position_initial + indices[:, np.newaxis] * g_cfg_tx_velocity
    for tx_pos in tx_poss:
        g_scene._transmitters['tx'].position = tx_pos
        paths_buffers.append(g_scene.trace_paths(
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
    print("Done")

    # Fit the scene
    prev_loss = tf.Variable(1e10, dtype=tf.float32)
    omega = tf.random.uniform(
        (2, 4, len(g_trainable_materials), g_cfg_num_embeddings),
        minval=-1, maxval=1, dtype=tf.float32
    )
    omega = tf.Variable(omega, dtype=tf.float32)
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=g_cfg_learning_rate,
        # beta_1=0.9,
        # beta_2=0.999,
        # epsilon=1e-8,
    )

    print("Starting optimization...", flush=True)
    loss_history = []
    omega_history = []
    dataset = dataset.batch(g_cfg_batch_size)
    for cirs_batch, paths_indices_batch in dataset:
        with tf.GradientTape() as tape:
            curr_loss = objective(cirs_batch, paths_indices_batch, omega, paths_buffers)
        grad = tape.gradient(curr_loss, omega)
        optimizer.apply_gradients(zip([grad], [omega]))

        if g_cfg_record_loss:
            loss_history.append(curr_loss)
        if g_cfg_record_omegas:
            omega_history.append(omega.numpy().copy())

        # Check convergence: Stop if change in loss is below threshold
        if abs(prev_loss - curr_loss) < g_cfg_convergence_threshold:
            print("Converged")
            break
        prev_loss = curr_loss
        print(f"Loss: {curr_loss}", flush=True)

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
