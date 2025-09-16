from typing import Tuple
import numpy as np
import matplotlib.pyplot as plt

from sys import argv

if len(argv) != 2:
    raise RuntimeError(f"Usage: python {argv[0]} path")
if argv[1][-1] != '/':
    argv[1] += '/'


def calc_material_parameters(
    w: np.ndarray,
    v: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the material parameters from the read-out vectors and embeddings."""
    dot = np.sum(v * w, axis=-1)
    cond = np.exp(dot[0])
    perm = np.exp(dot[1]) + 1.
    scat = 1 / (1 + np.exp(-dot[2]))
    xpd = 1 / (1 + np.exp(-dot[3]))
    return cond, perm, scat, xpd


trainable_materials_names = [
    "itu_wood_train",
    "itu_plasterboard_train",
    "itu_metal_train",
    "itu_concrete_train",
]
num_materials = len(trainable_materials_names)

omegas = np.load(argv[1] + "omegas.npy")
omegas = omegas.reshape(omegas.shape[0], 2, 4, num_materials, -1)
print("Loaded omegas: ", omegas.shape)

loss = np.load(argv[1] + "losses.npy")
print("Loaded loss: ", loss.shape)

v = omegas[:, 0, :, :, :]  # Shape: (num_iterations, 4, num_materials, num_embeddings)
w = omegas[:, 1, :, :, :]  # Shape: (num_iterations, 4, num_materials, num_embeddings)

# Initialize arrays to store parameters for all iterations
num_iterations = v.shape[0]
cond_all = np.zeros((num_iterations, num_materials))
perm_all = np.zeros((num_iterations, num_materials))
scat_all = np.zeros((num_iterations, num_materials))
xpd_all = np.zeros((num_iterations, num_materials))

# Calculate parameters for all iterations
for i in range(num_iterations):
    cond, perm, scat, xpd = calc_material_parameters(w[i], v[i])
    cond_all[i] = cond
    perm_all[i] = perm
    scat_all[i] = scat
    xpd_all[i] = xpd

# Plotting
fig, ax = plt.subplots(4, num_materials + 1, figsize=(12, 8))
fig.delaxes(ax[1, -1])
fig.delaxes(ax[2, -1])
fig.delaxes(ax[3, -1])
fig.suptitle(f"Material parameters over iterations ({argv[1]})")
ax[0, 0].set_ylabel("Conductivity (S/m)")
ax[1, 0].set_ylabel("Relative Permittivity")
ax[2, 0].set_ylabel("Scattering Coefficient")
ax[3, 0].set_ylabel("XPD Coefficient")
for a in ax.flat:
    a.set_xlabel("Iterations")

# Plot for each material
for i, mat_name in enumerate(trainable_materials_names):
    ax[0, i].set_title(mat_name)
    ax[0, i].plot(cond_all[:, i], label=mat_name)
    ax[1, i].plot(perm_all[:, i], label=mat_name)
    ax[2, i].plot(scat_all[:, i], label=mat_name)
    ax[3, i].plot(xpd_all[:, i], label=mat_name)

# Plot loss
ax[0, -1].plot(loss, label="Loss", color='black', linestyle='--')
ax[0, -1].set_title("Overall loss")
ax[0, -1].set_ylabel("Loss")

plt.tight_layout()
plt.show()
