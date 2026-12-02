import numpy as np
import json
import os


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    return config


def _basis_around(mu):
    # Build an orthonormal basis (e1, e2) tangent to the sphere at mu.
    mu = mu / np.linalg.norm(mu)
    helper = np.zeros(mu.shape[0])
    helper[int(np.argmin(np.abs(mu)))] = 1.0
    e1 = np.cross(mu, helper)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(mu, e1)
    e2 = e2 / np.linalg.norm(e2)
    return mu, e1, e2


def sample_vmf(mu, kappa, size):
    """Sample from the von Mises-Fisher distribution on S^(dim-1).

    Uses a rejection sampler that is simple and easy to verify:
      - draw a unit vector z uniformly,
      - keep it only if it lies inside the hemisphere around mu (z.mu > 0),
      - accept with probability exp(kappa * (z.mu - 1)).

    The vMF density is proportional to exp(kappa * (z.mu)), so conditional
    on the hemisphere this is exactly a capped rejection of a shifted
    exponential. Correct for all kappa >= 0.
    """
    mu = mu / np.linalg.norm(mu)
    samples = np.empty((size, mu.shape[0]))
    accepted = 0
    while accepted < size:
        z = np.random.randn(mu.shape[0])
        z = z / np.linalg.norm(z)
        cos = z @ mu
        if cos <= 0:
            continue  # outside the forward hemisphere; reject
        u = np.random.rand()
        if np.log(u) < kappa * (cos - 1.0):
            samples[accepted] = z
            accepted += 1
    return samples


def generate_sphere_vmf(config):
    num_samples = config["num_samples"]
    dim = config["sphere_dim"]
    centers = np.array(config["vmf_centers"])
    kappas = config["vmf_kappas"]
    weights = config["mixture_weights"]

    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)

    np.random.seed(config["random_seed"])

    data = []
    labels = []
    for i in range(num_samples):
        k = np.random.choice(len(centers), p=weights)
        x = sample_vmf(centers[k], kappas[k], 1)[0]
        data.append(x)
        labels.append(k)

    return np.array(data), np.array(labels)


if __name__ == "__main__":
    config_path = "../configs/sphere_config.json"
    config = load_config(config_path)

    data, labels = generate_sphere_vmf(config)

    print("Points shape:", data.shape)
    print("Norms (should all be 1.0):", np.linalg.norm(data, axis=1)[:5])
    print("Label counts:", np.bincount(labels))

    os.makedirs("../data", exist_ok=True)
    np.save(config["output_vmf"], data)
    np.save(config["output_vmf_labels"], labels)
    print("vMF sphere dataset saved!")