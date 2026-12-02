import numpy as np
import json
import os


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    return config


def sample_uniform_sphere(n, dim):
    # Uniform sampling on the (dim-1)-sphere via the normal-vector method:
    # draw a standard normal vector and normalize it. This gives a
    # surface-area-uniform distribution (no clumping along any axis).
    z = np.random.randn(n, dim)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    return z / norms


def generate_sphere_uniform(config):
    num_samples = config["num_samples"]
    dim = config["sphere_dim"]

    np.random.seed(config["random_seed"])

    points = sample_uniform_sphere(num_samples, dim)
    return points


if __name__ == "__main__":
    config_path = "../configs/sphere_config.json"
    config = load_config(config_path)

    points = generate_sphere_uniform(config)

    print("Points shape:", points.shape)
    print("Norms (should all be 1.0):", np.linalg.norm(points, axis=1)[:5])

    os.makedirs("../data", exist_ok=True)
    np.save(config["output_uniform"], points)
    print("Uniform sphere dataset saved!")
