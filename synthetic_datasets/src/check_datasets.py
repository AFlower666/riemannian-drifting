import numpy as np
import os

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def check_spd():
    path = os.path.join(DATA, "synthetic_spd_mixture.npy")
    if not os.path.exists(path):
        print("SPD data not found, skipping.")
        return
    X = np.load(path)
    symmetric = np.allclose(X, np.transpose(X, (0, 2, 1)))
    eigs = np.linalg.eigvalsh(X)
    all_pd = bool((eigs > 0).all())
    print("=== SPD ===")
    print("shape:", X.shape)
    print("symmetric:", symmetric)
    print("min eigenvalue:", eigs.min())
    print("all positive definite:", all_pd)


def check_uniform():
    path = os.path.join(DATA, "sphere_uniform.npy")
    if not os.path.exists(path):
        print("Uniform sphere data not found, skipping.")
        return
    P = np.load(path)
    norms = np.linalg.norm(P, axis=1)
    print("=== Sphere (uniform) ===")
    print("shape:", P.shape)
    print("min norm:", norms.min(), " max norm:", norms.max())
    print("all unit vectors:", bool(np.allclose(norms, 1.0)))
    # Rough uniformity sanity: mean should be near the origin.
    print("mean (near [0,0,0] if uniform):", P.mean(axis=0))


def check_vmf():
    path = os.path.join(DATA, "sphere_vmf.npy")
    lpath = os.path.join(DATA, "sphere_vmf_labels.npy")
    if not os.path.exists(path):
        print("vMF sphere data not found, skipping.")
        return
    P = np.load(path)
    labels = np.load(lpath)
    norms = np.linalg.norm(P, axis=1)
    print("=== Sphere (vMF mixture) ===")
    print("shape:", P.shape)
    print("all unit vectors:", bool(np.allclose(norms, 1.0)))
    print("label counts:", np.bincount(labels))
    for k in range(len(np.unique(labels))):
        idx = labels == k
        print(f"  cluster {k} centroid:", P[idx].mean(axis=0))


if __name__ == "__main__":
    check_spd()
    print()
    check_uniform()
    print()
    check_vmf()
