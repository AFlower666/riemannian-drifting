# Synthetic datasets

The project generates 3,000 points for each dataset using seed 42. The arrays are in [`data/`](data/) and the generator settings are in [`configs/`](configs/).

| Dataset | Shape | Labels |
| --- | --- | --- |
| [3×3 SPD mixture](data/synthetic_spd_mixture.npy) | `(3000, 3, 3)` | [SPD mixture labels](data/spd_labels.npy) |
| [Uniform sphere](data/sphere_uniform.npy) | `(3000, 3)` | |
| [von Mises–Fisher sphere mixture](data/sphere_vmf.npy) | `(3000, 3)` | [Sphere mixture labels](data/sphere_vmf_labels.npy) |

Install the [project dependencies](../requirements.txt), then run these commands from this directory.

```bash
python src/generate_spd_mixture.py
python src/generate_sphere_uniform.py
python src/generate_sphere_vmf.py
python src/check_datasets.py
```
