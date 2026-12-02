import numpy as np
import json
import os
from scipy.linalg import expm


def load_config(config_path):

    with open(
        config_path,
        "r",
        encoding="utf-8"
    ) as f:

        config = json.load(f)

    return config



def generate_spd_mixture(config):

    num_samples = config["num_samples"]

    dim = config["matrix_dimension"]

    num_clusters = config["num_clusters"]

    weights = config["mixture_weights"]

    noise_scale = config["noise_scale"]


    data = []

    labels = []


    # 设置随机种子
    np.random.seed(
        config["random_seed"]
    )


    # 手动设计cluster中心
    cluster_centers = [

        np.eye(dim) * 0.8,

        np.eye(dim) * 1.5,

        np.eye(dim) * (-0.5)

    ]


    for i in range(num_samples):


        # 根据概率选择cluster

        k = np.random.choice(
            num_clusters,
            p=weights
        )


        # 生成对称噪声

        noise = np.random.randn(
            dim,
            dim
        )


        noise = (
            noise + noise.T
        ) / 2


        # symmetric matrix

        S = (
            cluster_centers[k]
            +
            noise_scale * noise
        )


        # matrix exponential

        X = expm(S)


        data.append(X)

        labels.append(k)


    return (
        np.array(data),
        np.array(labels)
    )



if __name__ == "__main__":


    # config路径

    config_path = (
        "../configs/spd_config.json"
    )


    config = load_config(
        config_path
    )


    data, labels = generate_spd_mixture(
        config
    )


    print(
        "Data shape:",
        data.shape
    )

    print(
        "Labels shape:",
        labels.shape
    )


    # 创建输出目录

    os.makedirs(
        "../data",
        exist_ok=True
    )


    np.save(
        config["output_data"],
        data
    )


    np.save(
        config["output_labels"],
        labels
    )


    print(
        "Dataset saved!"
    )