import argparse
import json
from pathlib import Path

import h5py
import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import DIM, High_Coords, Low_Coords, load_scene
from model import create_mode
from simulation import rollout


def load_checkpoint(run_dir, device):
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    best = json.loads((run_dir / "best.json").read_text(encoding="utf-8"))

    model = create_mode(
        step_per_call=config["steps_per_call"],
        width=config["width"],
        depth=config["depth"],
    ).to(device)

    weights = torch.load(
        run_dir / "best.ckpt",
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(weights)
    model.eval()

    gmean = torch.tensor(best["gmean"], dtype=torch.float32, device=device)
    gstd = torch.tensor(best["gstd"], dtype=torch.float32, device=device)

    return model, config, gmean, gstd


@torch.no_grad()
def rollout_scene(model, config, gmean, gstd, scene_path, max_steps, device):
    # 前两个原始帧用于建立初始位置和位移，之后每帧对应一个预测目标。
    frames = slice(0, max_steps + 2) if max_steps else slice(None)
    scene = load_scene(scene_path, frames=frames)
    sim = scene["sim"]
    types = scene["types"]

    steps = len(sim) - 1
    if steps < 1:
        raise ValueError(f"轨迹至少需要三个原始帧：{scene_path}")

    m = config["steps_per_call"]
    num_calls = (steps + m - 1) // m

    _, particles, _ = rollout(
        model,
        sim[:1].to(device),
        types.unsqueeze(0).to(device),
        num_calls=num_calls,
        grid_size=tuple(config["grid_size"]),
        gmean=gmean,
        gstd=gstd,
    )

    # sim[0] 是初始状态。第一帧预测对应 sim[1]。
    prediction = particles[0, :steps].cpu()
    reference = sim[1:steps + 1]

    return prediction, reference, types


def position_mse_per_frame(prediction, reference, types):
    water = types == 1
    if not water.any():
        raise ValueError("轨迹中没有水粒子。")

    difference = prediction[:, water, :DIM] - reference[:, water, :DIM]

    # 保留时间维。每一帧对所有水粒子及 x、y 坐标求均值。
    return difference.square().mean(dim=(1, 2))


def save_rollout(path, prediction, reference, types):
    with h5py.File(path, "w") as f:
        f.create_dataset("predicted_rollout", data=prediction.numpy())
        f.create_dataset("ground_truth_rollout", data=reference.numpy())
        f.create_dataset("types", data=types.numpy())


def plot_mse(path, mse):
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(range(1, len(mse) + 1), mse.numpy())
    ax.set(xlabel="Prediction step", ylabel="Position MSE")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_comparison(path, prediction, reference, types):
    steps = [step for step in (1, 30, 100) if step <= len(prediction)]
    water = types.numpy() == 1

    fig, axes = plt.subplots(
        2,
        len(steps),
        figsize=(3.6 * len(steps), 7),
        squeeze=False,
    )

    for col, step in enumerate(steps):
        # 预测步数从 1 开始，张量下标从 0 开始。
        ref = reference[step - 1, :, :DIM].numpy()
        pred = prediction[step - 1, :, :DIM].numpy()

        for row, (label, points) in enumerate(
            (("Reference", ref), ("Prediction", pred))
        ):
            ax = axes[row, col]
            ax.scatter(*points[~water].T, s=1, c="gray")
            ax.scatter(*points[water].T, s=2, c="tab:blue")
            ax.set(
                xlim=(Low_Coords[0], High_Coords[0]),
                ylim=(Low_Coords[1], High_Coords[1]),
                aspect="equal",
                title=f"{label}, step {step}",
            )

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    torch.set_float32_matmul_precision("high")
    parser = argparse.ArgumentParser(
        description="Evaluate NeuralMPM on WaterRamps"
    )
    parser.add_argument("--run", type=Path, required=True, help="训练输出目录")
    parser.add_argument(
        "--scene", type=Path, required=True, help="单条 .h5 轨迹或测试集目录"
    )
    parser.add_argument(
        "--stats", type=Path, help="训练集预先计算的归一化统计量 HDF5"
    )
    parser.add_argument("--emd", action="store_true", help="计算原版 Sinkhorn EMD")
    parser.add_argument(
        "--steps", type=int, default=100, help="预测步数，0 表示整条轨迹"
    )
    parser.add_argument("--output", type=Path, help="评估结果保存目录")
    args = parser.parse_args()

    if args.steps < 0:
        parser.error("--steps 必须大于等于 0。")

    # 单文件用于预览，目录用于逐条评估并汇总。
    is_directory = args.scene.is_dir()
    if is_directory:
        paths = sorted(args.scene.glob("sim_*.h5"))
    elif args.scene.is_file() and args.scene.suffix.lower() == ".h5":
        paths = [args.scene]
    else:
        paths = []

    if not paths:
        parser.error(f"找不到评估轨迹：{args.scene}")

    if args.stats is not None and not args.stats.is_file():
        parser.error(f"找不到归一化统计量文件：{args.stats}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config, gmean, gstd = load_checkpoint(args.run, device)

    # 正式测试使用训练分包的预计算统计量。
    # 单场景预览默认使用 best.json 中与权重配套的统计量。
    if args.stats is not None:
        with h5py.File(args.stats, "r") as stats:
            gmean = torch.as_tensor(
                stats["mean"][()], dtype=torch.float32, device=device,
            )
            gstd = torch.as_tensor(
                stats["std"][()], dtype=torch.float32, device=device,
            )

    if args.emd:
        from neuralmpm.util.metrics import emd

    def summarize(values):
        return {
            "steps": values.tolist(),
            "mean": values.mean().item(),
            "std": values.std(unbiased=False).item(),
        }

    output = args.output or args.run / "evaluation" / args.scene.stem
    output.mkdir(parents=True, exist_ok=True)

    scene_scores = []

    for path in paths:
        prediction, reference, types = rollout_scene(
            model, config, gmean, gstd, path, args.steps, device,
        )

        # rollout_scene() 已经将预测帧和真值帧对齐。
        mse = position_mse_per_frame(prediction, reference, types)
        metrics = {"mse": summarize(mse)}

        if args.emd:
            water = types == 1
            pred_chunks = prediction[:, water, :DIM].split(4)
            truth_chunks = reference[:, water, :DIM].split(4)

            # 每次处理最多 4 帧，最后不足 4 帧的部分也参与计算。
            emd_values = torch.cat([
                torch.as_tensor(emd(pred.numpy(), truth.numpy(), num_chunks=1))
                for pred, truth in zip(pred_chunks, truth_chunks)
            ])
            metrics["emd"] = summarize(emd_values)

        scene_output = output / path.stem if is_directory else output
        scene_output.mkdir(parents=True, exist_ok=True)

        save_rollout(scene_output / "rollout.h5", prediction, reference, types)
        (scene_output / "metrics.json").write_text(
            json.dumps(metrics, indent=2),
            encoding="utf-8",
        )

        if not is_directory:
            plot_mse(scene_output / "mse_curve.png", mse)
            plot_comparison(scene_output / "preview.png", prediction, reference, types)

        scores = {key: value["mean"] for key, value in metrics.items()}
        scene_scores.append(scores)
        print(f"{path.stem} steps={len(mse)} mse={scores['mse']:.6g}")

    if is_directory:
        # 先算每条轨迹的时间平均，再让每条轨迹等权参与汇总。
        summary = {
            "num_scenes": len(scene_scores),
            "mean": {
                key: sum(score[key] for score in scene_scores) / len(scene_scores)
                for key in scene_scores[0]
            },
        }
        (output / "summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

    print(f"结果目录：{output.resolve()}")


if __name__ == "__main__":
    main()
