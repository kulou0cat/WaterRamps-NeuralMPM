import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from data import DIM, High_Coords, Low_Coords, load_scene, load_training_buffer
from model import create_mode
from simulation import advance_bundle, rollout
from transfers import create_grid_cluster_batch, find_size, get_voxel_centers


DEFAULT_AREA_EPSILON = 0.016


def scene_paths(path):
    paths = sorted(path.glob("sim_*.h5")) if path.is_dir() else [path]
    if not paths or any(p.suffix != ".h5" or not p.is_file() for p in paths):
        raise ValueError(f"找不到轨迹文件：{path}")
    return paths


@torch.no_grad()
def build_scene_grids(sim, types, grid_size, device):
    """先为尚未填充粒子的轨迹计算网格。"""
    low = torch.tensor(Low_Coords, device=device)
    high = torch.tensor(High_Coords, device=device)
    size = torch.stack([
        find_size(low[i], high[i], grid_size[i]) for i in range(DIM)
    ])

    with torch.device(device):
        coords = get_voxel_centers(size, low, high)

    types = types.to(device)
    grids = []

    # 分批做 P2G，预计算好的网格放回 CPU。
    for frames in sim.split(32):
        frames = frames.to(device)
        grid = create_grid_cluster_batch(
            coords,
            frames[..., :DIM].clamp(min=low, max=high),
            frames[..., DIM:],
            types.unsqueeze(0).expand(len(frames), -1),
            2, None, low, high, size,
        )
        grids.append(grid.cpu())

    return torch.cat(grids, dim=0)


@torch.no_grad()
def grid_statistics(scene_grids, device):
    """对当前缓冲区所有轨迹的网格统一计算通道统计量。"""
    grids = torch.cat(scene_grids, dim=0)
    mean = grids.mean(dim=(0, 1, 2))
    std = grids.std(dim=(0, 1, 2))
    std = torch.where(std == 0, torch.ones_like(std), std)
    return mean.to(device), std.to(device)


def area_preservation_loss(displacement, input_grid, spacing, epsilon):
    """返回各样本局部面积超限均值之和，空掩码样本贡献零。"""
    # G2P 网格布局为 [B, H(y), W(x), C]，只用中心和四个差分邻格。
    fluid = (input_grid[..., 3] > 0) & (input_grid[..., 2] == 0)
    valid = (
        fluid[:, 1:-1, 1:-1]
        & fluid[:, 1:-1, :-2]
        & fluid[:, 1:-1, 2:]
        & fluid[:, :-2, 1:-1]
        & fluid[:, 2:, 1:-1]
    )
    dx = (displacement[:, 1:-1, 2:] - displacement[:, 1:-1, :-2]) / (2 * spacing[0])
    dy = (displacement[:, 2:, 1:-1] - displacement[:, :-2, 1:-1]) / (2 * spacing[1])
    jacobian = (1 + dx[..., 0]) * (1 + dy[..., 1]) - dx[..., 1] * dy[..., 0]
    penalty = ((jacobian - 1).abs() - epsilon).clamp_min(0).square()
    total = torch.where(valid, penalty, 0.0).sum(dim=(1, 2))
    return (total / valid.sum(dim=(1, 2)).clamp_min(1)).sum()


def particle_position_mse_loss(
    model, states, targets, types, config, mean, std, grids, *,
    normalizer=None, logical_batch_size=None,
):
    m = config["steps_per_call"]
    k = config["autoregressive_steps"]
    lambda_disp = config.get("lambda_disp", 0.0)
    lambda_area = config.get("lambda_area", 0.0)

    low = states.new_tensor(Low_Coords)
    high = states.new_tensor(High_Coords)
    size = torch.stack([
        find_size(low[i], high[i], n)
        for i, n in enumerate(config["grid_size"])
    ])
    with torch.device(states.device):
        coords = get_voxel_centers(size, low, high)

    mean = mean.to(grids).reshape(1, 1, 1, -1)
    std = std.to(grids).reshape(1, 1, 1, -1)
    displacement_mean = mean[..., :DIM].unsqueeze(-2)
    displacement_std = std[..., :DIM].unsqueeze(-2)

    water = types[:, None, :, None] > 0
    if normalizer is None:
        normalizer = torch.count_nonzero(types) * m * DIM
    if lambda_disp:
        # 两条序列共用输入位置，首个位置误差为零。
        previous_error = torch.zeros_like(states[:, None, :, :DIM])
    if lambda_area:
        spacing = (high - low) / grids.new_tensor((grids.shape[2], grids.shape[1]))
        area_epsilon = config.get("area_epsilon", DEFAULT_AREA_EPSILON)
        area_normalizer = (len(states) if logical_batch_size is None else logical_batch_size) * k
    loss = 0.0

    for i in range(0, m * k, m):
        grid_pred = model((grids - mean) / std)
        displacements = grid_pred * displacement_std + displacement_mean
        if lambda_area:
            area = area_preservation_loss(displacements[..., 0, :], grids, spacing, area_epsilon)
            loss = loss + lambda_area * area / area_normalizer
        prediction, grids = advance_bundle(
            displacements, states, types, coords, low, high, size,
        )

        error = targets[:, i:i + m, ..., :DIM] - prediction[..., :DIM]
        loss = loss + torch.where(water, error.square(), 0.0).sum() * 64**2 / normalizer
        if lambda_disp:
            # 位置误差的帧差就是位移误差，跨组时接上前一组的末帧。
            displacement_error = torch.diff(error, dim=1, prepend=previous_error)
            disp = torch.where(water, displacement_error.square(), 0.0).sum()
            loss = loss + lambda_disp * disp * 64**2 / normalizer
            previous_error = error[:, -1:]
        states = prediction[:, -1]

    return loss


def backward_training_batch(model, states, targets, types, config, mean, std, grids):
    micro_batch_size = config.get("micro_batch_size")
    if micro_batch_size is None or len(states) <= micro_batch_size:
        loss = particle_position_mse_loss(
            model, states, targets, types, config, mean, std, grids,
        )
        loss.backward()
        return loss.detach()

    # Every group uses the logical batch's total water count, including the last batch.
    normalizer = torch.count_nonzero(types) * config["steps_per_call"] * DIM
    batch = (states, targets, types, grids)
    losses = []
    for s, t, kind, g in zip(*(x.split(micro_batch_size) for x in batch), strict=True):
        loss = particle_position_mse_loss(
            model, s, t, kind, config, mean, std, g,
            normalizer=normalizer, logical_batch_size=len(states),
        )
        loss.backward()
        losses.append(loss.detach())
    return torch.stack(losses).sum()


@torch.no_grad()
def validate(model, paths, config, mean, std, device, max_steps):
    model.eval()

    m = config["steps_per_call"]
    grid_size = tuple(config["grid_size"])
    frames = slice(0, max_steps + 2) if max_steps else slice(None)

    scenes = [load_scene(path, frames=frames) for path in paths]
    trajectories = [scene["sim"] for scene in scenes]
    types = [scene["types"] for scene in scenes]
    steps = [len(sim) - 1 for sim in trajectories]

    if min(steps) < 1:
        raise ValueError("验证轨迹至少需要三个原始帧。")

    # 先逐条生成首帧网格，再填充粒子张量。
    grids = torch.stack([
        build_scene_grids(sim[:1], kind, grid_size, device)[0]
        for sim, kind in zip(trajectories, types)
    ]).to(device)

    states = pad_sequence(
        [sim[0] for sim in trajectories],
        batch_first=True,
    ).to(device)

    padded_types = pad_sequence(types, batch_first=True).to(device)

    _, prediction, _ = rollout(
        model,
        states,
        padded_types,
        num_calls=(max(steps) + m - 1) // m,
        grid_size=grid_size,
        gmean=mean,
        gstd=std,
        initial_grid=grids,
    )

    errors = []
    for index, (sim, kind, count) in enumerate(zip(trajectories, types, steps)):
        water = kind.to(device) == 1

        # 先去掉填充粒子，再选水粒子。第一帧预测对应 sim[1]。
        pred = prediction[index, :count, :len(kind), :DIM][:, water]
        truth = sim[1:count + 1, :, :DIM].to(device)[:, water]

        errors.append((pred - truth).square().mean())

    return torch.stack(errors).mean().item()


def main():
    torch.set_float32_matmul_precision("high")
    parser = argparse.ArgumentParser(description="Train NeuralMPM on WaterRamps")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--valid", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/waterramps"))

    parser.add_argument("--epochs", type=int, default=1, help="本次训练结束时的总轮次")
    parser.add_argument("--schedule-epochs", type=int, help="学习率调度的总轮次，续训时默认继承")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--steps-per-call", type=int, default=1)
    parser.add_argument("--autoregressive-steps", type=int, default=1)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--depth", type=int, default=2)

    parser.add_argument("--passes-over-buffer", type=int, default=1)
    parser.add_argument("--sims-in-memory", type=int, default=1)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--use-schedulers", action="store_true")
    parser.add_argument("--lambda-disp", type=float, default=0.0, help="水粒子位移 MSE 权重")
    parser.add_argument("--lambda-area", type=float, default=0.0, help="局部面积软约束权重")
    parser.add_argument(
        "--area-epsilon", type=float, default=DEFAULT_AREA_EPSILON,
        help="局部面积比相对 1 的容许偏差",
    )
    parser.add_argument("--val-steps", type=int, default=100)
    parser.add_argument("--micro-batch-size", type=int)
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--save-training-state", action="store_true")
    checkpoint_mode = parser.add_mutually_exclusive_group()
    checkpoint_mode.add_argument("--resume", action="store_true")
    checkpoint_mode.add_argument("--init-from", type=Path, help="用检查点模型权重初始化新实验")

    args = parser.parse_args()

    if min(
        args.epochs,
        args.batch_size,
        args.grid_size,
        args.steps_per_call,
        args.autoregressive_steps,
        args.width,
        args.depth,
        args.passes_over_buffer,
        args.sims_in_memory,
    ) < 1 or args.lr <= 0 or args.val_steps < 0:
        parser.error("训练参数必须为正数，val-steps 可以为 0。")

    if args.grid_size % (2 ** args.depth):
        parser.error("grid-size 必须能被 2**depth 整除。")

    if args.micro_batch_size is not None and not 1 <= args.micro_batch_size <= args.batch_size:
        parser.error("micro-batch-size 必须在 1 和 batch-size 之间。")
    if args.log_every < 0:
        parser.error("log-every 必须大于等于 0。")

    if any(
        not math.isfinite(value) or value < 0
        for value in (args.lambda_disp, args.lambda_area, args.area_epsilon)
    ):
        parser.error("lambda-disp、lambda-area 和 area-epsilon 必须是有限的非负数。")
    if args.lambda_area and args.grid_size < 3:
        parser.error("局部面积约束的差分网格至少需要 3×3。")

    training_state_path = args.output / "training_state.pt"
    best_checkpoint_path = args.output / "best.ckpt"
    state = None
    if args.resume:
        if not training_state_path.is_file():
            parser.error(f"找不到续训检查点：{training_state_path}")
        state = torch.load(training_state_path, map_location="cpu", weights_only=True)
    if args.init_from is not None:
        if not args.init_from.is_file():
            parser.error(f"找不到初始化检查点：{args.init_from}")
        if args.init_from.resolve() in {training_state_path.resolve(), best_checkpoint_path.resolve()}:
            parser.error("使用 --init-from 时请为新实验指定独立的 --output 目录。")

    if args.schedule_epochs is None:
        args.schedule_epochs = args.epochs
        if state is not None:
            saved = state["config"]
            args.schedule_epochs = saved.get("schedule_epochs", saved["epochs"])
    if args.schedule_epochs < args.epochs:
        parser.error("schedule-epochs 必须大于等于 epochs。")

    train_paths = scene_paths(args.train)
    if len(train_paths) < args.sims_in_memory:
        parser.error("训练轨迹数必须至少等于 --sims-in-memory。")

    valid_paths = scene_paths(args.valid)[:2]
    if {p.resolve() for p in train_paths} & {p.resolve() for p in valid_paths}:
        parser.error("训练和验证请选择独立轨迹。")

    config = {
        "grid_size": [args.grid_size, args.grid_size],
        "steps_per_call": args.steps_per_call,
        "autoregressive_steps": args.autoregressive_steps,
        "width": args.width,
        "depth": args.depth,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "schedule_epochs": args.schedule_epochs,
        "lambda_disp": args.lambda_disp,
        "lambda_area": args.lambda_area,
        "area_epsilon": args.area_epsilon,
        "sims_in_memory": args.sims_in_memory,
        "passes_over_buffer": args.passes_over_buffer,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "use_schedulers": args.use_schedulers,
        "val_steps": args.val_steps,
    }
    if args.micro_batch_size is not None:
        config["micro_batch_size"] = args.micro_batch_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    model = create_mode(
        step_per_call=args.steps_per_call,
        width=args.width,
        depth=args.depth,
    ).to(device)

    if args.init_from is not None:
        initial = torch.load(args.init_from, map_location="cpu", weights_only=True)
        model.load_state_dict(initial.get("model", initial))
        print(f"initialized model from {args.init_from}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    low = torch.tensor(Low_Coords, device=device)
    high = torch.tensor(High_Coords, device=device)
    grid_size = tuple(config["grid_size"])

    best_val = float("inf")
    total_step = 0
    cursor = 0
    start_epoch = 0
    warmup = cosine = None
    data_paths = [str(args.train.resolve()), str(args.valid.resolve())]
    if state is not None:
        ignored = {"micro_batch_size", "epochs"}
        run_config = {k: v for k, v in config.items() if k not in ignored}
        saved = state["config"]
        saved_config = {
            "lambda_disp": 0.0,
            "lambda_area": 0.0,
            "area_epsilon": DEFAULT_AREA_EPSILON,
            "schedule_epochs": saved["epochs"],
        }
        saved_config.update({k: v for k, v in saved.items() if k not in ignored})
        if saved_config != run_config or state["data_paths"] != data_paths:
            parser.error("续训须沿用原训练参数、损失系数和调度预算；新实验可使用 --init-from。")
        model.load_state_dict(state["model"])
        if not args.use_schedulers:
            optimizer.load_state_dict(state["optimizer"])
        start_epoch = state["next_epoch"]
        cursor = state["cursor"]
        total_step = state["total_step"]
        best_val = state["best_val"]
        torch.set_rng_state(state["rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device=device)
        print(f"resumed after epoch={start_epoch} step={total_step}")

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    for epoch in range(start_epoch, args.epochs):
        model.train()

        # 缓冲区恰好到达末尾时，先读完这一组再回绕。
        n = args.sims_in_memory
        if cursor + n > len(train_paths):
            cursor = 0

        paths = train_paths[cursor:cursor + n]
        cursor += n

        loader, grids_by_scene = load_training_buffer(
            paths,
            args.batch_size,
            args.steps_per_call,
            args.autoregressive_steps,
            lambda sim, types: build_scene_grids(sim, types, grid_size, device),
        )

        mean, std = grid_statistics(grids_by_scene, device)

        print(
            f"buffer={len(paths)} windows={len(loader.dataset)} "
            f"batches={len(loader)}"
        )

        if args.use_schedulers and epoch == start_epoch:
            total_updates = args.schedule_epochs * args.passes_over_buffer * len(loader)

            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.01,
                end_factor=1.0,
                total_iters=100,
            )

            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, total_updates - 1000),
                eta_min=args.min_lr,
            )
            if state is not None:
                optimizer.load_state_dict(state["optimizer"])
                warmup.load_state_dict(state["warmup"])
                cosine.load_state_dict(state["cosine"])
        state = None

        for _ in range(args.passes_over_buffer):
            for grids, states, targets, types in loader:
                grids = grids.to(device)
                states = states.to(device)
                targets = targets.to(device)
                types = types.to(device)

                states[..., :DIM].clamp_(min=low, max=high)

                optimizer.zero_grad()

                loss = backward_training_batch(
                    model, states, targets, types, config, mean, std, grids,
                )

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                if args.use_schedulers:
                    if total_step >= 1000:
                        cosine.step()
                    elif total_step < 100:
                        warmup.step()

                total_step += 1
                if args.log_every and (total_step == 1 or total_step % args.log_every == 0):
                    lr = optimizer.param_groups[0]["lr"]
                    print(f"epoch={epoch + 1} update={total_step} loss={loss.item():.6g} lr={lr:.6g}")

        print(f"epoch={epoch + 1} step={total_step} loss={loss.item():.6g}")

        # 保留第 1、6、11…轮的验证频率，并在本次训练结束时验证。
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            val = validate(
                model, valid_paths, config, mean, std, device, args.val_steps,
            )
            print(f"val_mse={val:.6g}")

            if val <= best_val:
                best_val = val
                weights = model.state_dict()
                # 用 state_dict 自带的元数据记录配置，保持旧评估器的权重加载接口。
                weights._metadata[""]["training_config"] = config
                torch.save(weights, best_checkpoint_path)

                (args.output / "best.json").write_text(
                    json.dumps({
                        "total_step": total_step,
                        "total_error": val,
                        "gmean": mean.cpu().tolist(),
                        "gstd": std.cpu().tolist(),
                    }, indent=2),
                    encoding="utf-8",
                )

        if args.save_training_state or args.resume:
            pending = training_state_path.with_suffix(".tmp")
            torch.save({
                "config": config,
                "data_paths": data_paths,
                "next_epoch": epoch + 1,
                "cursor": cursor,
                "total_step": total_step,
                "best_val": best_val,
                "gmean": mean.detach().cpu(),
                "gstd": std.detach().cpu(),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "warmup": None if warmup is None else warmup.state_dict(),
                "cosine": None if cosine is None else cosine.state_dict(),
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            }, pending)
            pending.replace(training_state_path)

    if args.save_training_state or args.resume:
        print(f"training_complete epochs={args.epochs} updates={total_step}")


if __name__ == "__main__":
    main()
