import os
import random

import numpy as np
import torch
import torch.optim as optim
import tqdm

from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.model_factory import build_model
from utils.eval import evalute
from utils.stcloss import STCLoss


def set_reproducible_seed(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(dataset, shuffle):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=dataset.custom_collate,
    )


def validate(model, loader, criterion):
    evaluator = evalute(cfg)
    total_loss = 0.0
    total_events = 0
    model.eval()
    with torch.inference_mode():
        for sample, events in enumerate(loader):
            labels = events["seg_label"].float().cuda()
            point_to_voxel = events["p2v_map"].long().cuda()
            predictions, voxels = model(events["voxel_ev"])
            loss = criterion(voxels, point_to_voxel, predictions, labels)
            total_loss += float(loss) * labels.numel()
            total_events += labels.numel()
            evaluator.matches[str(sample)] = {
                "seg_pred": predictions[point_to_voxel].reshape(-1).cpu(),
                "seg_gt": labels.cpu(),
            }
    iou = evaluator.evaluate_semantic_segmantation_miou(cfg.segmentation_thresh)
    return total_loss / total_events, float(iou)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by spconv and the voxelization extension")

    seed = int(getattr(cfg, "seed", 37))
    set_reproducible_seed(seed)
    model = build_model(cfg).cuda().train()
    train_loader = make_loader(EvUAV(cfg, mode="train"), shuffle=True)
    val_loader = make_loader(EvUAV(cfg, mode="val"), shuffle=False)
    criterion = STCLoss(k=cfg.k, t=cfg.t, cfg=cfg).cuda()
    optimizer = optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=cfg.lr,
    )
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=cfg.lr_step_size,
        gamma=cfg.lr_gamma,
    )

    os.makedirs(cfg.model_save_root, exist_ok=True)
    best_train_loss = float("inf")
    best_val_loss = float("inf")
    best_iou = float("-inf")

    for epoch in range(cfg.epochs):
        model.train()
        total_loss = 0.0
        total_events = 0
        progress = tqdm.tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.epochs}")
        for events in progress:
            labels = events["seg_label"].float().cuda()
            point_to_voxel = events["p2v_map"].long().cuda()
            predictions, voxels = model(events["voxel_ev"])
            loss = criterion(voxels, point_to_voxel, predictions, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_value = float(loss.detach())
            total_loss += loss_value * labels.numel()
            total_events += labels.numel()
            progress.set_postfix(loss=f"{loss_value:.6f}")

        train_loss = total_loss / total_events
        print(f"Training loss: {train_loss:.6f}")
        if train_loss < best_train_loss:
            best_train_loss = train_loss
            torch.save(
                model.state_dict(),
                os.path.join(cfg.model_save_root, f"best_train_loss_seed{seed}.pt"),
            )
        scheduler.step()

        if epoch >= cfg.val_start_epoch:
            val_loss, iou = validate(model, val_loader, criterion)
            print(f"Validation loss: {val_loss:.6f} | Validation IoU: {iou:.6f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    model.state_dict(),
                    os.path.join(cfg.model_save_root, f"best_val_loss_seed{seed}.pt"),
                )
            if iou > best_iou:
                best_iou = iou
                torch.save(
                    model.state_dict(),
                    os.path.join(cfg.model_save_root, f"best_iou_seed{seed}.pt"),
                )

    print(f"Best training loss: {best_train_loss:.6f}")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Best validation IoU: {best_iou:.6f}")
    print(f"Checkpoints: {cfg.model_save_root}")


if __name__ == "__main__":
    main()
