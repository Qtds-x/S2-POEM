from pathlib import Path

import torch
import tqdm

from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.model_factory import build_model
from utils.eval import evalute


def main():
    if not cfg.model_path:
        raise SystemExit("Provide a checkpoint for this model with --model-path.")
    if not Path(cfg.model_path).is_file():
        raise SystemExit(f"Checkpoint not found: {cfg.model_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by spconv and the voxelization extension")

    device = torch.device("cuda:0")
    model = build_model(cfg).to(device).eval()
    state_dict = torch.load(cfg.model_path, map_location=device)
    model.load_state_dict(state_dict)
    print(f"Loaded checkpoint: {cfg.model_path}")

    dataset = EvUAV(cfg, mode="test")
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        num_workers=0,
        collate_fn=dataset.custom_collate,
    )
    evaluator = evalute(cfg)

    for sample, events in enumerate(tqdm.tqdm(loader, desc="Testing")):
        with torch.inference_mode():
            labels = events["seg_label"].float()
            point_to_voxel = events["p2v_map"].long().cuda()
            locations = events["locs"].float()
            predictions, _ = model(events["voxel_ev"])
            predictions = predictions[point_to_voxel].reshape(-1).cpu()

            evaluator.matches[str(sample)] = {
                "seg_pred": predictions,
                "seg_gt": labels,
            }
            if cfg.roc:
                for batch_id in locations[:, 0].unique():
                    in_sequence = locations[:, 0] == batch_id
                    evaluator.roc_update(
                        locations[in_sequence, 3],
                        predictions[in_sequence],
                        events["idx_label"][in_sequence.numpy()],
                        labels[in_sequence],
                        locations[in_sequence],
                        thresh=cfg.confidence_thresh,
                    )

    iou = evaluator.evaluate_semantic_segmantation_miou(cfg.segmentation_thresh)
    accuracy = evaluator.evaluate_semantic_segmantation_accuracy(
        cfg.segmentation_thresh
    )
    print(f"IoU: {float(iou):.6f}")
    print(f"Positive-event accuracy: {float(accuracy):.6f}")
    if cfg.roc:
        detection_probability, false_alarm_rate = evaluator.cal_roc()
        print(f"Detection probability: {detection_probability:.6f}")
        print(f"False-alarm rate: {false_alarm_rate:.8e}")


if __name__ == "__main__":
    main()
