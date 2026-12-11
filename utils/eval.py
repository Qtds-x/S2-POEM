"""EV-UAV metrics following the upstream evaluator at commit 33e2aff."""

import torch
import cv2
import numpy as np


class evalute():
    def __init__(self, cfg):
        self.matches = {}
        if len(cfg.res) != 2:
            raise ValueError('cfg.res must be [width, height], got {}'.format(cfg.res))
        self.width = int(cfg.res[0])
        self.height = int(cfg.res[1])

        if cfg.roc:
            self.pd_detT = cfg.pd_detT
            self.correct_thresh = cfg.correct_thresh
            self.whole_ev_num = 0
            self.obj_num = 0
            self.frame_num = 0
            self.correct_num = 0
            self.false_num = 0

    def roc_update(self, ts, preds, idx, label, ev_locs, thresh=0.9):
        self.whole_ev_num += preds.shape[0]
        # Upstream counts complete intervals for Fa, and visits the last
        # interval as well when accumulating detections and false alarms.
        num_frames = int((ts.max() - ts.min()) / self.pd_detT)
        self.frame_num += num_frames
        for i in range(num_frames + 1):
            t_range = (ts > i * self.pd_detT) * (ts < (i + 1) * self.pd_detT)
            idx_frame, preds_frame, label_frame, ev_locs_frame = idx[t_range], preds[t_range], label[t_range], \
                ev_locs[:, 1:4][t_range]
            preds_frame_ori = preds_frame.clone()
            idx_list_frame = set(idx_frame)
            false_mask = np.zeros((self.height, self.width), dtype=np.uint8)
            preds_frame[preds_frame_ori >= thresh] = 1
            preds_frame[preds_frame_ori < thresh] = 0


            for idx_i in idx_list_frame:
                if idx_i != 0:
                    self.obj_num += 1
                    preds_frame_i = preds_frame[idx_frame == idx_i]
                    label_frame_i = label_frame[idx_frame == idx_i]
                    num_correct_frame = (preds_frame_i == label_frame_i).sum()
                    if num_correct_frame / label_frame_i.sum() >= self.correct_thresh:
                        self.correct_num += 1


            false_ev = ev_locs_frame[(label_frame == 0) * (preds_frame == 1)]
            if false_ev.shape[0] > 0:
                false_xy = false_ev[:, :2].long().cpu().numpy()
                xs = false_xy[:, 0]
                ys = false_xy[:, 1]
                valid = (
                    (xs >= 0) & (xs < self.width) &
                    (ys >= 0) & (ys < self.height)
                )
                np.add.at(false_mask, (ys[valid], xs[valid]), 1)
                num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(false_mask, connectivity=8,
                                                                                        ltype=cv2.CV_32S)
                self.false_num += (num_labels - 1)

    def cal_roc(self):
        pd = self.correct_num / self.obj_num if self.obj_num else 0.0
        frame_area = self.width * self.height
        fa = (
            self.false_num / (self.frame_num * frame_area)
            if self.frame_num and frame_area else 0.0
        )
        return pd, fa

    def evaluate_semantic_segmantation_miou(self, thresh=0.9):
        seg_gt_list = []
        seg_pred_list = []
        for k, v in self.matches.items():
            seg_gt_list.append(v['seg_gt'])
            seg_pred_list.append(v['seg_pred'])
        seg_gt_all = torch.cat(seg_gt_list, dim=0).cpu()
        seg_pred_all = torch.cat(seg_pred_list, dim=0).cpu()
        seg_pred_all[seg_pred_all >= thresh] = 1
        seg_pred_all[seg_pred_all < thresh] = 0
        assert seg_gt_all.shape == seg_pred_all.shape
        iou_list = []
        for _index in seg_gt_all.unique():
            if _index == 1:
                intersection = ((seg_gt_all == _index) & (seg_pred_all == _index)).sum()
                union = ((seg_gt_all == _index) | (seg_pred_all == _index)).sum()
                iou = intersection.float() / union
                iou_list.append(iou)
        iou_tensor = torch.tensor(iou_list)
        miou = iou_tensor.mean()
        return miou

    def evaluate_semantic_segmantation_accuracy(self, thresh=0.9):
        seg_gt_list = []
        seg_pred_list = []
        for k, v in self.matches.items():
            seg_gt_list.append(v['seg_gt'])
            seg_pred_list.append(v['seg_pred'])
        seg_gt_all = torch.cat(seg_gt_list, dim=0).cuda()
        seg_pred_all = torch.cat(seg_pred_list, dim=0).cuda()
        seg_pred_all[seg_pred_all >= thresh] = 1
        seg_pred_all[seg_pred_all < thresh] = 0
        assert seg_gt_all.shape == seg_pred_all.shape
        correct = (seg_gt_all[seg_gt_all == 1] == seg_pred_all[seg_gt_all == 1]).sum()
        whole = (seg_gt_all == 1).sum()
        seg_accuracy = correct.float() / whole.float()
        return seg_accuracy

