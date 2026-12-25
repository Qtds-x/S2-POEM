import os
import zipfile
from numpy.lib import format as npy_format
import torch
import numpy as np
# from dataset.basedataset import BaseDataLoader
from dataset.basedataset import BaseDataLoader

class EvUAV(BaseDataLoader):
    def __init__(self, configs, mode='train'):
        super().__init__(configs)

        self.mode = mode
        split = getattr(configs, '{}_split'.format(mode), mode)
        split_root = os.path.join(self.root, split)
        if not os.path.isdir(split_root):
            raise FileNotFoundError(
                "Dataset split '{}' was not found under {}".format(split, self.root)
            )
        self.root = split_root
        self.file_list = sorted(
            name for name in os.listdir(self.root) if name.lower().endswith('.npz')
        )
        val_fraction = float(getattr(configs, 'validation_fraction', 0.0))
        same_train_val_split = (
            getattr(configs, 'train_split', 'train') ==
            getattr(configs, 'val_split', 'val')
        )
        if val_fraction > 0 and mode in ('train', 'val') and same_train_val_split:
            delimiter = getattr(configs, 'validation_group_delimiter', '_seg')
            group_for = lambda name: name.split(delimiter, 1)[0]
            groups = sorted({group_for(name) for name in self.file_list})
            if len(groups) < 2:
                raise ValueError('Grouped validation split requires at least two groups')
            rng = np.random.RandomState(getattr(configs, 'split_seed', 37))
            shuffled_groups = list(rng.permutation(groups))
            num_val_groups = max(1, min(len(groups) - 1, int(round(len(groups) * val_fraction))))
            val_groups = set(shuffled_groups[:num_val_groups])
            if mode == 'val':
                self.file_list = [name for name in self.file_list if group_for(name) in val_groups]
            else:
                self.file_list = [name for name in self.file_list if group_for(name) not in val_groups]
        if not self.file_list:
            raise RuntimeError('No .npz samples found in {}'.format(self.root))

        self.window_events = int(getattr(configs, 'window_events', 0) or 0)
        self.window_stride = int(
            getattr(configs, 'window_stride', self.window_events) or self.window_events
        )
        self.rebase_window_time = bool(getattr(configs, 'rebase_window_time', False))
        if self.window_events and self.window_stride <= 0:
            raise ValueError('window_stride must be positive when window_events is enabled')

        self.samples = []
        for file_name in self.file_list:
            if self.window_events:
                num_events = self._npz_array_length(os.path.join(self.root, file_name))
                for start in range(0, num_events, self.window_stride):
                    end = min(start + self.window_events, num_events)
                    self.samples.append((file_name, start, end))
            else:
                self.samples.append((file_name, None, None))

    @staticmethod
    def _npz_array_length(path, member='ev_loc.npy'):
        with zipfile.ZipFile(path) as archive, archive.open(member) as stream:
            version = npy_format.read_magic(stream)
            shape, _, _ = npy_format._read_array_header(stream, version)
        return int(shape[0])

    def __getitem__(self, idx):
        file_name, start, end = self.samples[idx]
        window = slice(start, end)
        with np.load(os.path.join(self.root, file_name)) as events:
            evs_norm = events['evs_norm'][window, 0:4].astype(np.float32, copy=False)
            ev_loc = events['ev_loc'][window].astype(np.int64, copy=False)
            seg_label = events['label'][window] if 'label' in events else events['evs_norm'][window, 4]
            sample_idx = events['idx'][window] if 'idx' in events else events['evs_norm'][window, 5]
        if self.rebase_window_time and ev_loc.shape[0] > 0:
            ev_loc = ev_loc.copy()
            evs_norm = evs_norm.copy()
            window_t = ev_loc[:, 2] - ev_loc[0, 2]
            ev_loc[:, 2] = window_t
            max_t = int(window_t.max())
            evs_norm[:, 2] = window_t.astype(np.float32) / max(max_t, 1)


        num_events = ev_loc.shape[0]
        max_events = (
            self.configs.max_events_num if self.mode == 'train'
            else getattr(self.configs, 'max_eval_events_num', None)
        )
        if max_events and num_events > max_events:
            if self.mode == 'train':
                dowmsample_idx = np.random.choice(num_events, max_events, replace=False)
            else:
                dowmsample_idx = np.linspace(0, num_events - 1, max_events, dtype=np.int64)
            ev_loc = ev_loc[dowmsample_idx]
            evs_norm = evs_norm[dowmsample_idx]
            seg_label = seg_label[dowmsample_idx]
            sample_idx = sample_idx[dowmsample_idx]

        out={}
        out['ev_loc']=ev_loc
        out['evs_norm']=evs_norm
        out['seg_label'] = np.asarray(seg_label, dtype=np.int64)
        out['idx'] = np.asarray(sample_idx, dtype=np.int64)
        out['file_name'] = file_name
        out['window_range'] = (start, end)

        return out


    def __len__(self):
        return len(self.samples)



