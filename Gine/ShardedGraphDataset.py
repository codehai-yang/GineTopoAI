import random
import torch
from torch.utils.data import Dataset

class ShardedGraphDataset(Dataset):
    """
    支持从多个分片 .pt 文件流式读取图样本的数据集。
    通过在每个 epoch 开始时调用 reorder_by_shard() 重排索引，
    使得训练时按分片连续访问，将每个 epoch 的分片加载次数降至最低。
    """
    def __init__(self, shard_paths, indices=None, seed=42):
        """
        参数:
            shard_paths: 分片文件路径列表（如 ["data/processed_data_1.pt", ...]）
            indices: 要包含的样本全局索引列表。若为None，则包含所有样本。
            seed: 随机种子，用于内部打乱。
        """
        self.shard_paths = shard_paths
        self.seed = seed
        self.rng = random.Random(seed)

        # 获取每个分片的样本数（加载整个文件以获取长度，仅发生一次）
        self.shard_sizes = []
        self.cumulative_sizes = [0]
        for path in shard_paths:
            data = torch.load(path, weights_only=False)
            size = len(data)
            self.shard_sizes.append(size)
            self.cumulative_sizes.append(self.cumulative_sizes[-1] + size)

        total = self.cumulative_sizes[-1]
        if indices is None:
            indices = list(range(total))
        self.indices = indices          # 全局索引列表（决定数据集的顺序）
        self.length = len(indices)

        # 缓存当前分片数据
        self.current_shard_idx = -1
        self.current_shard_data = None

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        """根据局部索引 idx 返回对应的 Data 对象。"""
        global_idx = self.indices[idx]                # 转换为全局索引
        shard_idx = self._find_shard(global_idx)      # 定位分片
        local_idx = global_idx - self.cumulative_sizes[shard_idx]

        if shard_idx != self.current_shard_idx:
            # 加载新分片，替换缓存
            self.current_shard_data = torch.load(self.shard_paths[shard_idx], weights_only=False)
            self.current_shard_idx = shard_idx

        return self.current_shard_data[local_idx]

    def _find_shard(self, global_idx):
        """二分查找全局索引所在的分片索引。"""
        lo, hi = 0, len(self.shard_sizes)
        while lo < hi:
            mid = (lo + hi) // 2
            if global_idx < self.cumulative_sizes[mid]:
                hi = mid
            else:
                lo = mid + 1
        return lo - 1

    def reorder_by_shard(self):
        """
        将内部索引重排为分片顺序（分片间随机，分片内随机）。
        每个 epoch 开始前调用一次，确保训练时连续访问同一分片。
        """
        # 按分片分组
        shard_to_indices = {}
        for global_idx in self.indices:
            shard_idx = self._find_shard(global_idx)
            shard_to_indices.setdefault(shard_idx, []).append(global_idx)

        # 打乱分片顺序
        shards = list(shard_to_indices.keys())
        self.rng.shuffle(shards)

        # 在每个分片内打乱索引
        new_indices = []
        for s in shards:
            self.rng.shuffle(shard_to_indices[s])
            new_indices.extend(shard_to_indices[s])

        self.indices = new_indices