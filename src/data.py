"""Read only the requested member pair of an official MedMNIST-224 archive."""
import os
from pathlib import Path
import shutil
import zipfile
import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset
from .experiment import CLASSES, COUNTS, atomic


def prepare_archive(dataset, directory):
    from medmnist import INFO
    from torchvision.datasets.utils import download_url
    spec = INFO[dataset]
    directory.mkdir(parents=True, exist_ok=True)
    filename = dataset + '_224.npz'
    download_url(spec['url_224'], str(directory), filename=filename, md5=spec['MD5_224'])
    return directory / filename


class Split(Dataset):
    """Memory-map extracted members. A worker never loads a full image split."""
    def __init__(self, archive, dataset, split):
        expected = COUNTS[dataset][('train', 'val', 'test').index(split)]
        with zipfile.ZipFile(archive) as z:
            def array(kind):
                info = z.getinfo(f'{split}_{kind}.npy')
                dest = archive.parent / archive.stem / f'{split}_{kind}_{info.CRC:08x}.npy'
                if not dest.exists() or dest.stat().st_size != info.file_size:
                    with atomic(dest) as tmp, z.open(info) as src, tmp.open('wb') as out:
                        shutil.copyfileobj(src, out, 8 << 20)
                return np.load(dest, mmap_mode='r', allow_pickle=False)

            self.images = array('images')
            self.labels = torch.from_numpy(array('labels').reshape(-1).astype(np.int64))
        if (self.images.shape not in ((expected, 224, 224), (expected, 224, 224, 3))
                or self.images.dtype != np.uint8 or len(self.labels) != expected
                or self.labels.min() < 0 or self.labels.max() >= CLASSES[dataset]):
            raise ValueError(f'Invalid official split {dataset}/{split}')

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        image = torch.from_numpy(self.images[i].copy())
        image = image.unsqueeze(0).expand(3, -1, -1) if image.ndim == 2 else image.permute(2, 0, 1)
        return image, self.labels[i]


def source(dataset, smoke, seed):
    if smoke:
        def synthetic(split):
            generator = torch.Generator().manual_seed(seed + ('train', 'val', 'test').index(split))
            count = 8 if split == 'train' else CLASSES[dataset]
            data = TensorDataset(torch.randint(256, (count, 3, 224, 224),
                                               dtype=torch.uint8, generator=generator),
                                 torch.arange(count) % CLASSES[dataset])
            data.labels = data.tensors[1]
            return data
        return synthetic
    directory = Path(os.environ.get('DATA_DIR', Path.home() / 'data' / 'medmnist'))
    archive = prepare_archive(dataset, directory)
    return lambda split: Split(archive, dataset, split)
