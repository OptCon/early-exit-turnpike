import sys
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils import data
import lightning.pytorch as pl
import os

env_data_dir = os.environ.get("RESNET_TURNPIKE_DATA_DIR")
if env_data_dir:
    DATA_DIR = env_data_dir
else:
    DATA_DIR = "./data"

# use no parellel workers in debug
def in_debug_mode():
    gettrace = getattr(sys, 'gettrace', None)
    debug1 = gettrace() is not None
    debug2 = "debugpy" in sys.modules
    return debug1 or debug2

def get_mnist_dataloaders(batch_size=128, train_on_subset=False, persistent_workers=False):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))  # Normalize the images between [-1, 1]
    ])

    # get the correct location
    mnist_location = os.path.join(DATA_DIR, "MNIST")

    trainset = torchvision.datasets.MNIST(root=mnist_location, train=True, download=True, transform=transform)
    generator = torch.Generator().manual_seed(42)
    trainset, val_dataset = data.random_split(trainset, [50000, 10000], generator=generator)
    testset = torchvision.datasets.MNIST(root=mnist_location, train=False, download=True, transform=transform)

    if train_on_subset:
        subset_multipler = 1 if isinstance(train_on_subset, bool) else train_on_subset
        subset_indices_train = torch.randperm(len(trainset))[:subset_multipler*batch_size].tolist()
        subset_indices_val = torch.randperm(len(val_dataset))[:subset_multipler*batch_size].tolist()
        trainset = data.Subset(trainset, subset_indices_train)
        val_dataset = data.Subset(val_dataset, subset_indices_val)

    if in_debug_mode():
        persistent_workers = False

    train_dataloader = data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=8 if not in_debug_mode() else 0, persistent_workers=persistent_workers)
    val_dataloader = data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2 if not in_debug_mode() else 0, persistent_workers=persistent_workers)
    test_dataloader = data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2 if not in_debug_mode() else 0, persistent_workers=persistent_workers)

    return train_dataloader, val_dataloader, test_dataloader

def get_cifar10_dataloaders(batch_size=128, train_on_subset=False, no_validation=True, persistent_workers=True, extended_augmentation=False, use_float64=False):
    CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
    CIFAR10_STD = (0.2023, 0.1994, 0.2010)

    normalize = transforms.Normalize(
        mean=CIFAR10_MEAN,
        std=CIFAR10_STD,
    )

    if extended_augmentation:
        transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(),
            normalize,
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.2), ratio=(0.3, 3.3))
        ])
    else:
        transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize
        ])

    transform_val = transforms.Compose([
        transforms.ToTensor(),
        normalize
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        normalize
    ])

    if use_float64:
        class FeatureToDtype:
            def __init__(self, dtype):
                self.dtype = dtype
                self.convert = transforms.ConvertImageDtype(dtype)

            def __call__(self, sample):
                print(sample)
                feature, label = sample
                return self.convert(feature), label
        to_float64_feature = transforms.ConvertImageDtype(torch.float64)
        transform = transforms.Compose([transform, to_float64_feature])
        transform_val = transforms.Compose([transform_val, to_float64_feature])
        transform_test = transforms.Compose([transform_test, to_float64_feature])


    cifar10_location = os.path.join(DATA_DIR, "cifar10")

    trainset = torchvision.datasets.CIFAR10(root=cifar10_location, train=True, download=True, transform=transform)
    
    if no_validation:
        val_dataset = torchvision.datasets.CIFAR10(root=cifar10_location, train=False, download=True, transform=transform_val)
        testset = torchvision.datasets.CIFAR10(root=cifar10_location, train=False, download=True, transform=transform_test)
    else:
        generator1 = torch.Generator().manual_seed(42)
        trainset, val_dataset = data.random_split(trainset, [45000, 5000], generator=generator1)
        val_dataset.dataset.transform = transform_val
        testset = torchvision.datasets.CIFAR10(root=cifar10_location, train=False, download=True, transform=transform_test)
    if train_on_subset:
        subset_indices_train = torch.randperm(len(trainset))[:batch_size*2].tolist()
        subset_indices_val = torch.randperm(len(val_dataset))[:batch_size*2].tolist()
        trainset = data.Subset(trainset, subset_indices_train)
        val_dataset = data.Subset(val_dataset, subset_indices_val)

    if in_debug_mode():
        persistent_workers = False

    train_dataloader = data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=min(32, os.cpu_count() or 1) if not in_debug_mode() else 0, pin_memory=True, persistent_workers=persistent_workers,
                                       generator=torch.Generator().manual_seed(42))
    val_dataloader = data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=min(32, os.cpu_count() or 1) if not in_debug_mode() else 0, pin_memory=True, persistent_workers=persistent_workers)
    test_dataloader = data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=min(32, os.cpu_count() or 1) if not in_debug_mode() else 0, pin_memory=True, persistent_workers=persistent_workers)

    return train_dataloader, val_dataloader, test_dataloader

def get_cifar100_dataloaders(batch_size=128, train_on_subset=False, no_validation=True, persistent_workers=True):
    CIFAR100_MEAN = (0.507, 0.487, 0.441)
    CIFAR100_STD = (0.267, 0.256, 0.276)

    normalize = transforms.Normalize(
        mean=CIFAR100_MEAN,
        std=CIFAR100_STD,
    )

    transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize
    ])

    transform_val = transforms.Compose([
        transforms.ToTensor(),
        normalize
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        normalize
    ])

    cifar100_location = os.path.join(DATA_DIR, "cifar100")

    trainset = torchvision.datasets.CIFAR100(root=cifar100_location, train=True, download=True, transform=transform)

    if no_validation:
        val_dataset = torchvision.datasets.CIFAR100(root=cifar100_location, train=False, download=True, transform=transform_val)
        testset = torchvision.datasets.CIFAR100(root=cifar100_location, train=False, download=True, transform=transform_test)
    else:
        generator1 = torch.Generator().manual_seed(42)
        trainset, val_dataset = data.random_split(trainset, [45000, 5000], generator=generator1)
        val_dataset.dataset.transform = transform_val
        testset = torchvision.datasets.CIFAR100(root=cifar100_location, train=False, download=True, transform=transform_test)

    if train_on_subset:
        subset_indices_train = torch.randperm(len(trainset))[:batch_size*2].tolist()
        subset_indices_val = torch.randperm(len(val_dataset))[:batch_size*2].tolist()
        trainset = data.Subset(trainset, subset_indices_train)
        val_dataset = data.Subset(val_dataset, subset_indices_val)

    if in_debug_mode():
        persistent_workers = False

    train_dataloader = data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=8 if not in_debug_mode() else 0, pin_memory=True, persistent_workers=persistent_workers)
    val_dataloader = data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2 if not in_debug_mode() else 0, pin_memory=True, persistent_workers=persistent_workers)
    test_dataloader = data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2 if not in_debug_mode() else 0, pin_memory=True, persistent_workers=persistent_workers)

    return train_dataloader, val_dataloader, test_dataloader

def get_tiny_imagenet_dataloaders(batch_size=128, train_on_subset=False, persistent_workers=False, extended_augmentation=False):
    normalize = transforms.Normalize(mean=[0.4802,  0.4481,  0.3975], std=[0.2302, 0.2265, 0.2262])
    
    if extended_augmentation:
        transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(64, padding=8),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(),
            normalize,
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.2), ratio=(0.3, 3.3))
        ])
    else:
        transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(64, padding=8), 
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
            normalize,
        ])

    transform_val = transforms.Compose([
        transforms.ToTensor(),
        normalize
    ])

    # figure out the correct location
    tiny_imagenet_location = os.path.join(DATA_DIR, "tiny-imagenet")
        

    trainset = torchvision.datasets.ImageFolder(os.path.join(tiny_imagenet_location, "tiny-imagenet-200/train"), transform=transform)
    val_dataset = torchvision.datasets.ImageFolder(os.path.join(tiny_imagenet_location, "tiny-imagenet-200/val"), transform=transform_val)

    if train_on_subset:
        subset_indices_train = torch.randperm(len(trainset))[:batch_size*2].tolist()
        subset_indices_val = torch.randperm(len(val_dataset))[:batch_size*2].tolist()
        trainset = data.Subset(trainset, subset_indices_train)
        val_dataset = data.Subset(val_dataset, subset_indices_val)

    train_dataloader = data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=8, persistent_workers=persistent_workers)
    val_dataloader = data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, persistent_workers=persistent_workers)
    test_dataloader = None  # No separate test set for Tiny ImageNet

    return train_dataloader, val_dataloader, test_dataloader

class DataModule(pl.LightningDataModule):
    def __init__(self, dataset_name, dataset_options={}):
        super().__init__()
        if dataset_name == "mnist":
            self._train_dataloader, self._val_dataloader, self._test_dataloader = get_mnist_dataloaders(**dataset_options)
        elif dataset_name == "cifar10":
            self._train_dataloader, self._val_dataloader, self._test_dataloader = get_cifar10_dataloaders(**dataset_options)
        elif dataset_name == "cifar100":
            self._train_dataloader, self._val_dataloader, self._test_dataloader = get_cifar100_dataloaders(**dataset_options)
        elif dataset_name == "tinyimagenet":
            self._train_dataloader, self._val_dataloader, self._test_dataloader = get_tiny_imagenet_dataloaders(**dataset_options)
        else:
            raise ValueError("Unknown dataset")
        
        print(f"Training on {dataset_name}, size of training dataset {len(self._train_dataloader.dataset)}, size of validation dataset {len(self._val_dataloader.dataset)}")
        
    def train_dataloader(self):
        return self._train_dataloader

    def val_dataloader(self):
        return self._val_dataloader

    def test_dataloader(self):
        return self._test_dataloader
        