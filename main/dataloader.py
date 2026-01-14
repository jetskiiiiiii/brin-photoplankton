from torch.utils.data import DataLoader
from dataset import PlanktonDataset
from transformation import train_transformation, eval_transformation

# Directories
# TODO: Finalize directories
image_train_path = "./dataset/
mask_train_path = "./dataset/

image_val_path = "./dataset/
mask_val_path = "./dataset/

image_test_path = "./dataset/
mask_test_path = "./dataset/

# datasets
train_data = PlanktonDataset(
    image_train_path,
    mask_train_path,
    transformation=train_transformation
)

val_data = PlanktonDataset(
    image_val_path,
    mask_val_path,
    transformation=eval_transformation
)

test_data = PlanktonDataset(
    image_test_path,
    mask_test_path,
    transformation=eval_transformation
)

# hyperparameters
batch_size = 8

# dataloaders
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=0)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=0)

