import lightning as L
from model import PlanktonSegmentationModel
from torchinfo import summary
from dataloader import train_loader, val_loader
from lightning.pytorch.loggers import CSVLogger

def segmentation_trainer():
    # Training hyperparameters and settings
    MAX_EPOCHS = 10

    encoder = "resnet18" # Using encoder with smallest params
    encoder_weights = "imagenet"
    in_channels = 3
    classes = 1
    device = "mps"

    # input_size = (batch_size, 3, 512, 341)

    # Architectures
    model_unet = PlanktonSegmentationModel("Unet", encoder, encoder_weights, in_channels, classes, device)
    model_deeplabv3 = PlanktonSegmentationModel("deeplabv3", encoder, encoder_weights, in_channels, classes, device)
    model_fpn = PlanktonSegmentationModel("fpn", encoder, encoder_weights, in_channels, classes, device)

    logger = CSVLogger("logs", name="training_log")

    trainer = L.Trainer(max_epochs=MAX_EPOCHS, accelerator=device, devices=1, logger=logger) # Running on Apple Silicon
    trainer.fit(model_fpn, train_dataloaders=train_loader, val_dataloaders=val_loader)

    #summary(model_unet, input_size=(8, 3, 640, 640))
    #summary(model_deeplabv3, input_size=(8, 3, 640, 640))
    #summary(model_fpn, input_size=(8, 3, 640, 640))

if __name__ == "__main__":
    segmentation_trainer()
