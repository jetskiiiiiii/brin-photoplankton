import torch
import lightning as L
import segmentation_models_pytorch as smp

class PlanktonSegmentationModel(L.LightningModule):
    def __init__(self, decoder, encoder, encoder_weights, in_channels, classes, device):
        super().__init__()
        self.save_hyperparameters()
        self.decoder = decoder
        self.model = smp.create_model(
            decoder,
            encoder,
            encoder_weights,
            in_channels,
            classes
        )

        # Setting weights from pre-trained model as non-trainable
        # To store running statistics to implement custom norm in forward
        preprocessing_params = smp.encoders.get_preprocessing_params(encoder)
        self.register_buffer("running_std", torch.tensor(preprocessing_params["std"]).view(1, 3, 1, 1))
        self.register_buffer("running_maean", torch.tensor(preprocessing_params["mean"]).view(1, 3, 1, 1))

        self.loss = smp.losses.DiceLoss(mode="binary", from_logits=True)
        self.threshold = 0.5    # Threshold for IoU score

        # For storing loss, accuracy metrics
        self.train_step_outputs = []
        self.val_step_outputs = []

        self.dev = device
        self.model.float()

    def forward(self, image):
        image = (image - self.running_mean) / self.running_std
        output = self.model(image)
        return output

    def handle_batch(self, batch):
        image, mask, _ = batch

        # Ensure mask is made up of only 0 or 1
        assert torch.all((mask == 0) | (mask == 1))

        logits_mask = self.forward(image)
