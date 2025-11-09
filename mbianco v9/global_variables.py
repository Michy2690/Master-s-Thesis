from torchvision import transforms
import torch
import random
from skimage.metrics import structural_similarity as ssim

BASE_PATH = '/work/tesi_mbianco'
CIFAR_PATH = BASE_PATH + '/DATASETS/CIFAR10/data'
MNIST_PATH = BASE_PATH + '/DATASETS/MNIST/data'
MVTEC_PATH = BASE_PATH + '/DATASETS/MVTEC'

transforms_train = transforms.Compose([
                                transforms.RandomApply(torch.nn.ModuleList([transforms.ColorJitter()]), p=0.4),
                                transforms.RandomHorizontalFlip(p=0.3),
                                transforms.RandomGrayscale(p=0.2),
                                transforms.RandomApply(torch.nn.ModuleList([transforms.GaussianBlur(kernel_size=9)]), p=0.3),
                                transforms.ToTensor(), 
                                transforms.Normalize([0.49139968, 0.48215841, 0.44653091], [0.24703223, 0.24348513, 0.26158784])])

transforms_test = transforms.Compose([
                                transforms.ToTensor(), 
                                transforms.Normalize([0.49139968, 0.48215841, 0.44653091], [0.24703223, 0.24348513, 0.26158784])])

transforms_diffusion = transforms.Compose([
                                transforms.ToTensor(),
                                transforms.Normalize(0.5, 0.5)])

transforms_mvtec_train = transforms.Compose([
                                #transforms.RandomApply(torch.nn.ModuleList([transforms.ColorJitter()]), p=0.4),
                                #transforms.RandomHorizontalFlip(p=0.3),
                                #transforms.RandomGrayscale(p=0.2),
                                #transforms.RandomApply(torch.nn.ModuleList([transforms.GaussianBlur(kernel_size=9)]), p=0.3),
                                transforms.Resize((256, 256)),
                                transforms.ToTensor(),])
                                #transforms.Normalize([0.43187704, 0.40122189, 0.39126138], [0.25965245, 0.25610363, 0.25248079])])

transforms_mvtec_test = transforms.Compose([
                                transforms.Resize((256, 256)),
                                transforms.ToTensor(),])
                                #transforms.Normalize([0.43187704, 0.40122189, 0.39126138], [.25965245, 0.25610363, 0.25248079])])

class CustomRotate:
    def __call__(self, image):
        angle = random.choice([0, 90, 180])  # Randomly choose 90 or 180 degrees
        if angle == 0:
            return image
        elif angle == 90:
            return transforms.functional.rotate(image, 90)
        else:
            return transforms.functional.rotate(image, 180)

def getTransformsDiffusion(image_size):
    padding = {64: 4, 256: 16, 512: 16}
    transforms_mvtec_diffusion_train = transforms.Compose([
                                    transforms.Resize((image_size, image_size)),
                                    #CustomRotate(),
                                    transforms.RandomCrop(image_size, padding=padding[image_size]), #64, p=4 #256, p=16
                                    #transforms.RandomApply([transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)], p=0.8),
                                    #transforms.RandomHorizontalFlip(p=0.3),
                                    transforms.RandomGrayscale(p=0.2),
                                    #transforms.RandomRotation(180),
                                    transforms.ToTensor(),
                                    transforms.Normalize(0.5, 0.5)])
    transforms_mvtec_diffusion_test = transforms.Compose([
                                    transforms.Resize((image_size, image_size)),
                                    transforms.ToTensor(),
                                    transforms.Normalize(0.5, 0.5)])
    return transforms_mvtec_diffusion_train, transforms_mvtec_diffusion_test

class SSIMLoss2(torch.nn.Module):
    def __init__(self):
        super(SSIMLoss2, self).__init__()

    def forward(self, img1, img2):
        # Convert images to numpy arrays
        img1_np = img1.detach().cpu().numpy()
        img2_np = img2.detach().cpu().numpy()

        # Initialize lists to store SSIM results for each image in the batch
        ssim_values = []
        ssim_images = []

        for i in range(img1_np.shape[0]):  # Iterate over batch dimension
            ssim_value, ssim_image = ssim(img1_np[i, 0], img2_np[i, 0], data_range=img2_np.max() - img2_np.min(), full=True)
            ssim_values.append(ssim_value)
            ssim_images.append(ssim_image)

        # Convert SSIM values to PyTorch tensors
        ssim_values_tensor = torch.tensor(ssim_values, dtype=img1.dtype).to(img1.device)
        ssim_images_tensor = torch.tensor(ssim_images, dtype=img1.dtype).to(img1.device)

        # SSIM Loss is defined as 1 - mean SSIM index
        loss = 1 - ssim_values_tensor.mean()

        return loss, ssim_images_tensor

class SSIMLoss(torch.nn.Module):
    def __init__(self):
        super(SSIMLoss, self).__init__()

    def forward(self, y_true, y_pred):
        return 1 - ssim(y_true.detach().numpy(), y_pred.detach().numpy(), data_range=2.0).mean()

class FourierDistanceLoss(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self, inputs: torch.Tensor, target: torch.Tensor, weight: torch.Tensor = 1
    ) -> torch.Tensor:
        fft_inputs = torch.fft.rfft2(inputs, norm="ortho")
        fft_target = torch.fft.rfft2(target, norm="ortho")
        return (
            weight
            * torch.sqrt(
                (fft_target.real - fft_inputs.real).pow(2)
                + (fft_target.imag - fft_inputs.imag).pow(2)
            )
            .reshape(fft_inputs.shape[0], -1)
            .mean(-1)
        ).mean()