import torch
from torch import nn
from torchvision import models, transforms

preprocess = transforms.Compose([
    transforms.Resize((128, 64)), transforms.ToTensor(),
    transforms.Normalize([.485,.456,.406], [.229,.224,.225])
])


def network(pretrained=True):
    model = models.resnet18(weights=None)
    if pretrained:
        model.load_state_dict(torch.load('data/resnet18-f37072fd.pth', map_location='cpu', weights_only=True))
    body = nn.Sequential(*list(model.children())[:-3], model.layer4[0])
    tail = nn.Sequential(model.layer4[1], model.avgpool, nn.Flatten())
    return body.eval(), tail.eval()

