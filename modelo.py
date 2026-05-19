import torch
import torch.nn as nn

class VGGNet(nn.Module):
    def __init__(self, input_shape=256, num_classes=1):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )

        self.layer4 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128)   ,
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.layer5 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )

        self.layer6 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )

        self.layer7 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.layer8 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )

        self.layer9 = nn.Sequential(
            nn.Conv2d(512, 512 ,kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )

        self.layer10 = nn.Sequential(
            nn.Conv2d(512, 512 ,kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(2,2)
        )

        self.layer11 = nn.Sequential(
            nn.Conv2d(512, 512 ,kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )

        self.layer12 = nn.Sequential(
            nn.Conv2d(512, 512 ,kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )

        self.layer13 = nn.Sequential(
            nn.Conv2d(512, 512 ,kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(2,2)
        )

        ''' Dummy image so we don't have to manually calculate the image dimensions after going through the convolutional layers,
         and directly pass the dimensions of the dummy image to nn.linear post-convolution.
        '''

        with torch.no_grad():
            dummy_input = torch.zeros(1, *(3, input_shape,input_shape))
            flat_features = self.layer1(dummy_input)
            flat_features = self.layer2(flat_features)
            flat_features = self.layer3(flat_features)
            flat_features = self.layer4(flat_features)
            flat_features = self.layer5(flat_features)
            flat_features = self.layer6(flat_features)
            flat_features = self.layer7(flat_features)
            flat_features = self.layer8(flat_features)
            flat_features = self.layer9(flat_features)
            flat_features = self.layer10(flat_features)
            flat_features = self.layer11(flat_features)
            flat_features = self.layer12(flat_features)
            flat_features = self.layer13(flat_features)
            flat_features = flat_features.view(1,-1).shape[1]

        self.fullyConnected = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(flat_features, 4096),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Linear(4096, num_classes)
        )


    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.layer5(out)
        out = self.layer6(out)
        out = self.layer7(out)
        out = self.layer8(out)
        out = self.layer9(out)
        out = self.layer10(out)
        out = self.layer11(out)
        out = self.layer12(out)
        out = self.layer13(out)
        
        out = out.reshape(out.size(0), -1)
        out = self.fullyConnected(out)
        
        return out


class Clasificador:
    def __init__(self):
        self.net = VGGNet()

    def load_state_dict(self, state_dict, map_location=None):
        self.net.load_state_dict(state_dict)

    def to(self, device):
        self.net.to(device)
        return self

    def eval(self):
        self.net.eval()

    def __call__(self, x):
        logits = self.net(x)
        proba = torch.sigmoid(logits)
        return 2 * proba - 1 # ouput as float (-1,1)


            




