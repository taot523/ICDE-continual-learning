import torch
import torch.nn as nn
import torch.nn.functional as F



def conv3x3(in_planes,out_planes,stride=1):

    return nn.Conv2d(
        in_planes,
        out_planes,
        3,
        stride,
        1,
        bias=False
    )



class BasicBlock(nn.Module):

    expansion=1


    def __init__(self,in_planes,planes,stride=1):

        super().__init__()

        self.conv1=conv3x3(
            in_planes,
            planes,
            stride
        )

        self.bn1=nn.BatchNorm2d(planes)


        self.conv2=conv3x3(
            planes,
            planes
        )

        self.bn2=nn.BatchNorm2d(planes)



        self.shortcut=nn.Sequential()


        if stride!=1 or in_planes!=planes:

            self.shortcut=nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    planes,
                    1,
                    stride,
                    bias=False
                ),
                nn.BatchNorm2d(planes)
            )



    def forward(self,x):

        out=F.relu(
            self.bn1(self.conv1(x))
        )

        out=self.bn2(
            self.conv2(out)
        )

        out+=self.shortcut(x)

        return F.relu(out)



class ResNet18(nn.Module):

    def __init__(self,num_classes=10):

        super().__init__()

        self.in_planes=64


        self.conv1=conv3x3(3,64)

        self.bn1=nn.BatchNorm2d(64)


        self.layer1=self.make_layer(64,2,1)
        self.layer2=self.make_layer(128,2,2)
        self.layer3=self.make_layer(256,2,2)
        self.layer4=self.make_layer(512,2,2)


        self.fc=nn.Linear(
            512,
            num_classes
        )


    def make_layer(self,planes,num_blocks,stride):

        layers=[]

        layers.append(
            BasicBlock(
                self.in_planes,
                planes,
                stride
            )
        )

        self.in_planes=planes


        for _ in range(num_blocks-1):

            layers.append(
                BasicBlock(
                    planes,
                    planes
                )
            )


        return nn.Sequential(*layers)



    def forward(self,x,return_features=False):

        x=F.relu(
            self.bn1(
                self.conv1(x)
            )
        )


        l1=self.layer1(x)
        l2=self.layer2(l1)
        l3=self.layer3(l2)
        l4=self.layer4(l3)


        # Adaptive global average pooling keeps the penultimate feature
        # dimension fixed at 512 for both 32x32 CIFAR and 64x64 TinyImageNet.
        feature=F.adaptive_avg_pool2d(l4, (1, 1))

        feature=feature.view(
            feature.size(0),
            -1
        )


        out=self.fc(feature)


        if return_features:

            return out,{
                "layer1":l1,
                "layer2":l2,
                "layer3":l3,
                "layer4":l4,
                "penultimate":feature
            }


        return out
