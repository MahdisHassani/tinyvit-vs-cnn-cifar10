import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
    def forward(self, x):
        return self.block(x)
    
class BaselineCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        
        self.stage1 = ConvBlock(3, 64)
        self.stage2 = ConvBlock(64, 128)
        self.stage3 = ConvBlock(128, 256)
        
        self.pool = nn.MaxPool2d(2)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1,1))
        
        self.classifier = nn.Linear(256, num_classes)
        
    def forward(self, x):
        
        x = self.stage1(x)
        x = self.pool(x)
        
        x = self.stage2(x)
        x = self.pool(x)
        
        x = self.stage3(x)
        x = self.pool(x)
        
        x = self.global_pool(x)
        
        x = torch.flatten(x, 1)
        
        x = self.classifier(x)
        
        return x