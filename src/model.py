import torch
import torch.nn as nn
import torchvision.transforms.functional as TF

class DoubleConv(nn.Module):
    """
    Um bloco que faz: 
    Conv2d -> BatchNorm -> ReLU -> Conv2d -> BatchNorm -> ReLU
    """
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.double_conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super(UNet, self).__init__()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # PARTE DESCENDENTE (Encoder)
        for feature in features:
            self.downs.append(DoubleConv(in_channels, feature))
            in_channels = feature # Próxima entrada = saída atual
        
        # PARTE INFERIOR (Bottleneck)
        self.bottleneck = DoubleConv(features[-1], features[-1]*2)

        # PARTE ASCENDENTE (Decoder)
        for feature in reversed(features):
            self.ups.append(
                nn.ConvTranspose2d(
                    feature*2, feature, kernel_size=2, stride=2
                )
            )
            self.ups.append(DoubleConv(feature*2, feature))

        # CAMADA FINAL
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)


    def forward(self, x):
        skip_connections = []

        # PARTE DESCENDENTE (Down)
        # TODO: Faça um loop nas camadas self.downs
        for layer in self.downs:
            x = layer(x)
            skip_connections.append(x)
            x = self.pool(x)
        
        # BOTTLENECK
        # TODO: Passe o x pelo self.bottleneck
        x = self.bottleneck(x)

        # Inverter a lista para usar na subida (LIFO - Last In First Out)
        skip_connections = skip_connections[::-1]

        # PARTE ASCENDENTE (Up)
        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            
            skip_connection = skip_connections[idx//2]

            if x.shape != skip_connection.shape:
                x = TF.resize(x, size=skip_connection.shape[2:])

            concat_skip = torch.cat((skip_connection, x), dim=1)

            x = self.ups[idx+1](concat_skip)
        
        return self.final_conv(x)
        

if __name__ == "__main__":
    x = torch.randn((3, 1, 161, 161))
    model = UNet(in_channels=1, out_channels=1)
    preds = model(x)
    print(preds.shape)
    print(x.shape)