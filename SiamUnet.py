import torch
import torch.nn as nn
import torch.nn.functional as F


class SiamUnet_conc(nn.Module):
    def __init__(self, input_nbr, label_nbr, dropout_p=0.2):
        super().__init__()
        self.input_nbr = input_nbr
        self._encoder_frozen = False

        self.conv11 = nn.Conv2d(input_nbr, 16, kernel_size=3, padding=1)
        self.bn11 = nn.BatchNorm2d(16)
        self.do11 = nn.Dropout2d(p=dropout_p)
        self.conv12 = nn.Conv2d(16, 16, kernel_size=3, padding=1)
        self.bn12 = nn.BatchNorm2d(16)
        self.do12 = nn.Dropout2d(p=dropout_p)

        self.conv21 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn21 = nn.BatchNorm2d(32)
        self.do21 = nn.Dropout2d(p=dropout_p)
        self.conv22 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn22 = nn.BatchNorm2d(32)
        self.do22 = nn.Dropout2d(p=dropout_p)

        self.conv31 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn31 = nn.BatchNorm2d(64)
        self.do31 = nn.Dropout2d(p=dropout_p)
        self.conv32 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn32 = nn.BatchNorm2d(64)
        self.do32 = nn.Dropout2d(p=dropout_p)
        self.conv33 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn33 = nn.BatchNorm2d(64)
        self.do33 = nn.Dropout2d(p=dropout_p)

        self.conv41 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn41 = nn.BatchNorm2d(128)
        self.do41 = nn.Dropout2d(p=dropout_p)
        self.conv42 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn42 = nn.BatchNorm2d(128)
        self.do42 = nn.Dropout2d(p=dropout_p)
        self.conv43 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn43 = nn.BatchNorm2d(128)
        self.do43 = nn.Dropout2d(p=dropout_p)

        self.upconv4 = nn.ConvTranspose2d(256, 128, kernel_size=3, padding=1, stride=2, output_padding=1)

        self.conv43d = nn.Conv2d(384, 128, kernel_size=3, padding=1)
        self.bn43d = nn.BatchNorm2d(128)
        self.do43d = nn.Dropout2d(p=dropout_p)
        self.conv42d = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn42d = nn.BatchNorm2d(128)
        self.do42d = nn.Dropout2d(p=dropout_p)
        self.conv41d = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.bn41d = nn.BatchNorm2d(64)
        self.do41d = nn.Dropout2d(p=dropout_p)

        self.upconv3 = nn.ConvTranspose2d(64, 64, kernel_size=3, padding=1, stride=2, output_padding=1)

        self.conv33d = nn.Conv2d(192, 64, kernel_size=3, padding=1)
        self.bn33d = nn.BatchNorm2d(64)
        self.do33d = nn.Dropout2d(p=dropout_p)
        self.conv32d = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn32d = nn.BatchNorm2d(64)
        self.do32d = nn.Dropout2d(p=dropout_p)
        self.conv31d = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.bn31d = nn.BatchNorm2d(32)
        self.do31d = nn.Dropout2d(p=dropout_p)

        self.upconv2 = nn.ConvTranspose2d(32, 32, kernel_size=3, padding=1, stride=2, output_padding=1)

        self.conv22d = nn.Conv2d(96, 32, kernel_size=3, padding=1)
        self.bn22d = nn.BatchNorm2d(32)
        self.do22d = nn.Dropout2d(p=dropout_p)
        self.conv21d = nn.Conv2d(32, 16, kernel_size=3, padding=1)
        self.bn21d = nn.BatchNorm2d(16)
        self.do21d = nn.Dropout2d(p=dropout_p)

        self.upconv1 = nn.ConvTranspose2d(16, 16, kernel_size=3, padding=1, stride=2, output_padding=1)

        self.conv12d = nn.Conv2d(48, 16, kernel_size=3, padding=1)
        self.bn12d = nn.BatchNorm2d(16)
        self.do12d = nn.Dropout2d(p=dropout_p)
        self.conv11d = nn.Conv2d(16, label_nbr, kernel_size=3, padding=1)

    def _match(self, x, ref):
        dh = ref.size(2) - x.size(2)
        dw = ref.size(3) - x.size(3)
        if dh < 0:
            x = x[:, :, :ref.size(2), :]
        if dw < 0:
            x = x[:, :, :, :ref.size(3)]
        if dh > 0 or dw > 0:
            x = F.pad(x, (0, max(dw, 0), 0, max(dh, 0)), mode="replicate")
        return x

    def _encode_once(self, x):
        x11 = self.do11(F.relu(self.bn11(self.conv11(x)), inplace=True))
        x12 = self.do12(F.relu(self.bn12(self.conv12(x11)), inplace=True))
        x1p = F.max_pool2d(x12, kernel_size=2, stride=2)

        x21 = self.do21(F.relu(self.bn21(self.conv21(x1p)), inplace=True))
        x22 = self.do22(F.relu(self.bn22(self.conv22(x21)), inplace=True))
        x2p = F.max_pool2d(x22, kernel_size=2, stride=2)

        x31 = self.do31(F.relu(self.bn31(self.conv31(x2p)), inplace=True))
        x32 = self.do32(F.relu(self.bn32(self.conv32(x31)), inplace=True))
        x33 = self.do33(F.relu(self.bn33(self.conv33(x32)), inplace=True))
        x3p = F.max_pool2d(x33, kernel_size=2, stride=2)

        x41 = self.do41(F.relu(self.bn41(self.conv41(x3p)), inplace=True))
        x42 = self.do42(F.relu(self.bn42(self.conv42(x41)), inplace=True))
        x43 = self.do43(F.relu(self.bn43(self.conv43(x42)), inplace=True))
        x4p = F.max_pool2d(x43, kernel_size=2, stride=2)

        return x12, x22, x33, x43, x4p

    def _encoder_modules(self):
        return [
            self.conv11, self.bn11, self.do11, self.conv12, self.bn12, self.do12,
            self.conv21, self.bn21, self.do21, self.conv22, self.bn22, self.do22,
            self.conv31, self.bn31, self.do31, self.conv32, self.bn32, self.do32,
            self.conv33, self.bn33, self.do33,
            self.conv41, self.bn41, self.do41, self.conv42, self.bn42, self.do42,
            self.conv43, self.bn43, self.do43
        ]

    def freeze_encoder(self):
        for m in self._encoder_modules():
            for p in m.parameters():
                p.requires_grad = False
        self._encoder_frozen = True
        for m in self._encoder_modules():
            if isinstance(m, (nn.BatchNorm2d, nn.Dropout2d)):
                m.eval()

    def unfreeze_encoder(self):
        for m in self._encoder_modules():
            for p in m.parameters():
                p.requires_grad = True
        self._encoder_frozen = False

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self._encoder_frozen:
            for m in self._encoder_modules():
                if isinstance(m, (nn.BatchNorm2d, nn.Dropout2d)):
                    m.eval()
        return self

    def forward(self, x1, x2):
        x12_1, x22_1, x33_1, x43_1, x4p_1 = self._encode_once(x1)
        x12_2, x22_2, x33_2, x43_2, x4p_2 = self._encode_once(x2)

        x4p = torch.cat([x4p_1, x4p_2], dim=1)

        x4d = self.upconv4(x4p)
        x4d = self._match(x4d, x43_1)
        x4d = torch.cat((x4d, x43_1, x43_2), 1)
        x43d = self.do43d(F.relu(self.bn43d(self.conv43d(x4d)), inplace=True))
        x42d = self.do42d(F.relu(self.bn42d(self.conv42d(x43d)), inplace=True))
        x41d = self.do41d(F.relu(self.bn41d(self.conv41d(x42d)), inplace=True))

        x3d = self.upconv3(x41d)
        x3d = self._match(x3d, x33_1)
        x3d = torch.cat((x3d, x33_1, x33_2), 1)
        x33d = self.do33d(F.relu(self.bn33d(self.conv33d(x3d)), inplace=True))
        x32d = self.do32d(F.relu(self.bn32d(self.conv32d(x33d)), inplace=True))
        x31d = self.do31d(F.relu(self.bn31d(self.conv31d(x32d)), inplace=True))

        x2d = self.upconv2(x31d)
        x2d = self._match(x2d, x22_1)
        x2d = torch.cat((x2d, x22_1, x22_2), 1)
        x22d = self.do22d(F.relu(self.bn22d(self.conv22d(x2d)), inplace=True))
        x21d = self.do21d(F.relu(self.bn21d(self.conv21d(x22d)), inplace=True))

        x1d = self.upconv1(x21d)
        x1d = self._match(x1d, x12_1)
        x1d = torch.cat((x1d, x12_1, x12_2), 1)
        x12d = self.do12d(F.relu(self.bn12d(self.conv12d(x1d)), inplace=True))
        x11d = self.conv11d(x12d)

        return [x41d, x31d, x21d, x11d]