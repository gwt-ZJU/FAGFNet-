import torch
from torch import flatten, nn
import warnings
import math
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange, Reduce
from Deform_conv import DeformConv2d
from torch.nn import init

class Conv(nn.Module):
    '''Normal Conv with SiLU activation'''
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups=1, bias=False):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))

class SpatialAttentionModule(nn.Module):
    def __init__(self):
        super(SpatialAttentionModule, self).__init__()
        self.conv2d = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=3, stride=1, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avgout = torch.mean(x, dim=1, keepdim=True)
        maxout, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avgout, maxout], dim=1)
        out = self.sigmoid(self.conv2d(out))
        out = out * x + x
        return out

class SEAttention(nn.Module):
    def __init__(self, channel=512,reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )


    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return y

class ASPP(nn.Module):
    def __init__(self, in_channel=512, depth=256):
        super(ASPP, self).__init__()
        # global average pooling : init nn.AdaptiveAvgPool2d ;also forward torch.mean(,,keep_dim=True)
        self.mean = nn.AdaptiveAvgPool2d((1, 1))
        self.conv = nn.Conv2d(in_channel, depth, 1, 1)
        # k=1 s=1 no pad
        self.atrous_block1 = nn.Conv2d(in_channel, depth, 1, 1)
        self.atrous_block6 = nn.Conv2d(in_channel, depth, 3, 1, padding=6, dilation=6)
        self.atrous_block12 = nn.Conv2d(in_channel, depth, 3, 1, padding=12, dilation=12)
        self.atrous_block18 = nn.Conv2d(in_channel, depth, 3, 1, padding=18, dilation=18)

        self.conv_1x1_output = nn.Conv2d(depth * 5, in_channel, 1, 1)

    def forward(self, x):
        size = x.shape[2:]

        image_features = self.mean(x)
        image_features = self.conv(image_features)
        image_features = F.upsample(image_features, size=size, mode='bilinear')

        atrous_block1 = self.atrous_block1(x)

        atrous_block6 = self.atrous_block6(x)

        atrous_block12 = self.atrous_block12(x)

        atrous_block18 = self.atrous_block18(x)

        net = self.conv_1x1_output(torch.cat([image_features, atrous_block1, atrous_block6,
                                              atrous_block12, atrous_block18], dim=1))
        return net


class MFDAA(nn.Module):
    def __init__(self, c1,e=0.25, k=5, eps=1e-8):
        super(MFDAA, self).__init__()
        """
        对MFDAA的重新定义
        """
        c_ = int(c1 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.conv_3x3 = nn.Conv2d(in_channels=c_,out_channels=c_,kernel_size=3,stride=1,padding=1)
        self.conv_5x5 = nn.Conv2d(in_channels=c_, out_channels=c_, kernel_size=5, stride=1, padding=2)
        self.conv_7x7 = nn.Conv2d(in_channels=c_, out_channels=c_, kernel_size=7, stride=1, padding=3)
        self.Deform_for_3x3 = DeformConv2d(inc=c_, outc=c_,kernel_size=3,stride=1,padding=1)
        self.Deform_for_5x5 = DeformConv2d(inc=c_, outc=c_, kernel_size=5, stride=1, padding=2)
        self.Deform_for_7x7 = DeformConv2d(inc=c_, outc=c_, kernel_size=7, stride=1, padding=3)
        self.weights_5x5 = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.weights_7x7 = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.eps = eps
        self.sp_1 = SpatialAttentionModule()
        self.sp_2 = SpatialAttentionModule()
        self.sp_3 = SpatialAttentionModule()
        self.cv2 = Conv(int(c_*3), c_, 1, 1)
        self.channel_att = SEAttention(channel=c_)
        self.cv3 = Conv(c_, c1, 1, 1)

    def forward(self, x):
        x = self.cv1(x)
        feature_3x3 = self.conv_3x3(x)
        feature_5x5 = self.conv_5x5(x)
        feature_7x7 = self.conv_7x7(x)
        feature_3x3 = self.Deform_for_3x3(feature_3x3) # 3x3 可变卷积之后的结果
        # weights_5x5 = nn.ReLU()(self.weights_5x5)
        # fuse_weights_5x5 = weights_5x5 / (torch.sum(weights_5x5, dim=0) + self.eps)
        fuse_weights_5x5 = torch.softmax(self.weights_5x5, dim=0)
        feature_5x5 = fuse_weights_5x5[0] * feature_5x5 + fuse_weights_5x5[1] * feature_3x3
        feature_5x5 = self.Deform_for_5x5(feature_5x5) # 5x5 可变卷积之后的结果
        # weights_7x7 = nn.ReLU()(self.weights_7x7)
        # fuse_weights_7x7 = weights_7x7 / (torch.sum(weights_7x7, dim=0) + self.eps)
        fuse_weights_7x7 = torch.softmax(self.weights_5x5, dim=0)
        feature_7x7 = fuse_weights_7x7[0] * feature_7x7 + fuse_weights_7x7[1] * feature_5x5
        feature_7x7 = self.Deform_for_7x7(feature_7x7) # 7x7 可变卷积之后的结果
        feature_3x3 = self.sp_1(feature_3x3)
        feature_5x5 = self.sp_1(feature_5x5)
        feature_7x7 = self.sp_1(feature_7x7)
        fuse_feature = torch.cat([feature_3x3,feature_5x5,feature_7x7],dim=1)
        fuse_feature = self.cv2(fuse_feature)
        channel_att = self.channel_att(x)
        fuse_feature = fuse_feature * channel_att + x
        fuse_feature = self.cv3(fuse_feature)
        # x = self.cv1(x)
        # feature_3x3 = self.conv_3x3(x)
        # feature_5x5 = self.conv_5x5(x)
        # feature_7x7 = self.conv_7x7(x)
        # feature_3x3 = self.sp_1(feature_3x3)
        # feature_3x3 = self.Deform_for_3x3(feature_3x3)  # 3x3 可变卷积之后的结果
        # weights_5x5 = nn.ReLU()(self.weights_5x5)
        # fuse_weights_5x5 = weights_5x5 / (torch.sum(weights_5x5, dim=0) + self.eps)
        # feature_5x5 = fuse_weights_5x5[0] * feature_5x5 + fuse_weights_5x5[1] * feature_3x3
        # feature_5x5 = self.sp_1(feature_5x5)
        # feature_5x5 = self.Deform_for_5x5(feature_5x5)  # 5x5 可变卷积之后的结果
        # weights_7x7 = nn.ReLU()(self.weights_7x7)
        # fuse_weights_7x7 = weights_7x7 / (torch.sum(weights_7x7, dim=0) + self.eps)
        # feature_7x7 = fuse_weights_7x7[0] * feature_7x7 + fuse_weights_7x7[1] * feature_5x5
        # feature_7x7 = self.sp_1(feature_7x7)
        # feature_7x7 = self.Deform_for_7x7(feature_7x7)  # 7x7 可变卷积之后的结果
        #
        # fuse_feature = torch.cat([feature_3x3, feature_5x5, feature_7x7], dim=1)
        # fuse_feature = self.cv2(fuse_feature)
        # channel_att = self.channel_att(x)
        # fuse_feature = fuse_feature * channel_att + x
        # fuse_feature = self.cv3(fuse_feature)
        return fuse_feature

class GCDCA_Cell(nn.Module):

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, k=5):
        super(GCDCA_Cell, self).__init__()
        c_ = int(c2 * e)  # hidden channels
        self.ASPP = ASPP(in_channel=c1,depth=int(c1/2))
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(c_, c_, 3, 1)
        self.cv4 = Conv(c_, c_, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv5 = Conv(4 * c_, c_, 1, 1)
        self.cv6 = Conv(c_, c_, 3, 1)
        self.cv7 = Conv(2 * c_, c2, 1, 1)
        self.sp_1 = SpatialAttentionModule()
        self.sp_2 = SpatialAttentionModule()
        self.sp_3 = SpatialAttentionModule()

        self.Deform_1 = DeformConv2d(inc=c_,outc=c_)
        self.Deform_2 = DeformConv2d(inc=c_, outc=c_)
        self.Deform_3 = DeformConv2d(inc=c_, outc=c_)

    def forward(self, x):
        # output = self.ASPP(x)
        # return output
        """
        最开始的部分 、 将所有3X3的部分换成可变卷积
        """
        x1 = self.cv4(self.cv3(self.cv1(x)))
        # x1 = self.cv3(self.cv1(x))
        # x1 = self.cv4(self.Deform_1(self.cv1(x)))
        """
        中间三个池化,带上空间注意力
        """
        x2 = self.m(x1)
        x3 = self.m(x2)
        x4 = self.m(x3)
        # x2_sp = self.sp_1(x2)
        # x3_sp = self.sp_2(x3)
        # x4_sp = self.sp_3(x4)
        x2_sp = self.sp_1(self.Deform_1(x2))
        x3_sp = self.sp_2(self.Deform_2(x3))
        x4_sp = self.sp_3(self.Deform_3(x4))
        """
        特征合并到一起，后续的动态卷积 捷径分支
        """
        fuse_feature = torch.cat((x1, x2_sp, x3_sp, x4_sp), 1)
        fuse_feature = self.cv6(self.cv5(fuse_feature))
        # fuse_feature = self.Deform_2(self.cv5(fuse_feature))
        fuse_feature2 = self.cv2(x)
        return self.cv7(torch.cat((fuse_feature, fuse_feature2), dim=1))

if __name__ == '__main__':
    ST_img = torch.randn(4, 64, 64, 64).cuda()
    model = MFDAA(c1=64).cuda()
    Risk_map = model(ST_img)
    pass