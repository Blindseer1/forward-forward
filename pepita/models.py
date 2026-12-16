#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Original: PEPITA code (Dellaferrera & Kreiman, ICML 2022),
          https://github.com/GiorgiaD/PEPITA
          (original header: Created on Fri Oct 15 11:24:59 2021, anonymous_ICML)
Modified: added the configurable NetConv class. Everything else is unchanged.
"""

import torch

import torch.nn as nn
import torch.nn.functional as F



import matplotlib.pyplot as plt
import numpy as np

# convolutional models for PEPITA
# note that the softmax operation needs to be removed to use the models with BP


class Net1conv1fcXL(nn.Module):
    def __init__(self, ch_input, nout):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 5, bias=False)
        self.fc1 = nn.Linear(4608, nout, bias=False)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x, do_masks):
        x = self.pool(F.relu(self.conv1(x)))
        x = torch.flatten(x, 1)  # flatten all dimensions except batch
        x = F.softmax(self.fc1(x))
        return x


class Net1conv1fcXL_cif(nn.Module):
    def __init__(self, ch_input, nout):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 5, bias=False)
        self.fc1 = nn.Linear(6272, nout, bias=False)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x, do_masks):
        x = self.pool(F.relu(self.conv1(x)))
        x = torch.flatten(x, 1)  # flatten all dimensions except batch
        x = F.softmax(self.fc1(x))
        return x


# NEW: one configurable model for every dataset.
# Same architecture as Net1conv1fcXL / Net1conv1fcXL_cif (1 conv layer, 5x5 kernel,
# 32 channels, max-pool, 1 fc layer, no biases), but the input channels and image
# size are arguments:
#   ch_input=1, size=28 -> fc input 4608  (same as Net1conv1fcXL)
#   ch_input=3, size=32 -> fc input 6272  (same as Net1conv1fcXL_cif)
# softmax=True  for PEPITA/ERIN (the update uses outputs - one_hot)
# softmax=False for backprop (CrossEntropyLoss expects raw logits)
# Keep the layer names conv1 / fc1 / pool: main_pytorch.py finds layers by name.
class NetConv(nn.Module):
    def __init__(self, ch_input, nout, size, softmax=True):
        super().__init__()
        self.conv1 = nn.Conv2d(ch_input, 32, 5, bias=False)
        feat = 32 * ((size - 4) // 2) ** 2
        self.fc1 = nn.Linear(feat, nout, bias=False)
        self.pool = nn.MaxPool2d(2, 2)
        self.softmax = softmax

    def forward(self, x, do_masks):
        x = self.pool(F.relu(self.conv1(x)))
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        return F.softmax(x, dim=1) if self.softmax else x


# for conv models
def compute_delta_w_conv(
    inp, out_diff, w_shape, stride=1, sqrt=False, plot=False, plot2d=False
):
    delta_w = torch.zeros(w_shape)
    ch_out = w_shape[0]  # number of output channels
    size_out = out_diff.shape[-1]  # size of output map
    ch_in = w_shape[1]  # number of input channels
    size_in = inp.shape[-1]  # size of input map
    ks = w_shape[2]  # kernel height and width
    bs = out_diff.shape[0]
    cnt = 0
    # print(ch_out,size_out,ch_in,size_in,ks,bs)
    if plot:
        fig, axs = plt.subplots(1, size_out**2, figsize=(12, 3), sharey=False)
        fig2, axs2 = plt.subplots(1, size_out**2, figsize=(12, 3), sharey=False)
    if plot2d:
        figb, axsb = plt.subplots(1, size_out**2, figsize=(12, 3), sharey=False)
        fig2b, axs2b = plt.subplots(1, size_out**2, figsize=(12, 3), sharey=False)
    for r in range(0, size_out):  # loop over all the output rows
        for c in range(0, size_out):  # loop over all the output columns
            # print(ch_out,size_out,ch_in,size_in,ks)
            # print("r,c",r,c)
            inp_r_start = stride * r
            inp_r_end = stride * r + ks
            inp_c_start = stride * c
            inp_c_end = stride * c + ks
            this_out_diff = out_diff[:, :, r, c]
            this_inp = inp[:, :, inp_r_start:inp_r_end, inp_c_start:inp_c_end]
            partial = ev(this_out_diff, this_inp, bs, ch_in, ch_out, ks).reshape_as(
                delta_w
            )  # gives the right answer
            delta_w += partial
            if plot:
                axs[cnt].imshow(partial.detach().numpy()[0, 0])
                axs2[cnt].imshow(delta_w.detach().numpy()[0, 0])
                if plot2d:
                    axsb[cnt].imshow(partial.detach().numpy()[1, 0])
                    axs2b[cnt].imshow(delta_w.detach().numpy()[1, 0])
            cnt += 1
    if sqrt == False:
        delta_w *= 1.0 / cnt  # dw = dw/n
    else:
        delta_w *= 1.0 / np.sqrt(cnt)
    return delta_w


def ev(this_out_diff, this_inp, bs, chin, chout, ks):
    prod_mul = torch.mul(
        this_out_diff.reshape(bs, chout, 1, 1, 1), this_inp.reshape(bs, 1, chin, ks, ks)
    )
    prod_mul = torch.mean(prod_mul, axis=0)  # average across batchsize
    return prod_mul
