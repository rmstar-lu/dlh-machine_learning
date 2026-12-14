#!/usr/bin/env python3
"""
A function that performs back propagation over a pooling layer
of a neural network:

dA is a numpy.ndarray of shape (m, h_new, w_new, c_new) containing the
partial derivatives with respect to the output of the pooling layer
    m is the number of examples
    h_new is the height of the output
    w_new is the width of the output
    c is the number of channels
A_prev is a numpy.ndarray of shape (m, h_prev, w_prev, c) containing
the output of the previous layer
    h_prev is the height of the previous layer
    w_prev is the width of the previous layer
kernel_shape is a tuple of (kh, kw) containing the size of the kernel
for the pooling
    kh is the kernel height
    kw is the kernel width
stride is a tuple of (sh, sw) containing the strides for the pooling
    sh is the stride for the height
    sw is the stride for the width
mode is a string containing either "max" or "avg", indicating whether
to perform maximum or average pooling, respectively

Returns: the partial derivatives with respect to the previous layer
(dA_prev)
"""
import numpy as np


def pool_backward(dA, A_prev, kernel_shape, stride=(1, 1), mode='max'):
    """ Perform back propagation over a pooling layer """
    m, h_new, w_new, c = dA.shape
    _, h_prev, w_prev, _ = A_prev.shape
    kh, kw = kernel_shape
    sh, sw = stride
    h_out = (h_prev - kh) // sh + 1
    w_out = (w_prev - kw) // sw + 1
    h_in, w_in = h_prev, w_prev
    assert (h_new, w_new) == (h_out, w_out)

    dA_prev = np.zeros_like(A_prev)
    rows = sh * np.arange(h_out)[:, None, None, None] + np.arange(kh)[:, None]
    cols = sw * np.arange(w_out)[:, None, None] + np.arange(kw)
    s = tuple(np.subtract((h_in, w_in), kernel_shape) + 1) + kernel_shape
    as_strided = np.lib.stride_tricks.as_strided
    for i in range(m):
        for j in range(c):
            img = A_prev[i, :, :, j]
            img_s = as_strided(img, shape=s,
                               strides=img.strides * 2)[::sh, ::sw]
            if mode == 'max':
                # this gives the full gradient to each equal maximum
                mask = (img_s == img_s.max(axis=(2, 3), keepdims=True))
                np.add.at(dA_prev[i, :, :, j], (rows, cols),
                          dA[i, :, :, j][:, :, None, None] * mask)
            elif mode == 'avg':
                np.add.at(dA_prev[i, :, :, j], (rows, cols),
                          (dA[i, :, :, j] / (kh * kw))[:, :, None, None])
            else:
                raise ValueError("Unsupported mode, must be 'max' or 'avg'")
    return dA_prev
