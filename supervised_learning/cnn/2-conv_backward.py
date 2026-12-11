#!/usr/bin/env python3
"""
A function that performs back propagation over a convolutional layer
of a neural network:

dZ is a numpy.ndarray of shape (m, h_new, w_new, c_new) containing the
partial derivatives with respect to the unactivated output of the
convolutional layer
    m is the number of examples
    h_new is the height of the output
    w_new is the width of the output
    c_new is the number of channels in the output
A_prev is a numpy.ndarray of shape (m, h_prev, w_prev, c_prev) containing
the output of the previous layer
    h_prev is the height of the previous layer
    w_prev is the width of the previous layer
    c_prev is the number of channels in the previous layer
W is a numpy.ndarray of shape (kh, kw, c_prev, c_new) containing the
kernels for the convolution
    kh is the filter height
    kw is the filter width
b is a numpy.ndarray of shape (1, 1, 1, c_new) containing the biases
applied to the convolution
padding is a string that is either same or valid, indicating the type
of padding used
stride is a tuple of (sh, sw) containing the strides for the convolution
    sh is the stride for the height
    sw is the stride for the width

Returns: the partial derivatives with respect to the previous layer (dA_prev),
the kernels (dW), and the biases (db), respectively
"""
import numpy as np


def conv_backward(dZ, A_prev, W, b, padding="same", stride=(1, 1)):
    """ Perform back propagation over a convolutional layer """
    m, h_new, w_new, c_new = dZ.shape  # this is (dL_)dZ
    _, h_prev, w_prev, c_prev = A_prev.shape
    kh, kw, _, _ = W.shape
    sh, sw = stride
    if padding == "same":
        assert (h_new, w_new) == (h_prev, w_prev)
    else:
        h_out = (h_prev - kh) // sh + 1
        w_out = (w_prev - kw) // sw + 1
        assert (h_new, w_new) == (h_out, w_out)

    def dilate2d(img, dh, dw):
        """ 2D dilation of img """
        h, w = img.shape
        img_d = np.insert(img, np.repeat(np.arange(1, h), dh - 1), 0, axis=0)
        img_d = np.insert(img_d, np.repeat(np.arange(1, w), dw - 1), 0, axis=1)
        return img_d

    def conv2d(img, filter, sh, sw):
        """ 2D convolution of img with filter """
        s = tuple(np.subtract(img.shape, filter.shape) + 1) + filter.shape
        as_strided = np.lib.stride_tricks.as_strided
        img_s = as_strided(img, shape=s, strides=img.strides * 2)[::sh, ::sw]
        return (img_s * filter).sum(axis=(2, 3))

    # calculate (dL_)dA_prev, (dL_)dW and (dL_)db
    dA_prev = np.zeros_like(A_prev)
    ph = np.array(divmod(sh * (h_prev - h_new) + kh - 1, 2))
    pw = np.array(divmod(sw * (w_prev - w_new) + kw - 1, 2))
    ph[1] += ph[0]
    pw[1] += pw[0]
    dW = np.zeros_like(W)
    db = dZ.sum(axis=(0, 1, 2), keepdims=True)
    for i in range(m):
        for j in range(c_new):
            for k in range(c_prev):
                dZ_d = dilate2d(dZ[i, :, :, j], sh, sw)
                dA_prev[i, :, :, k] += \
                    conv2d(np.pad(dZ_d, (ph, pw)), W[::-1, ::-1, k, j], 1, 1)
                dW[:, :, k, j] += conv2d(A_prev[i, :, :, k], dZ_d, 1, 1)
    return (dA_prev, dW, db)
