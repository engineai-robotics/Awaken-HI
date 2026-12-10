# Copyright (c) 2013-2022, Lev E. Givon. All rights reserved.
# Modifications Copyright (c) 2026 EngineAI.
# SPDX-License-Identifier: BSD-3-Clause
# Adapted and substantially modified by EngineAI.
# See LICENSES/msgpack-numpy-BSD-3-Clause.txt.

"""Adds NumPy array support to msgpack.

msgpack is used for the WebSocket wire format because it is secure (unlike
pickle, it cannot execute arbitrary code), schema-free and fast for large
arrays. Adapted from https://github.com/lebedov/msgpack-numpy; that library is
not used directly because it falls back to pickle for object arrays.
"""

import functools

import msgpack
import numpy as np


def pack_array(obj):
    if (isinstance(obj, (np.ndarray, np.generic))) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")

    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }

    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }

    return obj


def unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])

    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])

    return obj


Packer = functools.partial(msgpack.Packer, default=pack_array)
packb = functools.partial(msgpack.packb, default=pack_array)

Unpacker = functools.partial(msgpack.Unpacker, object_hook=unpack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array)
