"""Check the order and storage independence of a reversed NumPy view."""
import numpy as np
import torch


def main():
    array = np.arange(6, dtype=np.int64).reshape(2, 3)
    view = array[:, ::-1]
    print("view strides =", view.strides)
    # Copy once at the conversion boundary, preserving the flipped order.
    tensor = torch.from_numpy(view.copy(order="C"))
    array[0, 2] = 99
    print("view row =", view[0].tolist())
    print("tensor row =", tensor[0].tolist())
    assert view[0, 0] == 99
    assert tensor.tolist() == [[2, 1, 0], [5, 4, 3]]


if __name__ == "__main__":
    main()
