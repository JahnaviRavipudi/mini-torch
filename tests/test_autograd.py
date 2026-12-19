"""Check every differentiable op against central finite differences."""
import numpy as np
import pytest

import mini_torch as torch
from mini_torch.ops import CrossEntropy

RNG = np.random.default_rng(0)


def numerical_grad(f, x, eps=1e-3):
    """Central-difference gradient of scalar f at x (float64 for accuracy)."""
    x = x.astype(np.float64)
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        hi = f(x)
        x[i] = old - eps
        lo = f(x)
        x[i] = old
        grad[i] = (hi - lo) / (2 * eps)
    return grad


def check(build, *arrays, atol=2e-2, rtol=2e-2):
    """build(*tensors) -> scalar Tensor. Compares autograd grads to numerical ones."""
    tensors = [torch.tensor(a, requires_grad=True) for a in arrays]
    build(*tensors).backward()
    for k, a in enumerate(arrays):
        def f(x, k=k):
            args = [torch.tensor(x if j == k else arrays[j]) for j in range(len(arrays))]
            return float(build(*args).data)
        expected = numerical_grad(f, a.copy())
        np.testing.assert_allclose(tensors[k].grad, expected, atol=atol, rtol=rtol)


def r(*shape):
    return RNG.normal(size=shape).astype(np.float32)


def test_add_with_broadcast():
    check(lambda a, b: (a + b).sum(), r(4, 3), r(3))


def test_sub_and_neg():
    check(lambda a, b: (a - b).mean(), r(2, 5), r(2, 5))


def test_mul_with_broadcast():
    check(lambda a, b: (a * b).sum(), r(4, 3), r(1, 3))


def test_div():
    b = np.abs(r(3, 2)) + 1.0
    check(lambda a, b: (a / b).sum(), r(3, 2), b)


def test_pow():
    a = np.abs(r(3, 3)) + 0.5
    check(lambda a: (a ** 3).mean(), a)


def test_matmul_2d():
    check(lambda a, b: (a @ b).sum(), r(4, 3), r(3, 5))


def test_matmul_vector():
    check(lambda a, b: (a @ b).sum(), r(4, 3), r(3))


def test_relu():
    a = r(5, 4)
    a[np.abs(a) < 0.05] = 0.5  # keep away from the kink at 0
    check(lambda a: a.relu().sum(), a)


def test_sigmoid():
    check(lambda a: a.sigmoid().mean(), r(3, 4))


@pytest.mark.parametrize("one_hot", [False, True])
def test_cross_entropy(one_hot):
    logits = r(6, 4)
    labels = RNG.integers(0, 4, size=6)
    target = np.eye(4, dtype=np.float32)[labels] if one_hot else labels.astype(np.float32)
    t = torch.tensor(target)
    check(lambda z: CrossEntropy.apply(z, t), logits)


def test_reused_tensor_accumulates():
    # a is used twice, so both paths must add up: d(a*a + a)/da = 2a + 1
    a = torch.tensor(r(3), requires_grad=True)
    (a * a + a).sum().backward()
    np.testing.assert_allclose(a.grad, 2 * a.data + 1, rtol=1e-5)


def test_leaf_grads_accumulate_across_backward_calls():
    a = torch.tensor(r(3), requires_grad=True)
    (a * 2).sum().backward()
    (a * 2).sum().backward()
    np.testing.assert_allclose(a.grad, np.full(3, 4.0), rtol=1e-6)


def test_backward_requires_scalar():
    a = torch.tensor(r(3), requires_grad=True)
    with pytest.raises(ValueError):
        (a * 2).backward()
