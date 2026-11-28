"""numba-style signatures: their parsing and the declared signatures (unit: the types and the
signatures built by the parsing are mocked)."""

import pytest

from unigpu.compiler import signatures
from unigpu.compiler.signatures import (DeclaredSignature, Signature, SignatureError,
                                       parse_signature, parse_signatures)
from unigpu.compiler.types import ArrayType

from ..mocks import mock_of, patched, realizes
from .value_doubles import (BOOL, BY_NAME, FLOAT32, FLOAT64, INT32, INT64, UINT8, array_type,
                            patched_types)


def scalar_from_dtype(name):
    """Scalar type of a NumPy name: ``TypeError`` for another name."""
    if name not in BY_NAME:
        raise TypeError(name)
    return BY_NAME[name]


@pytest.fixture
def parsed(monkeypatch):
    """The types are mocks, booleans stored as ``uint8``; a parsed signature is a mock."""
    types = patched_types(monkeypatch, signatures)
    types.scalar_from_dtype.side_effect = scalar_from_dtype
    types.storage_type.side_effect = lambda ty: UINT8 if ty is BOOL else ty
    return patched(monkeypatch, signatures, "DeclaredSignature",
                   side_effect=lambda args, return_type=None: mock_of(
                       Signature, args=args, return_type=return_type))


def described(ty):
    """``(dtype, ndim)`` of an array type, ``ty`` itself for a scalar type."""
    return (ty.dtype, ty.ndim) if isinstance(ty, ArrayType) else ty


def test_the_declared_signature_realizes_a_signature():
    assert realizes(DeclaredSignature, Signature)


def test_a_kernel_signature_gives_the_types_of_its_arguments(parsed):
    sig = parse_signature("void(float32[:], float32[:, ::1], int32)")
    assert sig.return_type is None
    assert tuple(map(described, sig.args)) == ((FLOAT32, 1), (FLOAT32, 2), INT32)
    parsed.assert_called_once_with(sig.args, None)


def test_a_device_signature_gives_its_result_and_accepts_aliases(parsed):
    sig = parse_signature("f8(f4, i8, boolean[:], intp)")
    assert sig.return_type is FLOAT64
    assert tuple(map(described, sig.args)) == (FLOAT32, INT64, (UINT8, 1), INT64)


@pytest.mark.parametrize("text", ["(int32)", "none(int32)", "void()"])
def test_a_signature_may_have_no_result_and_no_arguments(parsed, text):
    assert parse_signature(text).return_type is None


def test_a_signature_without_arguments(parsed):
    assert parse_signature("void()").args == ()


@pytest.mark.parametrize("text, message", [
    ("float32[:]", "malformed signature"),
    ("void(complex64)", "unknown type in the signature: 'complex64'"),
    ("void(float32[1:2])", r"malformed array dimensions: \[1:2\]"),
    ("void(float32[:]])", "malformed argument"),
    ("void(42)", "unknown type in the signature: '42'"),
])
def test_malformed_signatures(parsed, text, message):
    with pytest.raises(SignatureError, match=message):
        parse_signature(text)


def test_a_signature_is_a_string(parsed):
    with pytest.raises(SignatureError, match="signatures must be strings"):
        parse_signature(object())


def test_one_or_several_signatures_are_parsed(parsed):
    assert parse_signatures(None) == ()
    assert len(parse_signatures("void(int32)")) == 1
    assert len(parse_signatures(["void(int32)", "void(float32)"])) == 2


VECTOR = array_type(FLOAT32)


@pytest.mark.parametrize("argtypes, accepted", [
    ((VECTOR, FLOAT64), True),
    ((array_type(INT32), FLOAT32), False),
    ((FLOAT32, FLOAT32), False),
    ((VECTOR,), False),
])
def test_arrays_must_have_the_declared_type_and_scalars_are_converted(argtypes, accepted):
    assert DeclaredSignature((VECTOR, FLOAT32)).accepts(argtypes) is accepted


def test_a_declared_signature_is_written_as_numba_reads_it():
    assert str(DeclaredSignature((VECTOR, array_type(INT32, 2), INT32))) == \
        "void(float32[:], int32[:, :], int32)"
    assert str(DeclaredSignature((), FLOAT64)) == "float64()"
