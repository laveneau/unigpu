import pytest

from unigpu.compiler import types as T
from unigpu.compiler.signatures import (DeclaredSignature, Signature, SignatureError,
                                       parse_signature, parse_signatures)

from ..mocks import realizes


def test_parse_kernel_signature():
    sig = parse_signature("void(float32[:], float32[:, ::1], int32)")
    assert sig.return_type is None
    assert sig.args == (T.ContiguousArrayType(T.FLOAT32, 1), T.ContiguousArrayType(T.FLOAT32, 2),
                        T.INT32)
    assert str(sig) == "void(float32[:], float32[:, :], int32)"


def test_parse_device_signature_and_aliases():
    sig = parse_signature("f8(f4, i8, boolean[:], intp)")
    assert sig.return_type is T.FLOAT64
    assert sig.args == (T.FLOAT32, T.INT64, T.ContiguousArrayType(T.UINT8, 1), T.INT64)
    assert str(sig).startswith("float64(")
    assert parse_signature("(int32)").return_type is None
    assert parse_signature("void()").args == ()


@pytest.mark.parametrize("text, message", [
    ("float32[:]", "malformed"),
    ("void(complex64)", "unknown"),
    ("void(float32[1:2])", "dimensions"),
    ("void(float32[:]])", "malformed"),
    ("void(42)", "unknown"),
])
def test_malformed_signatures(text, message):
    with pytest.raises(SignatureError, match=message):
        parse_signature(text)


def test_non_string_signature():
    with pytest.raises(SignatureError, match="strings"):
        parse_signature(object())


def test_parse_signatures():
    assert parse_signatures(None) == ()
    assert len(parse_signatures("void(int32)")) == 1
    assert len(parse_signatures(["void(int32)", "void(float32)"])) == 2


def test_accepts():
    sig = DeclaredSignature((T.ContiguousArrayType(T.FLOAT32, 1), T.FLOAT32))
    assert sig.accepts((T.ContiguousArrayType(T.FLOAT32, 1), T.FLOAT64))   # scalars converted
    assert not sig.accepts((T.ContiguousArrayType(T.INT32, 1), T.FLOAT32))
    assert not sig.accepts((T.FLOAT32, T.FLOAT32))
    assert not sig.accepts((T.ContiguousArrayType(T.FLOAT32, 1),))


def test_the_declared_signature_realizes_a_signature():
    assert realizes(DeclaredSignature, Signature)
