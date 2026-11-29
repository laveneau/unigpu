"""Requests of the threads at a barrier, with their votes (unit: the checking of the predicate
and, for the building of a request, the vote are mocked)."""

import pytest

from unigpu.backends.sim import barrier_requests
from unigpu.backends.sim.barrier_requests import (BarrierRequest, BarrierVote,
                                                  barrier_request)

from ..mocks import patched


@pytest.mark.parametrize("kind, contribution, count, threads, reply", [
    ("syncthreads", 0, 0, 4, None), ("syncwarp", 0, 0, 4, None),
    ("while", 0, 0, 4, None),
    ("syncthreads_count", 1, 3, 4, 3),
    ("syncthreads_and", 1, 4, 4, 1), ("syncthreads_and", 1, 3, 4, 0),
    ("syncthreads_or", 0, 1, 4, 1), ("syncthreads_or", 0, 0, 4, 0),
])
def test_the_reply_of_a_barrier_depends_on_its_kind(kind, contribution, count, threads, reply):
    vote = BarrierVote(kind, contribution, 12)
    assert isinstance(vote, BarrierRequest) and vote.reply(count, threads) == reply


@pytest.fixture
def vote(monkeypatch):
    return patched(monkeypatch, barrier_requests, "BarrierVote")


@pytest.fixture
def check(monkeypatch):
    return patched(monkeypatch, barrier_requests, "check_predicate")


@pytest.mark.parametrize("kind", ["syncthreads", "syncwarp", "while"])
def test_a_stop_without_predicate_votes_nothing(vote, check, kind):
    assert barrier_request(kind, None, 7) is vote.return_value
    vote.assert_called_once_with(kind, 0, 7)
    check.assert_not_called()


@pytest.mark.parametrize("predicate, contribution", [(5, 1), (0, 0)])
def test_a_request_holds_the_vote_of_its_thread(vote, check, predicate, contribution):
    assert barrier_request("syncthreads_count", predicate, 7) is vote.return_value
    check.assert_called_once_with("syncthreads_count", predicate)
    vote.assert_called_once_with("syncthreads_count", contribution, 7)


def test_a_refused_predicate_makes_no_request(vote, check):
    check.side_effect = TypeError("must be an integer")
    with pytest.raises(TypeError, match="must be an integer"):
        barrier_request("syncthreads_and", True, 7)
    vote.assert_not_called()
