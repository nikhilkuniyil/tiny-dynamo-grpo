"""Unit tests for VersionedPrefixRadixTree and cumulative block hashing."""
import pytest

from router.radix import VersionedPrefixRadixTree, compute_block_hashes


def test_cumulative_block_hashing_prefix_sensitivity():
    a = list(range(64))
    b = list(range(64))
    b[35] = 9999  # modifies block 2 (tokens 32..47)
    ha = compute_block_hashes(a, block_size=16)
    hb = compute_block_hashes(b, block_size=16)
    assert len(ha) == 4 and len(hb) == 4
    assert ha[0] == hb[0]
    assert ha[1] == hb[1]
    assert ha[2] != hb[2]
    assert ha[3] != hb[3]  # cumulative: block 3 also diverges


def test_longest_contiguous_match():
    tree = VersionedPrefixRadixTree()
    h = compute_block_hashes(list(range(64)), block_size=16)
    tree.insert("w0", 1, h[:3])  # blocks 0, 1, 2
    tree.insert("w1", 1, h[:1])  # block 0 only
    # Evict block 1 from w0 -> only block 0 remains contiguous
    tree.insert("w2", 1, h[:4])
    assert tree.match_prefix(1, h) == {"w0": 3, "w1": 1, "w2": 4}
    assert tree.evict_block_prefix("w0", 1, h[:2]) is True
    assert tree.match_prefix(1, h) == {"w0": 1, "w1": 1, "w2": 4}


def test_version_isolation_and_invalidation():
    tree = VersionedPrefixRadixTree()
    h = compute_block_hashes(list(range(48)), block_size=16)
    tree.insert("w0", 1, h)
    tree.insert("w1", 2, h[:2])
    assert tree.match_prefix(1, h) == {"w0": 3}
    assert tree.match_prefix(2, h) == {"w1": 2}
    assert tree.invalidate_below(2) == 1
    assert tree.match_prefix(1, h) == {}
    assert tree.active_versions == (2,)
    tree.flush_all()
    assert tree.active_versions == ()
    assert tree.match_prefix(2, h) == {}


def test_worker_eviction_and_pruning():
    tree = VersionedPrefixRadixTree()
    h = compute_block_hashes(list(range(48)), block_size=16)
    tree.insert("w0", 1, h)
    tree.insert("w1", 1, h[:2])
    removed = tree.evict_worker("w0", policy_version=1)
    assert removed == 3
    assert tree.match_prefix(1, h) == {"w1": 2}
    tree.evict_worker("w1")
    assert tree.active_versions == ()


def test_deep_prompt_iterative_eviction_no_recursion_error():
    tree = VersionedPrefixRadixTree()
    # 1,250 blocks = 20,000 tokens (exceeds default Python recursion limit of 1000)
    h = compute_block_hashes(list(range(20_000)), block_size=16)
    tree.insert("w0", 1, h)
    assert tree.match_prefix(1, h) == {"w0": 1250}
    assert tree.evict_worker("w0", 1) == 1250
    assert tree.active_versions == ()
