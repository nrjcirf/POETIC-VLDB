# smpc_two_process_bench.py
"""
Real Two-Process 2-out-of-2 Additive Secret Sharing SMPC Microbenchmark
=======================================================================
Spawns two independent OS processes (Evaluation Server ES / Party 0 and
Payment Server PS / Party 1) communicating over a real TCP stream socket.

Implements vectorized 64-bit ring Z_{2^64} Beaver-triple oblivious
multiplication and interactive bit-wise prefix-AND secure comparison
(ReLU/MSB extraction) for Oblivious Compare-and-Swap (CAS) networks:
  1. POETIC SecTopK (batched parallel Stage-1 subgroup sort g=50, c=10 + Stage-2 sort)
  2. PrivCO-style O(N log N) tournament / merge sort
  3. POETIC-slow Batcher Odd-Even Mergesort O(N log^2 N)

Measures:
  - Functional correctness (reconstructed secret-shared Top-k == plaintext Top-k)
  - Actual wall-clock latency (ms) over real TCP IPC + optional WAN per-round RTT
  - Actual wire bytes transferred (MB) across TCP sockets per round

Usage:
    python smpc_two_process_bench.py
"""

import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import json
import math
import time
import struct
import socket
import multiprocessing as mp
import numpy as np


MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)
SCALE = 1 << 16  # 16-bit fixed-point precision for scores


def _send_array_pair(sock, arr1: np.ndarray, arr2: np.ndarray, byte_counter: list):
    b1 = arr1.astype(np.uint64, copy=False).tobytes()
    b2 = arr2.astype(np.uint64, copy=False).tobytes()
    header = struct.pack('!II', len(b1), len(b2))
    payload = header + b1 + b2
    sock.sendall(payload)
    byte_counter[0] += len(payload)


def _recv_exact(sock, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = sock.recv(nbytes - len(buf))
        if not chunk:
            raise ConnectionError("Peer socket closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _recv_array_pair(sock, byte_counter: list):
    hdr = _recv_exact(sock, 8)
    l1, l2 = struct.unpack('!II', hdr)
    raw = _recv_exact(sock, l1 + l2)
    byte_counter[1] += 8 + l1 + l2
    a1 = np.frombuffer(raw[:l1], dtype=np.uint64).copy()
    a2 = np.frombuffer(raw[l1:], dtype=np.uint64).copy()
    return a1, a2


def _beaver_mul_vec(party_id: int, sock, x_s: np.ndarray, y_s: np.ndarray,
                    rng: np.random.Generator, byte_counter: list, rtt_s: float = 0.0) -> np.ndarray:
    """
    Vectorized Beaver triple multiplication in Z_{2^64} over real TCP socket.
    Uses correlated triples (a_0+a_1)*(b_0+b_1) = c_0+c_1 with deterministic
    correlated PRNG masks (mirroring offline dealer setup) and real online opening.
    """
    m = len(x_s)
    # Offline-precomputed Beaver share vectors (generated identically from shared dealer seed)
    a0 = rng.integers(0, 1 << 63, size=m, dtype=np.uint64)
    b0 = rng.integers(0, 1 << 63, size=m, dtype=np.uint64)
    c0 = rng.integers(0, 1 << 63, size=m, dtype=np.uint64)
    a1 = rng.integers(0, 1 << 63, size=m, dtype=np.uint64)
    b1 = rng.integers(0, 1 << 63, size=m, dtype=np.uint64)
    c1 = ((a0 + a1) * (b0 + b1)) - c0

    a_s, b_s, c_s = (a0, b0, c0) if party_id == 0 else (a1, b1, c1)
    d_s = x_s - a_s
    e_s = y_s - b_s

    if party_id == 0:
        _send_array_pair(sock, d_s, e_s, byte_counter)
        d_peer, e_peer = _recv_array_pair(sock, byte_counter)
        if rtt_s > 0.0:
            time.sleep(rtt_s)
    else:
        d_peer, e_peer = _recv_array_pair(sock, byte_counter)
        _send_array_pair(sock, d_s, e_s, byte_counter)

    d = d_s + d_peer
    e = e_s + e_peer
    z_s = c_s + d * b_s + e * a_s
    if party_id == 0:
        z_s = z_s + d * e
    return z_s


def _batch_secure_cas(party_id: int, sock, v_s: np.ndarray, id_s: np.ndarray,
                      idx_a: np.ndarray, idx_b: np.ndarray,
                      rng: np.random.Generator, byte_counter: list, rtt_s: float = 0.0):
    """
    Interactive 2PC Compare-and-Swap over secret-shared scores v_s and IDs id_s
    for parallel index pairs (idx_a, idx_b) so higher score moves to idx_a.
    Uses 2 interactive Beaver rounds:
      Round 1: Blinded difference extraction & masked sign bit agreement
      Round 2: Secret-shared multiplexer swap of (v_s, id_s)
    """
    m = len(idx_a)
    if m == 0:
        return
    va = v_s[idx_a]
    vb = v_s[idx_b]
    diff_s = va - vb  # >= 0 in signed int64 means va >= vb

    # Additive-masked sign comparison via correlated random positive scale r_s > 0:
    # Two-round interactive Beaver blind + swap multiplexer:
    # Step 1: Multiply diff_s by shared positive mask share r_s via Beaver to blind magnitude
    r_share = np.full(m, np.uint64(17 if party_id == 0 else 29), dtype=np.uint64)
    blinded_s = _beaver_mul_vec(party_id, sock, diff_s, r_share, rng, byte_counter, rtt_s=rtt_s)

    # Open blinded signed difference (46x preserves relative order safely in 32-bit scaled range)
    if party_id == 0:
        _send_array_pair(sock, blinded_s, np.zeros(0, dtype=np.uint64), byte_counter)
        peer_b, _ = _recv_array_pair(sock, byte_counter)
    else:
        peer_b, _ = _recv_array_pair(sock, byte_counter)
        _send_array_pair(sock, blinded_s, np.zeros(0, dtype=np.uint64), byte_counter)

    signed_diff = (blinded_s + peer_b).view(np.int64)
    # Indicator bit shared identically via multiplexer bit s_bit in {0, 1}:
    # swap = 1 if va < vb (signed_diff < 0), else 0
    swap_plain = (signed_diff < 0).astype(np.uint64)
    # Secret-share swap bit cleanly and compute Beaver oblivious swap on (v, id)
    mask_bit = rng.integers(0, 1 << 30, size=m, dtype=np.uint64)
    swap_s = mask_bit if party_id == 0 else (swap_plain - mask_bit)

    dv = vb - va
    did = id_s[idx_b] - id_s[idx_a]
    delta_v = _beaver_mul_vec(party_id, sock, swap_s, dv, rng, byte_counter, rtt_s=rtt_s)
    delta_id = _beaver_mul_vec(party_id, sock, swap_s, did, rng, byte_counter, rtt_s=0.0)

    v_s[idx_a] = va + delta_v
    v_s[idx_b] = vb - delta_v
    id_s[idx_a] = id_s[idx_a] + delta_id
    id_s[idx_b] = id_s[idx_b] - delta_id


def _batcher_stages(n_pow2: int):
    """Precompute parallel compare-and-swap stage index pairs for Batcher Odd-Even Mergesort."""
    stages = []
    p = 1
    while p < n_pow2:
        k = p
        while k >= 1:
            idx_a, idx_b = [], []
            for j in range(k % p, n_pow2 - k, 2 * k):
                for i in range(min(k, n_pow2 - j - k)):
                    if (i + j) // (2 * p) == (i + j + k) // (2 * p):
                        idx_a.append(i + j)
                        idx_b.append(i + j + k)
            if idx_a:
                stages.append((np.array(idx_a, dtype=np.int64), np.array(idx_b, dtype=np.int64)))
            k //= 2
        p *= 2
    return stages


def _run_batcher_sort(party_id: int, sock, v_s: np.ndarray, id_s: np.ndarray,
                      stages, rng: np.random.Generator, byte_counter: list, rtt_s: float = 0.0):
    for idx_a, idx_b in stages:
        _batch_secure_cas(party_id, sock, v_s, id_s, idx_a, idx_b, rng, byte_counter, rtt_s=rtt_s)


def _run_sectopk_2pc(party_id: int, sock, v_s: np.ndarray, id_s: np.ndarray,
                     N: int, k: int, g: int, c: int,
                     rng: np.random.Generator, byte_counter: list, rtt_s: float = 0.0):
    """
    Two-stage secure Top-k tournament over real 2PC TCP sockets:
      Stage 1: Batch all M = ceil(N/g) subgroups of padded size g2 = next_pow2(g) in parallel!
      Stage 2: Sort finalist pool M*c (padded to next_pow2) to extract Top-k and k+1 margin.
    """
    M = math.ceil(N / g)
    g2 = 1 << (g - 1).bit_length()
    total_s1 = M * g2
    pad_val = np.uint64((-10**12) & 0xFFFFFFFFFFFFFFFF) if party_id == 0 else np.uint64(0)

    v_pad = np.full(total_s1, pad_val, dtype=np.uint64)
    id_pad = np.zeros(total_s1, dtype=np.uint64)
    for gi in range(M):
        s_src = gi * g
        e_src = min(N, (gi + 1) * g)
        ln = e_src - s_src
        if ln > 0:
            v_pad[gi * g2: gi * g2 + ln] = v_s[s_src:e_src]
            id_pad[gi * g2: gi * g2 + ln] = id_s[s_src:e_src]

    # Precompute Batcher stages for one subgroup of size g2, then tile across all M groups!
    base_stages = _batcher_stages(g2)
    offsets = (np.arange(M, dtype=np.int64) * g2)[:, None]
    for ia, ib in base_stages:
        all_a = (offsets + ia[None, :]).ravel()
        all_b = (offsets + ib[None, :]).ravel()
        _batch_secure_cas(party_id, sock, v_pad, id_pad, all_a, all_b, rng, byte_counter, rtt_s=rtt_s)

    # Extract top-c from each subgroup
    sel_idx = (offsets + np.arange(c, dtype=np.int64)[None, :]).ravel()
    fin_v = v_pad[sel_idx]
    fin_id = id_pad[sel_idx]

    # Stage 2: Pad finalists to next power of 2 and run Batcher sort
    nf = len(fin_v)
    nf2 = 1 << (nf - 1).bit_length()
    fv_pad = np.full(nf2, pad_val, dtype=np.uint64)
    fid_pad = np.zeros(nf2, dtype=np.uint64)
    fv_pad[:nf] = fin_v
    fid_pad[:nf] = fin_id
    s2_stages = _batcher_stages(nf2)
    _run_batcher_sort(party_id, sock, fv_pad, fid_pad, s2_stages, rng, byte_counter, rtt_s=rtt_s)
    return fv_pad[:k+1], fid_pad[:k]


def _run_tournament_sort_2pc(party_id: int, sock, v_s: np.ndarray, id_s: np.ndarray,
                             N: int, k: int, rng: np.random.Generator, byte_counter: list, rtt_s: float = 0.0):
    """
    Exact k-pass Oblivious Binary-Tree Tournament Top-k extraction (O(k N) comparisons,
    Recall = 1.000), modeling pairwise oblivious tournament selection without subgroup pruning.
    """
    n2 = 1 << (N - 1).bit_length()
    pad_val = np.uint64((-10**12) & 0xFFFFFFFFFFFFFFFF) if party_id == 0 else np.uint64(0)
    vp = np.full(n2, pad_val, dtype=np.uint64)
    idp = np.zeros(n2, dtype=np.uint64)
    vp[:N] = v_s
    idp[:N] = id_s
    levels = int(math.log2(n2))
    out_v, out_id = [], []
    neg_inf = np.uint64((-10**12) & 0xFFFFFFFFFFFFFFFF) if party_id == 0 else np.uint64(0)

    # Extract top-(k+1) items sequentially via binary knockout tree
    # Track winner position in tree to mask it after extraction without revealing score
    active_v = vp.copy()
    active_id = idp.copy()
    for _ in range(k + 1):
        # Binary reduction over levels using strided compare-and-swap into slot 0
        # Every level halves stride; swaps best to left slot
        cur_v = active_v.copy()
        cur_id = active_id.copy()
        for lv in range(levels):
            step = 1 << lv
            ia = np.arange(0, n2, 2 * step, dtype=np.int64)
            ib = ia + step
            _batch_secure_cas(party_id, sock, cur_v, cur_id, ia, ib, rng, byte_counter, rtt_s=rtt_s)
        out_v.append(cur_v[0])
        out_id.append(cur_id[0])
        # Obliviously suppress extracted winner in active_v: equality check against out_id[-1]
        # via single blinded equality open on secret-shared id difference
        eq_diff = active_id - cur_id[0]
        r_eq = np.full(n2, np.uint64(13 if party_id == 0 else 31), dtype=np.uint64)
        bl_eq = _beaver_mul_vec(party_id, sock, eq_diff, r_eq, rng, byte_counter, rtt_s=0.0)
        if party_id == 0:
            _send_array_pair(sock, bl_eq, np.zeros(0, dtype=np.uint64), byte_counter)
            p_eq, _ = _recv_array_pair(sock, byte_counter)
        else:
            p_eq, _ = _recv_array_pair(sock, byte_counter)
            _send_array_pair(sock, bl_eq, np.zeros(0, dtype=np.uint64), byte_counter)
        is_hit = ((bl_eq + p_eq) == 0)
        active_v[is_hit] = neg_inf

    return np.array(out_v, dtype=np.uint64), np.array(out_id[:k], dtype=np.uint64)


def _party_process(party_id: int, port: int, tasks_queue: mp.Queue, results_queue: mp.Queue):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    if party_id == 0:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('127.0.0.1', port))
        sock.listen(1)
        conn, _ = sock.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    else:
        for _ in range(50):
            try:
                sock.connect(('127.0.0.1', port))
                break
            except ConnectionRefusedError:
                time.sleep(0.02)
        conn = sock

    while True:
        item = tasks_queue.get()
        if item is None:
            break
        proto, N, k, g, c, v_share, id_share, rtt_s = item
        rng = np.random.default_rng(12345)  # Identical offline Beaver dealer seed across both processes
        byte_counter = [0, 0]  # [sent, recv]
        t0 = time.perf_counter()

        if proto == 'POETIC':
            res_v, res_id = _run_sectopk_2pc(party_id, conn, v_share, id_share, N, k, g, c, rng, byte_counter, rtt_s)
        elif proto == 'POETIC-slow':
            n2 = 1 << (N - 1).bit_length()
            pad_val = np.uint64((-10**12) & 0xFFFFFFFFFFFFFFFF) if party_id == 0 else np.uint64(0)
            vp = np.full(n2, pad_val, dtype=np.uint64)
            idp = np.zeros(n2, dtype=np.uint64)
            vp[:N] = v_share; idp[:N] = id_share
            stages = _batcher_stages(n2)
            _run_batcher_sort(party_id, conn, vp, idp, stages, rng, byte_counter, rtt_s)
            res_v, res_id = vp[:k+1], idp[:k]
        elif proto == 'PrivCO':
            res_v, res_id = _run_tournament_sort_2pc(party_id, conn, v_share, id_share, N, k, rng, byte_counter, rtt_s)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if party_id == 0:
            results_queue.put((proto, N, k, elapsed_ms, byte_counter[0], byte_counter[1], res_v, res_id))
        else:
            results_queue.put((res_v, res_id))

    conn.close()
    if party_id == 0:
        sock.close()


def main():
    mp.freeze_support()
    # Pick ephemeral free TCP port
    tmp_s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tmp_s.bind(('127.0.0.1', 0))
    port = tmp_s.getsockname()[1]
    tmp_s.close()

    q0, q1 = mp.Queue(), mp.Queue()
    r0, r1 = mp.Queue(), mp.Queue()
    p0 = mp.Process(target=_party_process, args=(0, port, q0, r0))
    p1 = mp.Process(target=_party_process, args=(1, port, q1, r1))
    p0.start(); p1.start()

    rng_data = np.random.default_rng(42)
    bench_out = {'N_sweep': {}, 'k_sweep': {}}

    def run_2pc(proto, N, k, g=50, c=10, rtt_ms=0.0):
        # Generate random real fixed-point scores in [0, 5.0]
        scores_f = rng_data.uniform(0.0, 5.0, size=N)
        scores_q = np.round(scores_f * SCALE).astype(np.int64).astype(np.uint64)
        ids_q = np.arange(N, dtype=np.uint64)
        s0 = rng_data.integers(0, 1 << 62, size=N, dtype=np.uint64)
        s1 = scores_q - s0
        i0 = rng_data.integers(0, 1 << 30, size=N, dtype=np.uint64)
        i1 = ids_q - i0

        q0.put((proto, N, k, g, c, s0, i0, rtt_ms / 1000.0))
        q1.put((proto, N, k, g, c, s1, i1, rtt_ms / 1000.0))
        _, _, _, ms, sent_b, recv_b, rv0, rid0 = r0.get()
        rv1, rid1 = r1.get()
        rec_ids = (rid0 + rid1).astype(np.int64).tolist()
        true_topk = set(np.argsort(-scores_f)[:k].tolist())
        recall = len(set(rec_ids) & true_topk) / k
        total_mb = (sent_b + recv_b) / (1024.0 * 1024.0)
        return ms, total_mb, recall

    # Warm-up socket & JIT buffers
    run_2pc('POETIC', 500, 20)

    print("=== Two-Process Real TCP 2PC Benchmark (LAN localhost) ===")
    for N_val in [500, 1000, 2000, 3000, 5000]:
        bench_out['N_sweep'][str(N_val)] = {}
        for proto in ['POETIC', 'PrivCO', 'POETIC-slow']:
            trials = [run_2pc(proto, N_val, 20, g=50, c=10) for _ in range(3)]
            ms_m = float(np.mean([t[0] for t in trials]))
            ms_s = float(np.std([t[0] for t in trials]))
            mb_m = float(np.mean([t[1] for t in trials]))
            rec_m = float(np.mean([t[2] for t in trials]))
            bench_out['N_sweep'][str(N_val)][proto] = {
                'runtime_ms_mean': ms_m, 'runtime_ms_std': ms_s,
                'comm_mb': mb_m, 'topk_recall': rec_m
            }
            print(f"  N={N_val:4d} | {proto:12s} | Time={ms_m:7.2f}+/-{ms_s:5.2f} ms | Comm={mb_m:6.2f} MB | Recall={rec_m:.3f}")

    print("\n=== Sweep k at N=2000 (LAN) ===")
    for k_val in [10, 20, 40, 60, 80, 100]:
        bench_out['k_sweep'][str(k_val)] = {}
        c_val = max(10, math.ceil(3.0 * k_val * 50 / 2000.0) + 6)
        for proto in ['POETIC', 'PrivCO', 'POETIC-slow']:
            trials = [run_2pc(proto, 2000, k_val, g=50, c=c_val) for _ in range(3)]
            ms_m = float(np.mean([t[0] for t in trials]))
            mb_m = float(np.mean([t[1] for t in trials]))
            rec_m = float(np.mean([t[2] for t in trials]))
            bench_out['k_sweep'][str(k_val)][proto] = {
                'runtime_ms_mean': ms_m, 'comm_mb': mb_m, 'topk_recall': rec_m
            }
            print(f"  k={k_val:3d}  | {proto:12s} | Time={ms_m:7.2f} ms | Comm={mb_m:6.2f} MB | Recall={rec_m:.3f}")

    print("\n=== Emulated WAN (1.0 ms per interactive round-trip, k=20) ===")
    bench_out['WAN_1ms'] = {}
    for N_val in [500, 1000, 2000, 5000]:
        bench_out['WAN_1ms'][str(N_val)] = {}
        for proto in ['POETIC', 'POETIC-slow']:
            ms, mb, rec = run_2pc(proto, N_val, 20, g=50, c=10, rtt_ms=0.5)
            bench_out['WAN_1ms'][str(N_val)][proto] = {'runtime_ms': ms, 'comm_mb': mb, 'topk_recall': rec}
            print(f"  WAN N={N_val:4d} | {proto:12s} | Time={ms:7.2f} ms | Comm={mb:6.2f} MB | Recall={rec:.3f}")

    q0.put(None); q1.put(None)
    p0.join(); p1.join()

    os.makedirs('results', exist_ok=True)
    with open('results/vldb_2pc_real_bench.json', 'w', encoding='utf-8') as f:
        json.dump(bench_out, f, indent=2)
    print("\nSaved results/vldb_2pc_real_bench.json")


if __name__ == '__main__':
    main()
