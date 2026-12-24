"""Exact toy model of recurrent KV memory for looped models (Marlin-inspired).

Inspired only by the abstract of arXiv:2612.39723.  Nothing here reproduces
the authors' system or numbers.  The lab defines its own discrete model in
which every quantity is enumerated exactly with ``fractions.Fraction``:

* Entities ``0..n-1`` have rational embeddings on a manifold (line, parabola,
  clustered pairs, or one-hot simplex).
* A relation is a function ``R`` (each entity has exactly one successor).
  A two-hop query asks ``R2[R1[a]]``; the bridge is ``b = R1[a]``.
* After one loop the hidden state is off-manifold: ``h = e_b + shift`` or a
  mixture ``alpha*e_b + (1-alpha)*e_x``.
* A KV slot is readable only when its content lies exactly on the manifold
  (key match); a raw off-manifold slot falls back to the prompt entity.
* Projection = nearest embedding (hard) or soft decoding with rational
  weights ``1/(1+dist2)**p`` followed by nearest embedding.
* Slots either overwrite one register or append with FIFO eviction; the
  prompt slot can be overwritten in place (losing ``a``) or kept separate.
"""

from fractions import Fraction
from itertools import product

F = Fraction


# ---------------------------------------------------------------- embeddings
def line_embeddings(n):
    return [(F(i), F(0)) for i in range(n)]


def parabola_embeddings(n):
    return [(F(i), F(i * i)) for i in range(n)]


def clustered_embeddings(pairs, eps):
    emb = []
    for p in range(pairs):
        emb.append((F(2 * p), F(0)))
        emb.append((F(2 * p) + eps, F(0)))
    return emb


def onehot_embeddings(n):
    return [tuple(F(1) if j == i else F(0) for j in range(n)) for i in range(n)]


def dist2(u, v):
    return sum((a - b) ** 2 for a, b in zip(u, v))


def nearest(emb, h):
    """Nearest embedding index; ties broken by smallest index."""
    return min(range(len(emb)), key=lambda i: (dist2(emb[i], h), i))


def soft_project(emb, h, p=1):
    """Soft decoding: rational weights 1/(1+dist2)**p, weighted mean, nearest."""
    w = [F(1) / (1 + dist2(emb[i], h)) ** p for i in range(len(emb))]
    sw = sum(w)
    dim = len(h)
    proj = tuple(
        sum(w[i] * emb[i][d] for i in range(len(emb))) / sw for d in range(dim)
    )
    return nearest(emb, proj)


def mixture(emb, b, x, alpha):
    return tuple(alpha * emb[b][d] + (1 - alpha) * emb[x][d] for d in range(len(emb[b])))


def shifted(emb, b, shift):
    return tuple(emb[b][d] + shift[d] for d in range(len(emb[b])))


# ------------------------------------------------------------------- census
def all_functions(n):
    return list(product(range(n), repeat=n))


def two_hop_census(n):
    """Exhaustive census over all relation pairs (R1, R2) and prompts a.

    Strategies for the two-hop answer R2[R1[a]] and for the pair query
    (R2[a], R2[R1[a]]) which needs both the prompt and the bridge:
      none         -- no memory: answer from the prompt entity a
      raw_slot     -- slot holds the raw off-manifold hidden state; exact key
                      match fails, so readout falls back to a
      proj_inplace -- projected bridge overwrites the prompt slot; a is lost
      proj_slot    -- projected bridge in a separate slot; a is kept
    Also causal-swap flip rates: swapping the slot content b -> b' (b' != b)
    and swapping the prompt a -> a' with the slot kept.
    """
    tot = 0
    acc = {k: 0 for k in (
        "none", "raw_slot", "proj_inplace", "proj_slot",
        "pair_none", "pair_raw_slot", "pair_proj_inplace", "pair_proj_slot",
    )}
    swap_slot_flip = swap_slot_tot = 0
    swap_prompt_flip = swap_prompt_tot = 0
    swap_prompt_noslot_flip = 0
    for R1 in all_functions(n):
        for R2 in all_functions(n):
            for a in range(n):
                b = R1[a]
                ans = R2[b]
                pair = (R2[a], ans)
                tot += 1
                acc["none"] += R2[a] == ans
                acc["raw_slot"] += R2[a] == ans
                acc["proj_inplace"] += ans == ans
                acc["proj_slot"] += ans == ans
                acc["pair_none"] += (R2[a], R2[a]) == pair
                acc["pair_raw_slot"] += (R2[a], R2[a]) == pair
                acc["pair_proj_inplace"] += (ans, ans) == pair
                acc["pair_proj_slot"] += pair == pair
                for bp in range(n):
                    if bp == b:
                        continue
                    swap_slot_tot += 1
                    swap_slot_flip += R2[bp] != ans
                for ap in range(n):
                    if ap == a:
                        continue
                    swap_prompt_tot += 1
                    # slot kept: answer still R2[b], never flips
                    swap_prompt_noslot_flip += R2[ap] != R2[a]
    out = {k: F(v, tot) for k, v in acc.items()}
    out["swap_slot_flip"] = F(swap_slot_flip, swap_slot_tot)
    out["swap_prompt_flip_with_slot"] = F(swap_prompt_flip, swap_prompt_tot)
    out["swap_prompt_flip_no_slot"] = F(swap_prompt_noslot_flip, swap_prompt_tot)
    out["total"] = tot
    return out


def projection_shift_census(emb, shifts):
    """For each shift vector, how many bridges project back to themselves."""
    rows = []
    for s in shifts:
        ok = sum(nearest(emb, shifted(emb, b, s)) == b for b in range(len(emb)))
        rows.append((s, ok, len(emb)))
    return rows


def two_hop_accuracy_from_projection(n, proj_ok_fraction):
    """Identity: over uniform R2, a wrong bridge still answers right with
    probability 1/n, so accuracy = p + (1-p)/n."""
    return proj_ok_fraction + (1 - proj_ok_fraction) / n


def mixture_census(emb, alphas, powers=(1, 2, 4)):
    """Hard vs soft projection of alpha*e_b + (1-alpha)*e_x, all b != x."""
    rows = []
    n = len(emb)
    for alpha in alphas:
        hard = 0
        soft = {p: 0 for p in powers}
        tot = 0
        for b in range(n):
            for x in range(n):
                if x == b:
                    continue
                tot += 1
                h = mixture(emb, b, x, alpha)
                hard += nearest(emb, h) == b
                for p in powers:
                    soft[p] += soft_project(emb, h, p) == b
        rows.append((alpha, hard, {p: soft[p] for p in powers}, tot))
    return rows


def onehot_noise_census(d):
    """Noise coords in {-s,0,s} (any s>0) added to a one-hot embedding.

    For the simplex, dist2 differences depend only on the sign pattern:
    d_i - d_b = 2*(noise_b - noise_i) in units of s, so the magnitude of
    the noise is irrelevant -- only whether noise_b is the strict maximum.
    Census over all sign patterns and all bridges b.
    """
    tot = ok = 0
    for b in range(d):
        for noise in product((-1, 0, 1), repeat=d):
            emb = onehot_embeddings(d)
            h = tuple(emb[b][j] + noise[j] for j in range(d))  # s = 1 wlog
            tot += 1
            ok += nearest(emb, h) == b
    return F(ok, tot), ok, tot


def drift_chain_census(n, s, length):
    """Markov chain x_{t+1} = R[x_t] on line embeddings, census over all R.

    Projected register: each write is projected, drift resets, exact.
    Raw in-place: hidden state accumulates drift t*s along the axis and is
    decoded by nearest embedding each loop, so errors compound once the
    accumulated drift crosses half the embedding spacing.
    Returns (raw_accuracy, total).  Projected accuracy is identically 1.
    """
    tot = ok = 0
    for R in all_functions(n):
        for a in range(n):
            x = a
            y = a
            for t in range(1, length + 1):
                x = R[x]
                cand = F(R[y]) + t * s
                y = min(range(n), key=lambda i: (abs(F(i) - cand), i))
            tot += 1
            ok += y == x
    return F(ok, tot), tot


def recall_census(n, length, slots, recall_pos):
    """Chain of `length` writes; FIFO keeps the last `slots` intermediates.

    Query asks for the intermediate written at position `recall_pos`
    (0-based among writes).  A hit counts if that entity value is present
    in the kept slots -- revisiting the same entity later also counts,
    which is exactly why accuracy plateaus above the naive bound.
    """
    tot = ok = 0
    for R in all_functions(n):
        for a in range(n):
            chain = [a]
            for _ in range(length):
                chain.append(R[chain[-1]])
            writes = chain[1:]
            kept = writes[-slots:] if slots else []
            tot += 1
            ok += writes[recall_pos] in kept
    return F(ok, tot), tot


def two_bridge_census(n):
    """Query needs both bridges b1=R1[a] and b2=S1[a] under a shared decoder
    R2 (pair answer).  One overwriting slot keeps only b2 and guesses
    b1 := b2; two slots are exact.  Census over R1, S1, R2, a."""
    tot = one = 0
    for R1 in all_functions(n):
        for S1 in all_functions(n):
            for R2 in all_functions(n):
                for a in range(n):
                    tot += 1
                    one += (R2[S1[a]], R2[S1[a]]) == (R2[R1[a]], R2[S1[a]])
    return F(one, tot), tot


def _trees(leaves):
    if leaves == 1:
        yield None
        return
    for i in range(1, leaves):
        for left in _trees(i):
            for right in _trees(leaves - i):
                yield (left, right)


def register_need(tree):
    """Sethi-Ullman register need of a full binary expression tree."""
    if tree is None:
        return 1
    a, b = register_need(tree[0]), register_need(tree[1])
    return a + 1 if a == b else max(a, b)


def tree_slot_census(max_leaves):
    """Distribution of minimum slot counts over all ordered full binary
    trees, by leaf count.  This is the live-range lower bound: fewer slots
    than the register need cannot evaluate the tree without recomputation."""
    rows = []
    for m in range(2, max_leaves + 1):
        dist = {}
        for t in _trees(m):
            r = register_need(t)
            dist[r] = dist.get(r, 0) + 1
        rows.append((m, dist, sum(dist.values())))
    return rows


def speedup(cot_tokens, slots, loop_cost, slot_overhead):
    """Exact cost ratio: CoT decodes `cot_tokens` tokens at unit cost;
    slotted decoding runs slots+1 loops at `loop_cost` each plus per-slot
    attention overhead.  All quantities rational."""
    cot = F(cot_tokens)
    marlin = (slots + 1) * loop_cost + slots * slot_overhead
    return cot / marlin
