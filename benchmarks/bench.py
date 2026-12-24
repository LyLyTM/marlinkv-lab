"""Benchmark census tables for marlinkv-lab (exact Fractions throughout)."""

from fractions import Fraction as F

from marlinkvlab.core import (
    clustered_embeddings,
    drift_chain_census,
    line_embeddings,
    mixture_census,
    onehot_noise_census,
    parabola_embeddings,
    projection_shift_census,
    recall_census,
    speedup,
    tree_slot_census,
    two_bridge_census,
    two_hop_accuracy_from_projection,
    two_hop_census,
)


def pct(fr):
    return f"{float(fr) * 100:.2f}%"


def main():
    print("== 1. Two-hop census n=4 (all R1,R2,a) + pair query + causal swap ==")
    c = two_hop_census(4)
    print("total", c["total"])
    for k in ("none", "raw_slot", "proj_inplace", "proj_slot",
              "pair_none", "pair_raw_slot", "pair_proj_inplace", "pair_proj_slot",
              "swap_slot_flip", "swap_prompt_flip_with_slot",
              "swap_prompt_flip_no_slot"):
        print(f"  {k}: {c[k]} = {pct(c[k])}")

    print("== 2. Projection vs shift s (shift vector (s,s)), 6 entities ==")
    for name, emb in (("line", line_embeddings(6)),
                      ("parabola", parabola_embeddings(6))):
        for s in (F(1, 4), F(1, 2), F(3, 4), F(1), F(3, 2), F(2), F(3)):
            _, ok, tot = projection_shift_census(emb, [(s, s)])[0]
            acc = two_hop_accuracy_from_projection(6, F(ok, tot))
            print(f"  {name} s={s}: proj {ok}/{tot}, two-hop acc {acc} = {pct(acc)}")

    print("== 3. Mixture alpha*e_b+(1-alpha)*e_x: hard vs soft projection ==")
    for name, emb in (("line5", line_embeddings(5)),
                      ("parabola5", parabola_embeddings(5))):
        for alpha, hard, soft, tot in mixture_census(
                emb, [F(1, 4), F(2, 5), F(1, 2), F(3, 5), F(3, 4), F(9, 10)]):
            print(f"  {name} alpha={alpha}: hard {hard}/{tot}, "
                  + ", ".join(f"soft p={p} {soft[p]}/{tot}" for p in sorted(soft)))

    print("== 4. One-hot simplex noise sign-pattern census ==")
    for d in (2, 3, 4, 6, 8):
        fr, ok, tot = onehot_noise_census(d)
        print(f"  d={d}: proj correct {ok}/{tot} = {fr} = {pct(fr)}")

    print("== 5. Drift accumulation on Markov chains n=5 (projected = 100%) ==")
    for s in (F(1, 16), F(1, 8), F(1, 4)):
        for length in (2, 4, 6, 8, 12, 20):
            acc, tot = drift_chain_census(5, s, length)
            print(f"  s={s} L={length}: raw acc {acc} = {pct(acc)} (n={tot})")

    print("== 6. Recall of an earlier intermediate, FIFO slots, n=4 ==")
    for length in (4, 6, 8):
        for slots in (1, 2, 3, 4):
            row = []
            for j in (0, length // 2, length - 1):
                acc, _ = recall_census(4, length, slots, j)
                row.append(f"j={j}: {acc} ({pct(acc)})")
            print(f"  L={length} slots={slots}: " + "; ".join(row))

    print("== 7. Two bridges, one overwriting slot vs two slots, n=3 ==")
    acc, tot = two_bridge_census(3)
    print(f"  one slot pair acc {acc} = {pct(acc)} (n={tot}); two slots 100%")

    print("== 8. Minimum slots = Sethi-Ullman register need, tree census ==")
    for m, dist, tot in tree_slot_census(8):
        le1 = F(dist.get(1, 0), tot)
        le2 = F(dist.get(1, 0) + dist.get(2, 0), tot)
        print(f"  leaves={m}: dist={dict(sorted(dist.items()))} total={tot} "
              f"<=1 slot {pct(le1)}, <=2 slots {pct(le2)}")

    print("== 9. Clustered embeddings: projection merges close pairs ==")
    for eps in (F(1, 8), F(1, 4), F(1, 2)):
        emb = clustered_embeddings(3, eps)
        for s in (F(1, 16), F(1, 8), F(1, 4), F(1, 2)):
            _, ok, tot = projection_shift_census(emb, [(s, F(0))])[0]
            acc = two_hop_accuracy_from_projection(6, F(ok, tot))
            print(f"  eps={eps} s={s}: proj {ok}/{tot}, two-hop acc {pct(acc)}")

    print("== 10. Cost: 24-token CoT vs slotted loops (exact ratios) ==")
    for slots in (1, 2, 4, 8):
        for loop_cost in (F(1, 2), F(3, 4), F(1)):
            sp = speedup(24, slots, loop_cost, F(1, 20))
            print(f"  slots={slots} loop_cost={loop_cost}: speedup {sp} = {float(sp):.2f}x")


if __name__ == "__main__":
    main()
