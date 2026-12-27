# Toy Map of Where MoE Overlap Schedules Trade Places

A small analytic toy model of one expert-parallel MoE layer that maps which of three generic overlap schedules is fastest across token counts, EP degrees and three made-up hardware profiles, and checks how often a peak-only cost model picks a different schedule.

Inspired by Ding et al., OverlapAdvisor: Modeling and Adapting Computation-Communication Overlap for Distributed MoE Serving (arXiv:2611.11857). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/moe-overlap-crossover-map-1857/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Number of synthetic configurations tested | 4950 |
| Share of configs where sequential is fastest (fraction) | 0.5139 |
| Share of configs where chunked is fastest (fraction) | 0.1283 |
| Share of configs where fused is fastest (fraction) | 0.3578 |
| Largest win share of any schedule (fraction) | 0.5139 |
| Best schedule if one is used everywhere | fused |
| Best fixed schedule, mean slowdown (x) | 1.0765 |
| Best fixed schedule, worst slowdown (x) | 1.5583 |
| Peak-only pick matches full toy model (fraction) | 0.5752 |
| Peak-only pick, mean slowdown (x) | 1.0591 |
| Peak-only pick, worst slowdown (x) | 2.4439 |

- Across 4950 synthetic configurations, no single schedule won everywhere. Sequential was fastest in 0.514 of them, fused in 0.358 and chunked in 0.128.
- The winner shifted with the toy hardware profile. Sequential won 0.606 of configs on the compute-lean profile but only 0.437 on the slow-link profile, where fused rose to 0.404.
- The best single fixed schedule in this toy was fused. Always using it was 1.077x slower on average than the per-config best, and 1.558x slower in the worst case.
- When schedules were picked with all deviation-from-peak terms switched off, the pick matched the full toy model in only 57.5% of configs.
- Those peak-only picks were 1.059x slower on average and up to 2.444x slower in the worst case, within this toy cost model.

## Limits

- This is a closed-form toy cost model run on synthetic shapes and three made-up hardware profiles. It says nothing about real GPUs, real kernels or any published numbers.
- The efficiency terms (GEMM, link, memory and fused bandwidth factors) are invented toy choices, so the win shares depend directly on those choices.
- It does not use the paper's data, code or method, and it is not a test of the paper's claims.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
