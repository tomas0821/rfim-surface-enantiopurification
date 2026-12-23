# Simulation sets

Every set behind the submitted and the revised paper. Realizations are per lattice size; energies in units of J.

| Set | Sizes L | Realizations and parameters |
|---|---|---|
| Breakup, p=1 (exact λ*) | 128, 256, 512, 1024 | 1000/1000/300/100; Gaussian, point kinks (ρ=0.3), steps with ℓ=1,5,10,20,50 along [10], ℓ=20 along [11] (L≤512); pilot L=16–362, 17499 solves |
| Steps and miscut | 128, 256, 512 | 1000/1000/300; J'=J/2,0 at W=8,32; h_0=0.05J (Gaussian); J<0 lines ℓ=5,20,50 along [10] and [11]; all [11] lines stop at L=512 |
| Lines at ρ=0.025 | 128–1024 | 600/400/150/50; ℓ=20, W=32 or q=0.2 |
| Dilution × field (domain criterion) | 128, 256, 512 | 600/400/150; p=1,0.9,0.8,0.7; Gaussian and ℓ=20 lines; 28-point strength grids |
| T=0 response m(H) | 128–1024 | 100 (50 at 1024); H/J in [10^-4,0.3], log grid; Sethna loops for J>0 |
| Finite T, main | 32, 64, 128 | 200; Δ_eff=1.1,1.3; points and ℓ=20 lines; p=1,0.8; 21 temperatures in [1.5,3.31]; 10^5 sweeps |
| Finite T, weak | 32, 64, 128 | 20; Δ_eff=0.5,0.75; points and ℓ=20 lines; p=1; 19 temperatures in [1.75,3.31]; 10^5 sweeps |
| Tempering and integration | 32, 64, 128 | 200 (Δ_eff=1.1,1.3 lines), 20 (weak set); both regions of q; 14–97 replicas, ladders to T=0.8 for the Δ_eff=1.1,1.3 lines at L≥64; 10^5 sweeps (4×10^5 weak points) |
| Above T_c (χ, ee_s(ee_g)) | 64, 128 | 50 (20 for ee_s(ee_g)); T=2.5,3.31; Δ_eff in [0,1.5]; p=1–0.7; 3×10^4 (2×10^4) sweeps |
| T_c(p), dilution only | 16, 32, 64 | 150 (hot starts) or 100 (ordered starts); p=1–0.7; 10^5–2×10^5 sweeps |
| Correlated kink signs (revision), `stage1/correlated_kinks/` | 128, 256, 512 | 1000/1000/300; ℓ = 20, W = 8, q = 0.8; independent, alternating, four steps sharing a pattern, both |
| Tempering and integration of the submitted version, `stage2/results_pt*` | 32, 64, 128, 256 | hot-start runs not restricted; superseded by `stage2/results_wall` for L ≤ 128; the L = 256 runs did not equilibrate and are not used in the revised paper |
