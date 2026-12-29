# ConfHE v5 cached audit

Run from the same Agni checkout that completed v4. The script activates the existing
`confhe-agni` environment. It needs the original v4 binaries and build manifest,
OpenFHE 1.6.1, a C++17 compiler with OpenMP, CMake, and Linux CPU affinity.
It uses the six saved caches, temperatures and scales. It never invokes training,
GPU setup, package installation or a dataset download. The original pytest suite
includes small synthetic CPU tests of the training code.

```bash
bash scripts/run_agni_v5.sh --detach --reps 10
```

Wait for `Started ConfHE v5` before disconnecting. The launcher verifies the caches
and environment in the foreground, then uses `nohup` with all three terminal streams
redirected. The allocation must stay active. Follow `tail -F ~/logs/v5.log` after
reconnecting. The log is appended on each start. A shared lock rejects duplicate runs.
Omit `--detach` for a foreground run. The final step checks the archive and reports
failed scientific gates separately. To repeat just that check, run
`python scripts/audit_v5.py` from the checkout.

The default medical parity study uses all calibration and test examples in seeded
half split 0 of each cache, both alpha values, both error budgets, and both marginal
and Mondrian rules. Use `--native-splits 20` to extend it to every overlapping half
split. CPU work increases substantially. The FP64 experiment always evaluates
20 overlapping splits and five folds with disjoint test sets (`--folds K`).
Set `CONFHE_CACHE` to a different DenseNet results directory if needed. The
ResNet reference remains frozen. A missing or inconsistent cache stops the run.

## Measurements

- Calibration follows v4. The input owner computes signed true-label scores from
  cached logits scaled by the stored temperature and pair scale. OpenFHE evaluates
  encrypted polynomial counts in 12 bisection rounds. Independent groups share
  SIMD blocks, with masked padding and one public midpoint per group per round.
  The audit owner decrypts counts to choose the next midpoint. Class grouping
  and the sizes of the groups are available to this trusted local harness.
- Online, the input owner packs normalized logits. The evaluator subtracts rotated
  slots, applies the asymmetric polynomial and multiplies the factors for each
  patient and candidate. The owner decrypts the products and compares with 0.5.
  Saturated public thresholds always include that label. A second independent
  FP64 controller follows its own search, so a changed branch cannot be hidden
  by reusing the encrypted quantile as the reference.
- This diagnostic intentionally reveals intermediate values to the owner. It
  measures CKKS fidelity, not two-party privacy. The unmodified v4 binaries
  independently repeat the **synthetic** masked CKKS/EMP loopback protocol.
  Its binary warmup and timed fixtures use two explicit, different inputs.
- The real-input harness uses HEStd_128_classic, N=65536, depth 27, a 48-bit
  scaling modulus and 32,768 slots. The 40-bit v4 circuit is unchanged.
  Scores, count errors, quantile differences and product errors have distinct
  units. The score budget uses the sum of the two observed worst score errors.
  Counts have a 0.05 budget and products have a 0.0001 budget. Errors at the
  actual encrypted threshold isolate product arithmetic. End-to-end errors
  also include threshold changes. The smoothed upper bracket can differ from
  the exact rank even when CKKS agrees exactly with FP64. No empirical maximum
  certifies a uniform error bound.
- Each OpenMP wave evaluates one independent ciphertext job per physical core,
  sharing a read-only key set. The existing OpenFHE build can remain serial.
  Scaling uses the same PathMNIST DenseNet split and marginal alpha 0.1 fixture
  at each team size. The single-worker baseline is pinned. Timed online
  inputs are identical to warmup inputs. The local payload is serialized input
  plus public calibration midpoints and serialized result ciphertexts. It excludes
  in-memory probes, process startup and key setup. It does not measure network
  transport. Application bytes in the v4 loopback table include EMP and framing.
  RSS is the process high-water mark including setup. Standard deviation uses
  the population convention, IQR uses interpolated quartiles, p95 uses nearest rank.

## Interpretation

Marginal and class quantiles use the same conservative rank. The smallest eligible
class size is ceil(2/alpha)-1, giving 19 or 39. Below that, the positive count
guard would exceed the available samples. Such labels use the marginal threshold
and lose the class-specific guarantee. The separate include-rare ablation includes
these labels unconditionally and exposes its size cost. Forced nonempty sets add
only the top-1 label to empty sets in a plaintext utility ablation.

UnderCovGap is the maximum positive class shortfall. CovGap is mean absolute
class deviation. Empty, singleton and multi-label rates are distinct. Nonempty
selective accuracy means true-label inclusion among nonempty sets. Top-1 accuracy
on those cases and singleton accuracy are also reported. Inflation is the mean
of within-split size ratios relative to exact Softmax LAC, minus one, in percent.
Class rates pool held-out appearances. Repeated appearances are dependent.

For IID continuous marginal scores and k = ceil((n_cal+1)(1-alpha)), the reference
test hit count is BetaBinomial(n_test,k,n_cal+1-k). A rank above n_cal implies all
hits. The lower-tail diagnostic flags counts strictly below the fifth percentile.
This reference does not imply independent split trials, exact laws for tied scores
or simultaneous conditional guarantees. Gate failures remain visible in reports.

## Outputs and restart

An identical rerun resumes completed evaluation and parity files, protocol cases
and thread configurations under `results/.v5-work/`. Inspect `results/v5_audit.json`
and `results/v5_summary.md`. The archive `~/confhe-v5-results.tar.gz` contains only
these two files and six per-cache JSON tables. No checkpoints, per-example probes,
key material, build manifests, raw transcripts, or logs are packaged. The script
fails on missing inputs or broken execution. A completed study writes the report
even when scientific gates fail.
