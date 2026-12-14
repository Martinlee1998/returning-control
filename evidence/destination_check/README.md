# Checking the destination before returning control

This package extends the numerical replay for the earlier progress study. Keep its `ledger.npz` and `replay.py` together. Run the following command from this directory with Python and NumPy.

```sh
python -B replay.py --base ../progress_return --output results.json
```

Use the path to the earlier progress directory for `--base`. The script also recognizes the original project layout. It makes no network or model calls. The file `ground.npz` contains anonymous numeric additions. The earlier ledger supplies all 577 calibration rows and four development samples. The full addition supplies the new sample. A development-only export omits it.

## Trial populations

| JSON key | Trials | Role in this comparison |
|---|---:|---|
| cal | 577 | Common calibration data used to fit each cutoff |
| test_a | 589 | Earlier development games |
| test_b | 575 | Earlier development games |
| reserve | 303 | Earlier validation games |
| extension | 583 | Previously evaluated native PDDL extension |
| language | 291 | First human instructions on previously registered games |

The four development samples informed the design. Only `language` is the prospective comparison here. It tests transfer in the wording of instructions. The original game identities appeared in earlier studies. Room numbers preserve within-sample grouping and ordering. The language sample uses its own anonymous room numbering.

## Reconstruction

The interpreter selection and first or twentieth command offers come from the prior replay format. In the new check, only a short-interpreter proposal on the progress schedule can be vetoed. The `cues` value is −1 when this check is inapplicable. Otherwise its three bits indicate a parsed program (1), an inspection task (2) and the destination type among the public reset navigation commands (4). A proposal needs a program and either an inspection or a matching destination. A veto keeps the reference trajectory and still charges the requested interpretation. The stored veto mask serves only to verify this reconstruction.

The script first applies the same check to calibration. It orders the 511 actionable opportunities by loss key and uses the second loss as the strict cutoff. A missing second loss yields an infinite cutoff. All paths use the native win flag within 40 commands. Numerical replay starts from the recorded branch outcomes. It does not re-execute the simulator or parse the original language.

## Reading the output

Each entry in `splits` has the following fields.

- `policies` gives completions, gained and lost reference wins, eligible opportunities, eligible reference successes, observed marginal and conditional rates, released tasks and deployment resources. The nominal 0.5% criterion uses the marginal denominator, including opportunities that retained the reference policy.
- `vetoed` and `cal_vetoed` count rejected short proposals before cutoff filtering. The group `veto/yes` isolates affected tasks. Comparing with `ADAPTIVE/progress` includes any effect of recalibrating the cutoff on other tasks as well.
- `lifecycle` reports each method's calibration bill and the sum of calibration and deployment. Both accounts pay for all calibration reference trajectories. Exhaustive acquisition examines every eligible task. Ordered acquisition examines reference successes by ascending score until the second loss, using roster order to break ties. Additional simulator actions count only the suffix. The field `with_reset_actions` also charges replay of its prefix. Dollar estimates use billionths of a US dollar, and CPU times use nanoseconds. Each sample keeps its own recorded duration of the calibration checks.
- `comparisons` reports grounded minus each comparator. The first comparison uses the full interpreter with broad plural cues. The others include the full interpreter with progress and progress_all, the compact interpreter, and the prior adaptive rule. Each comparison gives paired wins and losses, room effects, a leave-one-room-out range, calibration and complete cost differences, and paired intervals. The 5,000 bootstrap draws use seed 20261214, resample whole rooms and hold calibration fixed.
- `observed_joint` requires the lower bound of the primary paired completion interval to exceed zero and the observed marginal loss to meet the nominal target. The separately itemized resource differences determine whether the gain also saved resources.

The replay checks the archived vetoes, selected trials, threshold, counts, complete resource totals, paired differences and room intervals against separately stored numerical receipts. It retains each original comparison even when the proposed rule loses.

The `retrospective` section illustrates a single calibration across all five samples. Calibration time comes from the language run. The 2,341 deployments include four samples that informed development, so this arithmetic describes cost reuse. The independent language comparison is the 291-row `language` split.
