# Single veto at the existing burst candidate

Frozen before fitting the veto or reading its measured policy results. This is a separate historical development experiment. It has no effect on the running timed-handback queue. The benchmark, entry, action cap, original trigger threshold/window and success scoring are unchanged. This control asks whether removing low-value expert purchases makes future access useful at an earlier handback. Learning intervention value itself has precedent. [Zhang et al.](https://arxiv.org/html/2606.21399v2)

## Exact offline branches

On each old R path consider its first eligible candidate after at least one returned receiver action. Independently checking all 1,664 tasks, each of 912 such states has identical P/R public action-observation histories, pre-trigger receipt IDs and current receiver-probe ID. On the other 752 tasks P and R have identical calls, paths and outcomes through termination. Accept the burst and execute the complete recorded R path. Veto it once and execute the complete P path without any later opportunity. The controller sees the current public prompt and proposal after paying the receiver probe. It never sees whether either branch subsequently succeeds. This substitution is valid only for a permanent one-time veto at that exact existing candidate. [Independent opportunity and cost calculations](../DEV_REVIEW.md)

## Rosters and fixed learner

The 43 training rooms contain 928 old tasks. Excluding the 96 timing-pilot tasks solely from veto training leaves 832 IDs. Uniformly shuffle those IDs in lexicographic starting order with seed 202612010301, then take 128. Train the first-handback score on the remaining 800 tasks. The earlier 64 trigger-fit tasks divide 7/57 across these roles. Scope the 96-task exclusion to the veto, since the first-handback head includes those 96. All 736 other-room development tasks retain the previous three calibration/assessment bands. The split for the two training stages is by identity within training rooms. [Fixed rosters](ROSTERS.json)

Fit **one** linear ridge model (scikit-learn Ridge, alpha=10, intercept enabled) to the reached candidate states of those 128 allocated tasks. Fit median imputation with missingness flags, zero-variance removal and standard scaling on those examples alone, in that order. Use exactly these 12 scalar public features at the candidate:

1. Original pre-choice S.
2. Exact observation/proposed-action repeat indicator.
3. Original numeric-choice uncertainty.
4. Window actions remaining including the current action, entry+8−current_step.
5. Target currently held, using the declared empty reset and public inventory/action evidence.
6. Original public target object count.
7. Any required cleaning, heating or cooling process (one binary flag).
8. Prior distinct confirmed processed target count, with the original public parser semantics.
9. Currently legal take of the requested target.
10. Current receiver proposal advances the goal under the fixed public feature parser.
11. Steps since last detected public progress (missing when none).
12. Count of detected public progress events.

The target is observed native R success minus observed native P success, less 1/40 times the additional logical expert calls of R versus P on that task. This fixed developer utility trades one net completion against 40 expert calls, the size of a full 40-action all-expert trajectory. It is a design preference, distinct from native scoring or an empirically determined exchange rate. Accept iff the ridge prediction is strictly positive; ties veto. Empty training opportunity set gives an always-veto rule. No threshold, cost weight, penalty, features or seed are selected by the observed comparison. There is no retraining from calibration or assessment labels. Report candidate count, positive/negative/neutral paired native labels, actual accepted/rejected bursts, effects on completions, REF losses, support by room and both role accounts.

## Initial admission, controls and cost

With the fitted veto frozen, derive the new R continuation by the exact branch substitution above. Fit two equally specified full first-handback logistic heads (C=0.1, same public inputs, same training preprocessing as the initial development protocol) on the common 800-task handback-training roster. One targets REF wins lost by immediate P, the other REF wins lost by immediate vetoed R. Use the unchanged training eligibility, held-room folds, marginal/conditionally calibrated 0.5% first-loss ranks, strict inequality, original eligibility and full-workload success and cost. Report own policies, both crossed score orderings and R at the identical P mask. Also show original always-buy R and never-buy P on the same 800-task head-training roster. Prespecified tolerances above 0.5%, if shown, are separate sensitivity findings. Do not rank or select policies on these alternatives.

Charge each learner for the research it requires. For veto-training tasks that reach the first candidate, acquire P and original R to termination and deduplicate common receipts within task. For a task without a candidate, its P path up to window closure suffices; no-entry/pre-release absorbing cases end at their recorded failure/terminal state. For an originally failed common probe, stop screening at that failed probe. No REF end label is required to train this trigger. The new 800-task first-handback learner pays REF plus its selected alternative. The 800-calibration projection similarly charges only the branch used by its already-frozen veto plus REF, followed by single-path deployment. Determine the previous 64-task median trigger fit from P prefixes and charge exactly the calls not already present in that independent strategy's training union. Keep independent P's trigger-free cost. Every task-wise acquisition uses distinct role/receipt identifiers. Physical research spend is zero incremental inference calls for this replay. Report complete expert and receiver bills for 800, 5,000, 10,000 and 20,000 deployments with the same upfront acquisition, break-even where meaningful, and actual raw-branch savings. Compare against fair comparators including original always-buy R and direct minimal REF when relevant.

Interpret a reduction in purchasing alone as a cost change. A mechanism claim additionally needs actual same-mask native rescues and a changed first-handback decision. More completion at lower complete expert cost than learned P, at a declared workload, with consistent room sensitivity and adequate future precision, may justify subsequent independent development. Do not open the separate fresh pool on this replay alone. Timing-pilot transfer, if attempted later, must verify a shared current state/probe between P and R at the later timing candidate and qualify that it uses another previously observed development sample.
