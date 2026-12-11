# Experiments

What each experiment in `scores.json` / `scores_train.json` / `scores_test.json` is meant to
establish. Method-agnostic: any adaptation strategy (or none) is scored the same way. All four
experiments are computed from one set of runs of each method on the same corrupted streams;
the evaluator runs the methods itself and charges their latency from the compute they perform
(see `briefing/evaluation.md`).

## offline_accuracy

Classification accuracy on severely corrupted ImageNet images when time does not matter: the
stream waits for every update. This is the conventional ranking that the time-contingent
experiments are compared against. It is also the experiment that shows how much accuracy
adaptation can buy at all, i.e. the headroom a method could try to keep under time pressure.

## discrete_utility_100

Value delivered to a fully saturated stream with hard deadlines: batches arrive as fast as a
non-adaptive model can process them, a busy pipeline skips batches, and skipped batches are
worth nothing. A method only scores well if it is both accurate and keeps up with the stream.

## continuous_utility_T50

Value delivered to an interactive user who sends the next batch as soon as the previous answer
arrives and whose tolerance halves at a 50 ms wait. Every batch is answered, but late answers
are discounted, including waits caused by work a method does after answering.

## amortised_utility_B1

Value delivered when a deployment allows a fixed, small total amount of extra computation
(1 s above standard inference) over the whole stream. Once the allowance is spent, the system
must keep serving with whatever state it has reached, at standard-inference cost. It measures
whether the extra computation buys gains that last after it stops.

The diagnostic metrics (coefficient 0) in each experiment decompose the primary metric
(served fraction, responsiveness, adapted fraction, accuracy before/after the budget runs out);
they are reported for analysis and do not enter the ranking.
