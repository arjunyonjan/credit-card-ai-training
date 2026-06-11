# 10 Core Concepts

1. **Default** — Not paying credit card bill. Like borrowing a toy and never returning it.

2. **Features (X)** — Clues to predict with. 24 clues per person (age, payment history, etc.).

3. **Target (y)** — What we predict: will they default? 1=yes, 0=no.

4. **AUC** — Quality score (0.5=random, 1=perfect). Measures how well model separates defaulters from non.

5. **Scaling** — Make all numbers same range (like converting rupees & dollars to same currency).

6. **MLP** — Artificial brain. Input → hidden layers → output. Like calculators stacked in a row.

7. **Epoch** — One full round of training on all data. Like reading textbook once cover to cover.

8. **Overfitting** — Memorizing instead of learning. Scores 99% on practice, 70% on real test.

9. **MLflow** — Experiment diary. Logs every model run so you can compare and pick best.

10. **Dropout** — During practice, teacher randomly covers some notes so you actually learn the subject, not just memorize answers. Prevents overfitting.

11. **Weight Initialization** — Setting starting numbers before training. Too big → explode (NaN). Too small → vanish (zero). Zero → every neuron learns same thing (symmetry). Like guessing a number — start with 1,000,000 when answer is 7 → never get there. Start reasonable → find fast.

12. **Xavier Init** — Good for tanh/sigmoid. Draws weights from uniform(-√6/√(in+out), √6/√(in+out)). Keeps variance balanced between layer input and output.

13. **He Init** — Good for ReLU. Normal(0, √(2/in)). Accounts for ReLU killing half the neurons, so doubles the variance to compensate.

14. **BatchNorm** — Normalizes each batch internally. Makes network less sensitive to weight init — all three inits hit same ~81% accuracy in our experiment because BatchNorm washed out the differences.
