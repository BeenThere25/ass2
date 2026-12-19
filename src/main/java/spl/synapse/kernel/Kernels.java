package spl.synapse.kernel;

import spl.synapse.Activation;
import memory.SharedMatrix;
import memory.SharedVector;

public final class Kernels {
    public static final int BLOCK = 32;

    private Kernels() {

    }

    // All arithmetic is performed by kernels. A kernel is a type of computation,
    // and every execution
    // of a kernel is one batch of tasks submitted to the thread pool. Each batch is
    // divided into units
    // (rows, blocks or columns, depending on the kernel), and every task computes a
    // contiguous range of
    // units. Table 4 lists the kernels; B is the number of examples in the current
    // batch, and layer ℓ has
    // Wℓ ∈ R
    // p×d

    public static UnitRange linear(SharedMatrix a, SharedMatrix w, SharedMatrix b, SharedMatrix z) {
        return (first, last) -> {
            int inCols = a.cols();
            int outCols = w.cols();

            SharedVector biasRow = b.get(0);
            biasRow.readLock();
            try {
                for (int r = first; r <= last; r++) {
                    SharedVector aRow = a.get(r);
                    SharedVector zRow = z.get(r);

                    aRow.readLock();
                    try {
                        for (int j = 0; j < outCols; j++) {
                            double sum = biasRow.get(j);
                            for (int k = 0; k < inCols; k++) {
                                w.get(k).readLock();
                                try {
                                    sum += aRow.get(k) * w.get(k).get(j);
                                } finally {
                                    w.get(k).readUnlock();
                                }
                            }
                            zRow.set(j, sum);
                        }
                    } finally {
                        aRow.readUnlock();
                    }
                }
            } finally {
                biasRow.readUnlock();
            }
        };
    }

    public static UnitRange activate(SharedMatrix z, SharedMatrix a, Activation f, int[] argmax) {
        if (f == null) {
            throw new IllegalArgumentException("Activation cannot be null");
        }

        return (first, last) -> {
            int cols = z.cols();

            for (int r = first; r <= last; r++) {
                SharedVector zRow = z.get(r);
                SharedVector aRow = a.get(r);

                zRow.readLock();
                try {
                    if (f.isElementwise()) {
                        for (int c = 0; c < cols; c++) {
                            aRow.set(c, f.apply(zRow.get(c)));
                        }
                    } else {
                        double[] zVals = new double[cols];
                        double[] outVals = new double[cols];
                        for (int c = 0; c < cols; c++) {
                            zVals[c] = zRow.get(c);
                        }
                        Activation.softmaxRow(zVals, outVals);
                        for (int c = 0; c < cols; c++) {
                            aRow.set(c, outVals[c]);
                        }
                    }

                    if (argmax != null) {
                        int bestIdx = 0;
                        double bestVal = aRow.get(0);
                        for (int c = 1; c < cols; c++) {
                            double val = aRow.get(c);
                            if (val > bestVal) {
                                bestVal = val;
                                bestIdx = c;
                            }
                        }
                        argmax[r] = bestIdx;
                    }
                } finally {
                    zRow.readUnlock();
                }
            }
        };
    }

    public static UnitRange loss(SharedMatrix z, int[] labels, int offset, SharedMatrix losses) {
        return (first, last) -> {
            for (int r = first; r <= last; r++) {
                SharedVector rowVector = z.get(r);
                rowVector.readLock(); // TODO: probably not necessary
                try {
                    double max = rowMax(rowVector);
                    double sumExp = sumExp(rowVector, max);

                    int targetClass = labels[offset + r];
                    // double targetLogit = ;
                    double exampleLoss = (max + StrictMath.log(sumExp)) - rowVector.get(targetClass);

                    // TODO: this probably has something to do with E8
                    if (!Double.isFinite(exampleLoss)) {
                        throw new IllegalStateException("Non-finite loss at row " + r);
                    }

                    losses.get(r).set(0, exampleLoss);
                } finally {
                    rowVector.readUnlock(); // TODO: probably not necessary
                }
            }
        };
    }

    private static double rowMax(SharedVector row) {
        double maxVal = Double.NEGATIVE_INFINITY;
        for (int c = 0; c < row.length(); c++) {
            double val = row.get(c);
            if (val > maxVal) {
                maxVal = val;
            }
        }

        return maxVal;
    }

    private static double sumExp(SharedVector row, double max) {
        double sumExp = 0.0;
        for (int c = 0; c < row.length(); c++) {
            double val = row.get(c);
            sumExp += StrictMath.exp(val - max);
        }

        return sumExp;
    }

    public static UnitRange outgrad(SharedMatrix p, int[] labels, int offset, SharedMatrix g) {
        return (first, last) -> {
            int B = p.length();
            for (int i = first; i <= last; i++) {
                for (int j = 0; j < p.cols(); j++) {
                    double P = p.get(i).get(j);
                    double Y = (labels[offset + i] == j) ? 1.0 : 0.0;
                    g.get(i).set(j, 1.0 / B * (P - Y));
                }
            }
        };
    }

    // dWℓ = A^T_{ℓ−1}Gℓ
    // zij =sum_k(x_{ik}*w_{kj})
    public static UnitRange wgrad(SharedMatrix aPrev, SharedMatrix g, SharedMatrix dW) {
        return (first, last) -> {
            int B = g.length();
            for (int r = first; r <= last; r++) {
                SharedVector dWRow = dW.get(r);
                for (int j = 0; j < dW.cols(); j++) {
                    double sum = 0.0;
                    for (int i = 0; i < B; i++) {
                        sum += aPrev.get(i).get(r) * g.get(i).get(j);
                    }
                    dWRow.set(j, sum);
                }
            }
        };
    }

    // ⌈B/32⌉ blocks ; column sums of each block of 32 rows of Gℓ
    public static UnitRange bgradPartial(SharedMatrix g, SharedMatrix blocks) {
        return (first, last) -> {
            int B = g.length();
            int cols = g.cols();
            for (int b = first; b <= last; b++) {
                int rowStart = b * 32;
                int rowEnd = Math.min(B, rowStart + 32);
                SharedVector blockRow = blocks.get(b);
                for (int j = 0; j < cols; j++) { // calc sum of col
                    double sum = 0.0;
                    for (int i = rowStart; i < rowEnd; i++) {
                        sum += g.get(i).get(j);
                    }
                    blockRow.set(j, sum);
                }
            }
        };
    }

    // d columns dbℓ: the sum of the block sums
    public static UnitRange bgradCombine(SharedMatrix blocks, SharedMatrix db) {
        return (first, last) -> {
            int numBlocks = blocks.length();
            SharedVector dbRow = db.get(0);
            for (int j = first; j <= last; j++) {
                double sum = 0.0;
                for (int b = 0; b < numBlocks; b++) {
                    // sum of all partial sums (bgradPartial) in col j
                    sum += blocks.get(b).get(j);
                }
                dbRow.set(j, sum);
            }
        };
    }

    // G_{ℓ−1} = (G_ℓ*W^T_ℓ) ◦ f′_{ℓ−1}
    public static UnitRange backprop(SharedMatrix g, SharedMatrix w, SharedMatrix zPrev,
            SharedMatrix aPrev, Activation fPrev, SharedMatrix gPrev) {
        return (first, last) -> {
            for (int r = first; r <= last; r++) {
                for (int j = 0; j < gPrev.cols(); j++) {
                    double sum = 0.0;
                    SharedVector gRow = g.get(r);
                    SharedVector gPrevRow = gPrev.get(r);
                    for (int i = 0; i < w.cols(); i++) {
                        sum += gRow.get(i) * w.get(j).get(i);
                    }

                    double derivative = fPrev.derivative(zPrev.get(r).get(j), aPrev.get(r).get(j));
                    gPrevRow.set(j, sum * derivative);
                }
            }
        };
    }

    // p + 1 rows ; units 0, . . . , p − 1 update the rows of Wℓ; unit p updates bℓ
    // Wℓ ← Wℓ − η dWℓ, bℓ ← bℓ − η db
    public static UnitRange update(SharedMatrix w, SharedMatrix b, SharedMatrix dW, SharedMatrix db,
            double learningRate) {
        return (first, last) -> {
            int p = w.length();
            for (int r = first; r <= last; r++) {
                for (int j = 0; j < w.cols(); j++) {
                    if (r < p) {
                        double newVal = w.get(r).get(j) - learningRate * dW.get(r).get(j);
                        w.get(r).set(j, newVal);
                    } else {
                        double newVal = b.get(0).get(j) - learningRate * db.get(0).get(j);
                        b.get(0).set(j, newVal);
                    }
                }
            }
        };
    }

    // ⌈N/32⌉ blocks the sum of each block of 32 losses of the epoch
    public static UnitRange lossPartial(SharedMatrix losses, SharedMatrix blocks) {
        return (first, last) -> {
            int N = losses.length();
            for (int b = first; b <= last; b++) {
                int rowStart = b * 32;
                int rowEnd = Math.min(N, rowStart + 32);
                SharedVector blockRow = blocks.get(b);
                double sum = 0.0;
                for (int i = rowStart; i < rowEnd; i++) {
                    sum += losses.get(i).get(0);
                }
                blockRow.set(0, sum);
            }
        };
    }

    // the epoch loss: the sum of the block sums, divided by N
    public static UnitRange lossCombine(SharedMatrix blocks, int numExamples, SharedMatrix epochLoss) {
        return (first, last) -> {
            int numBlocks = blocks.length();
            SharedVector epochLossRow = epochLoss.get(0);
            double sum = 0.0;
            for (int b = 0; b < numBlocks; b++) {
                // sum of all partial sums (lossPartial) in col j
                sum += blocks.get(b).get(0);
            }
            sum /= numExamples;
            epochLossRow.set(0, sum);
        };
    }
}
