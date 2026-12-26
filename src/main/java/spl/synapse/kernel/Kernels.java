package spl.synapse.kernel;

import spl.synapse.Activation;
import memory.SharedMatrix;
import memory.SharedVector;

public final class Kernels {
    private static final int BLOCK = 32;

    private Kernels() {
    }

    public static UnitRange linear(SharedMatrix a, SharedMatrix w, SharedMatrix b, SharedMatrix z) {
        return (first, last) -> {
            int inCols = a.cols();
            int outCols = w.cols();

            SharedVector biasRow = b.get(0);
            SharedVector[] wRows = new SharedVector[inCols];
            for (int k = 0; k < inCols; k++) {
                wRows[k] = w.get(k);
            }

            for (int r = first; r <= last; r++) {
                SharedVector aRow = a.get(r);
                SharedVector zRow = z.get(r);

                for (int j = 0; j < outCols; j++) {
                    double sum = 0.0;
                    for (int k = 0; k < inCols; k++) {
                        sum += aRow.get(k) * wRows[k].get(j);
                    }
                    sum += biasRow.get(j);
                    if (!Double.isFinite(sum))
                        throw new ArithmeticException();
                    zRow.set(j, sum);
                }
            }
        };
    }

    public static UnitRange activate(SharedMatrix z, SharedMatrix a, Activation f, int[] argmax) {
        return (first, last) -> {
            int cols = z.cols();

            for (int r = first; r <= last; r++) {
                SharedVector zRow = z.get(r);
                SharedVector aRow = a.get(r);

                if (f.isElementwise()) {
                    for (int c = 0; c < cols; c++) {

                        if (!Double.isFinite(f.apply(zRow.get(c))))
                            throw new ArithmeticException();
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

                        if (!Double.isFinite(outVals[c]))
                            throw new ArithmeticException();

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
            }
        };
    }

    // offset = the starting point of the current minibatch
    public static UnitRange loss(SharedMatrix z, int[] labels, int offset, SharedMatrix losses) {
        return (first, last) -> {
            for (int r = first; r <= last; r++) {
                SharedVector rowVector = z.get(r);
                SharedVector lossRow = losses.get(r);

                double max = rowMax(rowVector);
                double sumExp = sumExp(rowVector, max);
                int targetClass = labels[offset + r];
                double exampleLoss = (max + StrictMath.log(sumExp)) - rowVector.get(targetClass);

                if (!Double.isFinite(exampleLoss))
                    throw new ArithmeticException();

                lossRow.set(0, exampleLoss);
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
                SharedVector pRow = p.get(i);
                SharedVector gRow = g.get(i);
                int target = labels[offset + i];

                for (int j = 0; j < p.cols(); j++) {
                    double P = pRow.get(j);
                    double Y = (target == j) ? 1.0 : 0.0;

                    if (!Double.isFinite((1.0 / B) * (P - Y)))
                        throw new ArithmeticException();

                    gRow.set(j, (1.0 / B) * (P - Y));
                }
            }
        };
    }

    // dW_l = A^T_{l-1} G_l
    public static UnitRange wgrad(SharedMatrix aPrev, SharedMatrix g, SharedMatrix dW) {
        return (first, last) -> {
            int P = g.length();
            SharedVector[] aRows = new SharedVector[P];
            SharedVector[] gRows = new SharedVector[P];
            for (int i = 0; i < P; i++) {
                aRows[i] = aPrev.get(i);
                gRows[i] = g.get(i);
            }

            for (int r = first; r <= last; r++) {
                SharedVector dWRow = dW.get(r);
                for (int j = 0; j < dW.cols(); j++) {
                    double sum = 0.0;
                    for (int i = 0; i < P; i++) {
                        sum += aRows[i].get(r) * gRows[i].get(j);
                    }

                    if (!Double.isFinite(sum))
                        throw new ArithmeticException();

                    dWRow.set(j, sum);
                }
            }
        };
    }

    // ceil(B/32) blocks; column sums of each block of 32 rows of G_l
    public static UnitRange bgradPartial(SharedMatrix g, SharedMatrix blocks) {
        return (first, last) -> {
            int B = g.length();
            int cols = g.cols();
            for (int b = first; b <= last; b++) {
                int rowStart = b * BLOCK;
                int rowEnd = Math.min(B, rowStart + BLOCK);
                SharedVector blockRow = blocks.get(b);

                for (int j = 0; j < cols; j++) {
                    double sum = 0.0;
                    for (int i = rowStart; i < rowEnd; i++) {
                        sum += g.get(i).get(j);
                    }

                    if (!Double.isFinite(sum))
                        throw new ArithmeticException();

                    blockRow.set(j, sum);
                }
            }
        };
    }

    // d columns db_l: the sum of the block sums
    public static UnitRange bgradCombine(SharedMatrix blocks, SharedMatrix db) {
        return (first, last) -> {
            int numBlocks = blocks.length();
            SharedVector dbRow = db.get(0);

            for (int j = first; j <= last; j++) {
                double sum = 0.0;
                for (int b = 0; b < numBlocks; b++) {
                    sum += blocks.get(b).get(j);
                }

                if (!Double.isFinite(sum))
                    throw new ArithmeticException();

                dbRow.set(j, sum);
            }
        };
    }

    // G_{l-1} = (G_l * W^T_l) o f'_{l-1}
    public static UnitRange backprop(SharedMatrix g, SharedMatrix w, SharedMatrix zPrev,
            SharedMatrix aPrev, Activation fPrev, SharedMatrix gPrev) {
        return (first, last) -> {
            for (int r = first; r <= last; r++) {
                SharedVector gRow = g.get(r);
                SharedVector zPrevRow = zPrev.get(r);
                SharedVector aPrevRow = aPrev.get(r);
                SharedVector gPrevRow = gPrev.get(r);

                for (int j = 0; j < gPrev.cols(); j++) {
                    double sum = 0.0;
                    for (int i = 0; i < w.cols(); i++) {
                        sum += gRow.get(i) * w.get(j).get(i);
                    }
                    double derivative = fPrev.derivative(zPrevRow.get(j), aPrevRow.get(j));

                    if (!Double.isFinite(sum * derivative))
                        throw new ArithmeticException();

                    gPrevRow.set(j, sum * derivative);
                }
            }
        };
    }

    // p + 1 rows; units 0..p-1 update W_l, unit p updates b_l
    public static UnitRange update(SharedMatrix w, SharedMatrix b, SharedMatrix dW, SharedMatrix db,
            double learningRate) {
        return (first, last) -> {
            int p = w.length();
            for (int r = first; r <= last; r++) {
                if (r < p) {
                    SharedVector wRow = w.get(r);
                    SharedVector dWRow = dW.get(r);
                    for (int j = 0; j < w.cols(); j++) {
                        double newVal = wRow.get(j) - learningRate * dWRow.get(j);
                        if (!Double.isFinite(newVal)) {
                            throw new ArithmeticException();
                        }
                        wRow.set(j, newVal);
                    }
                } else {
                    SharedVector bRow = b.get(0);
                    SharedVector dbRow = db.get(0);
                    for (int j = 0; j < w.cols(); j++) {
                        double newVal = bRow.get(j) - learningRate * dbRow.get(j);

                        if (!Double.isFinite(newVal)) {
                            throw new ArithmeticException();
                        }

                        bRow.set(j, newVal);
                    }
                }
            }
        };
    }

    // ceil(N/32) blocks; sum of each block of 32 losses of the epoch
    public static UnitRange lossPartial(SharedMatrix losses, SharedMatrix blocks) {
        return (first, last) -> {
            int N = losses.length();
            for (int b = first; b <= last; b++) {
                int rowStart = b * BLOCK;
                int rowEnd = Math.min(N, rowStart + BLOCK);
                SharedVector blockRow = blocks.get(b);

                double sum = 0.0;
                for (int i = rowStart; i < rowEnd; i++) {
                    sum += losses.get(i).get(0);
                }
                if (!Double.isFinite(sum))
                    throw new ArithmeticException();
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
                sum += blocks.get(b).get(0);
            }
            sum /= numExamples;

            if (!Double.isFinite(sum)) {
                throw new ArithmeticException();
            }

            epochLossRow.set(0, sum);
        };
    }
}
