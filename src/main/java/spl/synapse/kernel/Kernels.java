package spl.synapse.kernel;

import spl.synapse.Activation;
import memory.SharedMatrix;
import memory.SharedVector;

public final class Kernels {
    public static final int BLOCK = 32;

    private Kernels() {
        
    }

    public static UnitRange linear(SharedMatrix a, SharedMatrix w, SharedMatrix b, SharedMatrix z) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange activate(SharedMatrix z, SharedMatrix a, Activation f, int[] argmax) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange loss(SharedMatrix z, int[] labels, int offset, SharedMatrix losses) {
        return (first, last) -> {
            int numCols = z.cols();

            for (int r = first; r < last; r++) {
                SharedVector rowVector = z.get(r);
                rowVector.readLock();
                try {
                    double maxVal = Double.NEGATIVE_INFINITY;
                    for (int c = 0; c < numCols; c++) {
                        double val = rowVector.get(c);
                        if (val > maxVal) {
                            maxVal = val;
                        }
                    }

                    double sumExp = 0.0;
                    for (int c = 0; c < numCols; c++) {
                        double val = rowVector.get(c);
                        sumExp += StrictMath.exp(val - maxVal);
                    }

                    int targetClass = labels[offset + r];
                    double targetLogit = rowVector.get(targetClass);
                    double sampleLoss = (maxVal + StrictMath.log(sumExp)) - targetLogit;

                    if (!Double.isFinite(sampleLoss)) {
                        throw new IllegalStateException("Non-finite loss at row " + r);
                    }

                    losses.get(r).set(0, sampleLoss);
                    // need to understand how losses matrix is structured, assuming it's a column
                    // vector with one loss per row
                } finally {
                    rowVector.readUnlock();
                }
            }
        };
    }

    public static UnitRange outgrad(SharedMatrix p, int[] labels, int offset, SharedMatrix g) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange wgrad(SharedMatrix aPrev, SharedMatrix g, SharedMatrix dW) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange bgradPartial(SharedMatrix g, SharedMatrix blocks) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange bgradCombine(SharedMatrix blocks, SharedMatrix db) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange backprop(SharedMatrix g, SharedMatrix w, SharedMatrix zPrev, SharedMatrix aPrev,
            Activation fPrev, SharedMatrix gPrev) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange update(SharedMatrix w, SharedMatrix b, SharedMatrix dW, SharedMatrix db,
            double learningRate) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange lossPartial(SharedMatrix losses, SharedMatrix blocks) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange lossCombine(SharedMatrix blocks, int numExamples, SharedMatrix epochLoss) {
        throw new UnsupportedOperationException("Not implemented");
    }
}
