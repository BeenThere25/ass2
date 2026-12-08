package spl.synapse.kernel;

import spl.synapse.Activation;
import memory.SharedMatrix;

public final class Kernels {
    public static final int BLOCK = 32;

    private Kernels() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange linear(SharedMatrix a, SharedMatrix w, SharedMatrix b, SharedMatrix z) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange activate(SharedMatrix z, SharedMatrix a, Activation f, int[] argmax) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange loss(SharedMatrix z, int[] labels, int offset, SharedMatrix losses) {
        throw new UnsupportedOperationException("Not implemented");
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
