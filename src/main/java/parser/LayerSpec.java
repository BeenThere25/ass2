package parser;

import spl.synapse.Activation;

public final class LayerSpec {
    private final double[][] weights;
    private final double[][] bias;
    private final Activation activation;

    public LayerSpec(double[][] weights, double[][] bias, Activation activation) {
        this.weights = weights;
        this.bias = bias;
        this.activation = activation;
    }

    public double[][] getWeights() {
        return weights;
    }

    public double[][] getBias() {
        return bias;
    }

    public Activation getActivation() {
        return activation;
    }

    public int inputWidth() {
        return weights.length;
    }

    public int outputWidth() {
        return weights[0].length;
    }
}
