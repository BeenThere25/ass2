package parser;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

public final class InputSpec {
    private final Mode mode;
    private final List<LayerSpec> layers;
    private final double[][] inputs;

    private final int[] labels;
    private final double learningRate;
    private final int epochs;
    private final int batchSize;

    private InputSpec(Mode mode, List<LayerSpec> layers, double[][] inputs,
                      int[] labels, double learningRate, int epochs, int batchSize) {
        this.mode = mode;
        this.layers = Collections.unmodifiableList(new ArrayList<>(layers));
        this.inputs = inputs;
        this.labels = labels;
        this.learningRate = learningRate;
        this.epochs = epochs;
        this.batchSize = batchSize;
    }

    public static InputSpec forInference(List<LayerSpec> layers, double[][] inputs) {
        return new InputSpec(Mode.INFER, layers, inputs, null, 0, 0, 0);
    }

    public static InputSpec forTraining(List<LayerSpec> layers, double[][] inputs, int[] labels,
                                        double learningRate, int epochs, int batchSize) {
        return new InputSpec(Mode.TRAIN, layers, inputs, labels, learningRate, epochs, batchSize);
    }

    public Mode getMode() {
        return mode;
    }

    public List<LayerSpec> getLayers() {
        return layers;
    }

    public double[][] getInputs() {
        return inputs;
    }

    public int[] getLabels() {
        return labels;
    }

    public double getLearningRate() {
        return learningRate;
    }

    public int getEpochs() {
        return epochs;
    }

    public int getBatchSize() {
        return batchSize;
    }

    public int numExamples() {
        return inputs.length;
    }

    public int numLayers() {
        return layers.size();
    }

    public int outputWidth() {
        return layers.get(layers.size() - 1).outputWidth();
    }
}
