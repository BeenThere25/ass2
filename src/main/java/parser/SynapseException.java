package parser;

public class SynapseException extends Exception {
    private final String code;
    private final String at;

    public SynapseException(String code, String at, String message) {
        super(message);
        this.code = code;
        this.at = at;
    }

    public String getCode() {
        return code;
    }

    public String getAt() {
        return at;
    }

    public static SynapseException malformed() {
        return new SynapseException("E1", "", "malformed input");
    }

    public static SynapseException unknownActivation(int layer, String name) {
        return new SynapseException("E2", layerField(layer, "activation"), "unknown activation '" + name + "'");
    }

    public static SynapseException badHyperParameter(String field) {
        return new SynapseException("E3", field, "bad hyper-parameter '" + field + "'");
    }

    public static SynapseException labelsMismatch() {
        return new SynapseException("E4", "labels", "labels do not match inputs");
    }

    public static SynapseException badLabel(int index) {
        return new SynapseException("E4", "labels[" + index + "]", "bad label");
    }

    public static SynapseException softmaxNotLast(int layer) {
        return new SynapseException("E5", layerField(layer, "activation"), "softmax must be the last activation");
    }

    public static SynapseException trainRequiresSoftmax(int lastLayer) {
        return new SynapseException("E5", layerField(lastLayer, "activation"), "train requires a softmax output");
    }

    public static SynapseException invalidMatrix(String at) {
        return new SynapseException("E6", at, "invalid matrix");
    }

    public static SynapseException rowsMismatch(int layer, int expectedRows, int actualRows) {
        return new SynapseException("E7", layerField(layer, "weights"),
                "dimension mismatch: expected " + expectedRows + " rows, got " + actualRows);
    }

    public static SynapseException biasMismatch(int layer, int expectedCols, int rows, int cols) {
        return new SynapseException("E7", layerField(layer, "bias"),
                "dimension mismatch: expected (1x" + expectedCols + "), got (" + rows + "x" + cols + ")");
    }

    public static SynapseException nonFinite(String target) {
        return new SynapseException("E8", target, "non-finite value");
    }

    public static String layerField(int layer, String field) {
        return "layers[" + layer + "]." + field;
    }
}
